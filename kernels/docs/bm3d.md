# BM3D kernels

`dltoolbox.images.filters.bm3d.bm3d` (C-BM3D denoising) runs as four calls of three ops, each with a PyTorch reference and a CUDA kernel. This document is for changing the kernels; the module docstring of [`bm3d.py`](../../src/dltoolbox/images/filters/bm3d.py) describes the algorithm and its behavior for users.

## Where each piece lives

| Op                                                              | Reference                                                         | Kernel                                                                                                        |
|-----------------------------------------------------------------|-------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------|
| `bm3d_block_match`: groups of similar blocks, as flat positions | [`_bm3d_ops.py`](../../src/dltoolbox/images/filters/_bm3d_ops.py) | `block_match_kernel` in [`csrc/bm3d_match.cu`](../csrc/bm3d_match.cu)                                         |
| `bm3d_hard_threshold`: step 1 filtering and aggregation         | [`_bm3d_ops.py`](../../src/dltoolbox/images/filters/_bm3d_ops.py) | `filter_kernel<..., Wiener = false>` and `finalize_kernel` in [`csrc/bm3d_filter.cu`](../csrc/bm3d_filter.cu) |
| `bm3d_wiener`: step 2 filtering and aggregation                 | [`_bm3d_ops.py`](../../src/dltoolbox/images/filters/_bm3d_ops.py) | `filter_kernel<..., Wiener = true>` and `finalize_kernel` in [`csrc/bm3d_filter.cu`](../csrc/bm3d_filter.cu)  |

Shared device code (arithmetic helpers, 2D transform, Haar butterflies, fixed-point conversion) is in [`csrc/bm3d_common.cuh`](../csrc/bm3d_common.cuh), the stable-ABI wrappers that check inputs and allocate outputs are in [`csrc/ops.cpp`](../csrc/ops.cpp), and the parameters, transforms and exact-order PyTorch primitives are in [`_bm3d_constants.py`](../../src/dltoolbox/images/filters/_bm3d_constants.py).

`bm3d()` calls `bm3d_block_match` on the luminance, `bm3d_hard_threshold`, `bm3d_block_match` on the basic estimate's luminance, and `bm3d_wiener`. All ops work on a canvas: the image padded by a margin (0 for `border="clip"`).

## How the kernels work

- **Block matching:** one warp per reference block, 8 warps per thread block for a 2 x 4 tile of reference blocks. The thread block loads the union of the tile's search windows into shared memory.
  - **Distances:** each lane evaluates runs of 13 horizontally adjacent candidates. Adjacent candidates share 7 of the 8 pixels of each row, so a row of a run takes 20 candidate loads and 8 reference loads for 13 distances. Runs tile each row of the search window, 3 per row for the 39-pixel window.
  - **Selection key:** distance bits, then the not-the-reference bit, then the candidate's order `run * 13 + position in the run`. Since runs lie in raster order, this orders candidates like their canvas positions.
  - **Bound:** each lane takes its smallest distances (2 for groups of 16, 4 for groups of 32), and a bitwise binary search over warp sums finds the group-size-th smallest of all of them. Every key of the group lies at or below this bound.
  - **Selection:** each lane stages its slots at or below the bound in shared memory (at most 16), sorts them with a sorting network and writes them back. Each round takes the warp minimum of the lanes' heads (`__reduce_min_sync` on sm_80 and later), and the winning lane loads its next key from shared memory. Each lane decodes its group position once, after the last round.
  - **Fallback:** if a lane has more than 16 slots at or below the bound (e.g. flat regions, where many distances tie), the warp keeps sorted lists of the lane's smallest keys and refills them from all its slots.
  - **Template parameters:** the maximum group size (16 or 32) and the runs per lane (1, 2 or 4, for search windows up to 13, 25 or 39 pixels).
- **Filtering:** each block of a group is split across two threads. A group of 16 fills one warp, with the two halves in its two 16-lane segments; a group of 32 fills two warps, one half each. Each block has a small tile in shared memory, which aliases the aggregation accumulators.
  - **2D transforms:** each thread holds rows 0-3 or 4-7 for the row pass, then columns 0-3 or 4-7 for the column pass. The two threads swap halves between the passes through the tile.
  - **Haar transform and shrinkage:** after the forward 2D transform, the group goes through its tiles into the group layout, where each thread holds one or two coefficient positions of all blocks of the group (32 values). The 1D Haar transform across the group then runs as butterflies in registers. After the inverse Haar transform, each thread reads its rows for the inverse 2D transform straight from the tiles.
  - **Step 1** hard-thresholds and counts the retained coefficients with a group sum.
  - **Step 2** computes the noisy spectrum first and multiplies each Wiener coefficient into it as soon as the coefficient is computed. `||W||^2` sums the coefficients in raster order: the group layout goes to the tiles, and both threads of a block sum its 64 coefficients.
  - **Occupancy:** with 32 values per thread, the kernels take at most 128 registers, so 256-thread blocks run two per SM (16 warps).
- **Constants:** the 8 x 8 transform, inverse and Kaiser window reach the filter kernels as kernel parameters, which live in the constant bank, where the multiplications read them without registers. That is why the filter ops take these three as CPU tensors: the wrapper reads them on the host, without synchronizing with the device.
- **Aggregation:** sums are int64 fixed point, `round_half_even(x * 2^32)`. Each thread block first adds its contributions in shared memory over the bounding box of its blocks (at most 3088 pixels, 48.25 KiB), then adds each pixel's sum to the global buffers with one 64-bit atomic. On sm_89, 64-bit shared atomics are compare-and-swap loops, so each shared sum is two 32-bit words, with the carry taken from the low word's old value. Thread blocks whose box doesn't fit, or whose groups span two images of the batch, add to the global buffers directly. A final kernel divides the sums in float64.

## How the exact kernels match the reference

Every kernel exists in two variants, selected by the ops' `exact` argument, which `bm3d(..., deterministic=True)` sets:

- The exact variant (`Exact = true`) computes every product and sum with `__fmul_rn`, `__fadd_rn`, `__fsub_rn` and `__fdiv_rn` from `Arith<true>`, in the order of the exact-order primitives in `_bm3d_constants.py`. nvcc never fuses these intrinsics into multiply-adds, so the whole build can keep FMA contraction on for the fast variant.
- The fast variant (`Exact = false`) uses plain operators and `fmaf`, which the compiler may fuse and reorder.
- The aggregation sums integers, whose result doesn't depend on the order of the atomic additions, so both variants are deterministic and the exact one matches the reference's `index_add_`.
- The build doesn't use `--use_fast_math`, whose flush-to-zero would also change the exact variant.

## Changing a BM3D kernel

Keep both variants in one template, and change the exact variant's arithmetic only together with the reference. After a change, check:

1. The kernel tests, which compare the exact variant bit for bit and the fast variant with tolerances against the reference:

   ```bash
   .venv/bin/python -m pytest tests/image/test_bm3d_ops.py tests/image/test_bm3d.py
   ```

2. Register spills, which must stay at 0 bytes:

   ```bash
   nvcc -std=c++17 -O3 --extra-device-vectorization -arch=sm_89 -Xptxas -v -c kernels/csrc/bm3d_filter.cu -o /dev/null 2>&1 | grep spill
   ```

3. Memory errors and shared-memory races on a full `bm3d()` call:

   ```bash
   compute-sanitizer --tool memcheck .venv/bin/python -m pytest tests/image/test_bm3d.py -k fast_is_close_to_exact
   compute-sanitizer --tool racecheck .venv/bin/python -m pytest tests/image/test_bm3d.py -k fast_is_close_to_exact
   ```

4. The timings, with the benchmark in [Performance](#performance).

## Performance

`kernels/benchmarks/bm3d.py` times `bm3d()` end to end and each of its four op calls, for the fast kernels (the default), the exact kernels (`deterministic=True`) and, for 512x512, the PyTorch reference on CUDA:

```bash
.venv/bin/python kernels/benchmarks/bm3d.py
```

Results on an RTX 4070 SUPER (compute capability 8.9) with CUDA 12.8, driver 595.99.02 and torch 2.11.0+cu128, for a noisy synthetic RGB image (sigma 25), 8 samples x 10 rounds, times in ms as mean ± std per sample:

| input        | variant   | end to end (ms) | Mpx/s | match 1       | hard         | match 2       | wiener        |
|--------------|-----------|-----------------|-------|---------------|--------------|---------------|---------------|
| 512x512      | fast      | 6.39 ± 0.22     | 41.0  | 0.85 ± 0.00   | 1.16 ± 0.01  | 1.03 ± 0.01   | 2.96 ± 0.11   |
| 512x512      | exact     | 7.09 ± 0.13     | 37.0  | 1.04 ± 0.01   | 1.25 ± 0.01  | 1.24 ± 0.03   | 3.28 ± 0.01   |
| 512x512      | reference | 905.87 ± 8.32   | 0.3   | 101.78 ± 0.48 | 93.74 ± 1.40 | 102.33 ± 0.48 | 606.83 ± 3.82 |
| 16 x 512x512 | fast      | 100.17 ± 3.78   | 41.9  | 13.25 ± 0.21  | 18.18 ± 0.29 | 16.08 ± 0.25  | 48.11 ± 2.34  |
| 16 x 512x512 | exact     | 112.19 ± 3.68   | 37.4  | 16.34 ± 0.38  | 19.74 ± 0.39 | 19.14 ± 0.04  | 51.99 ± 0.04  |
| 1920x1080    | fast      | 45.37 ± 1.06    | 45.7  | 6.75 ± 0.02   | 8.42 ± 0.02  | 7.96 ± 0.02   | 20.62 ± 0.02  |
| 1920x1080    | exact     | 52.53 ± 1.17    | 39.5  | 8.41 ± 0.03   | 9.29 ± 0.01  | 9.65 ± 0.03   | 23.53 ± 0.07  |
| 3840x2160    | fast      | 189.02 ± 2.92   | 43.9  | 27.49 ± 0.02  | 34.62 ± 1.27 | 33.01 ± 1.30  | 93.87 ± 0.98  |
| 3840x2160    | exact     | 238.17 ± 2.47   | 34.8  | 38.03 ± 0.28  | 41.36 ± 0.48 | 42.89 ± 0.42  | 105.86 ± 1.34 |

The block-matching kernels load each candidate pixel about 2.2 times per row of distances instead of 9 times. The filter kernels (hard, wiener) hold half a patch per thread, at most 128 registers, which allows 16 warps per SM.

Profile with Nsight Compute (may require sudo):

```bash
/usr/local/cuda/bin/ncu --target-processes all -k regex:"block_match|filter_kernel" -c 4 --set full -o bm3d .venv/bin/python kernels/benchmarks/bm3d.py --input-shapes "(512, 512)" --skip-reference
```
