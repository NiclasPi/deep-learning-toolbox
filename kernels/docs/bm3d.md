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

- **Block matching:** one warp per reference block, 8 warps per thread block for a 2 x 4 tile of reference blocks. The thread block loads the union of the tile's search windows into shared memory. Each lane evaluates its candidates in chunks of 8, loading each reference pixel once per chunk. For selection, each lane keeps a sorted list of its 4 smallest keys (distance bits, not-the-reference bit, candidate index), and each round takes the warp minimum of the list heads. Template parameters: the maximum group size (16 or 32) and the candidates per lane (4, 16 or 48, for search windows up to 11, 21 or 39 pixels).
- **Filtering:** two threads per block of a group, each holding half of the 8 x 8 block: rows 0-3 or 4-7 for the row pass of the 2D transform, then columns 0-3 or 4-7 for the column pass and everything after it. The two threads swap halves between the passes through a small tile in shared memory, which aliases the aggregation accumulators. A group of 16 fills one warp (the two halves are its two 16-lane segments), and a group of 32 fills two warps (one half each), so the 1D Haar transform across the group always runs as butterflies over warp shuffles. Step 1 hard-thresholds and counts the retained coefficients with a group sum. Step 2 computes the noisy spectrum first and multiplies each Wiener coefficient into it as soon as the coefficient is computed. `||W||^2` sums the coefficients in raster order: both threads write them to the tile and each sums all 64. With 32 values per thread, the kernels take at most 128 registers, so 256-thread blocks run two per SM (16 warps).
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

Results on an RTX 4070 SUPER (compute capability 8.9) with CUDA 12.8, driver 595.99.02 and torch 2.11.0+cu128, for a noisy synthetic RGB image (sigma 25), median milliseconds:

| input        | variant   | end to end (ms) | Mpx/s | match 1 | hard  | match 2 | wiener |
|--------------|-----------|-----------------|-------|---------|-------|---------|--------|
| 512x512      | fast      | 8.45            | 31.0  | 1.51    | 1.34  | 1.59    | 3.70   |
| 512x512      | exact     | 9.12            | 28.7  | 1.62    | 1.44  | 1.70    | 3.92   |
| 512x512      | reference | 871.59          | 0.3   | 98.56   | 97.39 | 99.50   | 601.73 |
| 16 x 512x512 | fast      | 132.97          | 31.5  | 24.39   | 21.38 | 25.31   | 58.95  |
| 16 x 512x512 | exact     | 141.93          | 29.6  | 25.65   | 23.48 | 26.78   | 63.72  |
| 1920x1080    | fast      | 64.86           | 32.0  | 12.22   | 9.97  | 13.28   | 27.26  |
| 1920x1080    | exact     | 67.73           | 30.6  | 12.82   | 10.81 | 13.31   | 29.60  |
| 3840x2160    | fast      | 260.78          | 31.8  | 48.91   | 40.40 | 51.18   | 112.63 |
| 3840x2160    | exact     | 280.85          | 29.5  | 51.27   | 43.41 | 53.20   | 120.56 |

The block-matching kernels run at about 90% of the SM's shared-memory and compute throughput. The filter kernels (hard, wiener) hold half a patch per thread, at most 128 registers, which allows 16 warps per SM.

Profile with Nsight Compute (may require sudo):

```bash
/usr/local/cuda/bin/ncu --target-processes all -k regex:"block_match|filter_kernel" -c 4 --set full -o bm3d .venv/bin/python kernels/benchmarks/bm3d.py --input-shapes "(512, 512)"
```
