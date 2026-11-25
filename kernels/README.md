# dltoolbox-kernels

Optional CUDA kernels for `dltoolbox`. Each kernel is a faster CUDA implementation of an op that `dltoolbox` defines with a pure-PyTorch reference implementation. When this package is installed, CUDA tensors run the kernel. When it isn't installed or is [disabled](#checking-and-disabling-the-kernels), and for every other device, the reference runs. Code using `dltoolbox` doesn't change either way.

- To use the kernels, see [Installing](#installing) and [Checking and disabling the kernels](#checking-and-disabling-the-kernels).
- To add a kernel, see [Adding a kernel](#adding-a-kernel) and [Building and testing locally](#building-and-testing-locally).
- To understand the build setup, see [Design](#design).
- See [docs](docs) for the documentation of implemented kernels.

## Installing

Install the kernels through the `kernels` extra of `dltoolbox`, together with a CUDA torch extra (`cu128` or `cu130`). Installing compiles the kernels from source, so the [build requirements](#build-requirements) must be met.

In a uv project:

```bash
uv add "dltoolbox[cu128,kernels] @ git+https://github.com/NiclasPi/deep-learning-toolbox"
```

In this repository:

```bash
uv sync --extra cu128 --extra kernels
```

Only uv can install the extra. It names `dltoolbox-kernels` without a URL and relies on the `[tool.uv.sources]` entry in `dltoolbox`'s `pyproject.toml` to find the package in `kernels/`, which pip ignores.

The extra installs nothing on macOS, and it conflicts with the `cpu` extra: the kernels need a CUDA build of torch.

### Build requirements

- Linux.
- An NVIDIA GPU and driver, unless `CUDAARCHS` lists the target GPUs (see below).
- A CUDA toolkit, with `nvcc` on `PATH` (or the environment variable `CUDACXX` set to its path). The driver of every machine that runs the kernels must support its version. It doesn't have to match the `cu128` or `cu130` extra, since the kernels link the CUDA runtime statically.
- A C++17 host compiler that this `nvcc` version supports, e.g. GCC 13 for CUDA 12.8.

The build fetches everything else itself: torch for its headers, and CMake and Ninja if the system ones are missing or too old.

By default the kernels are compiled for the GPUs of the build machine, and the build fails if it has none. To build for other GPUs, e.g. on a CI runner without a GPU, list their compute capabilities without the dot in the environment variable `CUDAARCHS`, e.g. `89` for compute capability 8.9. NVIDIA lists the compute capability of each GPU at https://developer.nvidia.com/cuda-gpus.

```bash
CUDAARCHS="80;86;89;90" uv sync --extra cu128 --extra kernels
```

## Checking and disabling the kernels

`dltoolbox.custom_ops.load_kernels()` returns `True` if the kernels are loaded, and `False` if they are disabled or not installed:

```bash
python -c "from dltoolbox.custom_ops import load_kernels; print(load_kernels())"
```

To run the reference implementations on CUDA tensors although the kernels are installed, e.g. to compare results, set `DLTOOLBOX_DISABLE_KERNELS=1` before the first import of `dltoolbox.custom_ops` (any module defining an op imports it):

```bash
DLTOOLBOX_DISABLE_KERNELS=1 python my_script.py
```

If the kernels are installed and not disabled but can't be loaded, e.g. with a CPU-only torch, importing an op raises an `OSError`. It doesn't fall back to the reference in that case, so a broken install doesn't go unnoticed.

## Adding a kernel

A kernel always comes with a reference implementation in `dltoolbox`, which defines the op. The op `bm3d_block_match` shows every piece; the steps below use a hypothetical op `my_filter`.

1. **Define the op in `dltoolbox`.** Decorate the reference implementation with `custom_op` from [`dltoolbox.custom_ops`](../src/dltoolbox/custom_ops.py) and register a fake implementation, which `torch.compile` uses to infer output shapes. The schema is inferred from the type hints, so annotate every argument and the return type. Example: [`src/dltoolbox/images/filters/_bm3d_ops.py`](../src/dltoolbox/images/filters/_bm3d_ops.py).

   ```python
   import torch
   from dltoolbox.custom_ops import custom_op
   
   @custom_op("my_filter")
   def my_filter(x: torch.Tensor, strength: float) -> torch.Tensor:
       return ...  # pure-PyTorch reference

   @my_filter.register_fake
   def _(x: torch.Tensor, strength: float) -> torch.Tensor:
       return torch.empty_like(x)
   ```

2. **Write the CUDA kernel.** Add `kernels/csrc/my_filter.cu` with the kernel and its launcher: a plain function that takes raw pointers and a `void*` stream and launches the kernel. Declare the launcher in `kernels/csrc/my_filter.h`. Keep torch headers out of `.cu` files. Example: [`csrc/bm3d_match.cu`](csrc/bm3d_match.cu) and [`csrc/bm3d_match.h`](csrc/bm3d_match.h).

3. **Register the kernel.** In [`csrc/ops.cpp`](csrc/ops.cpp), include `my_filter.h` and add a wrapper: the function torch calls with the op's tensors. It checks the inputs, allocates the output and calls the launcher on the current CUDA stream; copy `bm3d_block_match_cuda` as a template. Then register the wrapper under the op's name inside the existing `STABLE_TORCH_LIBRARY_IMPL(dltoolbox, CUDA, m)` block:

   ```cpp
   m.impl("my_filter", TORCH_BOX(&my_filter_cuda));
   ```

   Use only the stable API: headers under `torch/csrc/stable/` and `torch/headeronly/`, not ATen or `torch/extension.h`. The build pins the API to torch 2.10, so newer stable functions don't compile.

4. **Add the `.cu` file** to `add_library(dltoolbox_kernels_ops ...)` in [`CMakeLists.txt`](CMakeLists.txt). The header doesn't go in the list.

5. **Test** that the kernel matches the reference and that the op passes `torch.library.opcheck`, as [`tests/image/test_bm3d_ops.py`](../tests/image/test_bm3d_ops.py) does for `bm3d_block_match`.

## Building and testing locally

`uv sync` rebuilds the kernels whenever a file under `kernels/csrc/`, `kernels/src/`, `kernels/CMakeLists.txt` or `kernels/pyproject.toml` changed:

```bash
uv sync --extra cu128 --extra dev --extra kernels
```

To force a rebuild:

```bash
uv sync --extra cu128 --extra dev --extra kernels --reinstall-package dltoolbox-kernels
```

Run the tests both with and without the kernels. Kernel tests skip without them, and the CUDA cases then run through the reference implementations:

```bash
.venv/bin/python -m pytest tests/image tests/test_custom_ops.py
DLTOOLBOX_DISABLE_KERNELS=1 .venv/bin/python -m pytest tests/image tests/test_custom_ops.py
```

## Design

### Package layout

```
kernels/
├── pyproject.toml                  # package metadata, scikit-build-core settings
├── CMakeLists.txt                  # builds the op library libdltoolbox_kernels_ops.so
├── csrc/
│   ├── ops.cpp                     # stable-API wrappers, registered for the CUDA dispatch key
│   └── <op>*.{cu,cuh,h}            # kernels and their launchers, without torch headers
├── benchmarks/                     # timing scripts, one per kernel family
├── docs/                           # design, checks and performance of each kernel family
└── src/dltoolbox_kernels/
    └── __init__.py                 # loads the op library with torch.ops.load_library
```

`dltoolbox` imports `dltoolbox_kernels` in `load_kernels()` of [`dltoolbox.custom_ops`](../src/dltoolbox/custom_ops.py); nothing else imports it.

### A separate package behind an extra

An extra can only add dependencies; it can't change how a package is built. Keeping the compiled code in its own package lets `dltoolbox` stay pure Python and install anywhere, while choosing the kernels is an ordinary dependency choice that `uv.lock` records.

Both packages share a version, and the `kernels` extra pins `dltoolbox-kernels` to it exactly. Bump the version in both `pyproject.toml` files together.

### Built against the LibTorch stable ABI

A classic torch C++ extension links the full libtorch and must be built against exactly the torch, CUDA variant included, that later imports it. Because uv builds packages in an isolated environment, that environment's torch would often differ from the project's, and every torch upgrade would need a rebuild.

The stable ABI avoids this. The kernels only use torch's C functions (`aoti_torch_*`), which stay compatible across torch versions and CUDA variants. Torch is therefore only a build-time source of headers, and one build works with any CUDA torch from 2.10 on.

### Linked to libtorch by soname

The op library declares `libtorch_cpu.so` and `libtorch_cuda.so` as dependencies, with no search path. torch loads its own libraries privately (without `RTLD_GLOBAL`), so the C functions wouldn't resolve without these dependencies. Because the dependencies name only the file, they resolve to the copies the running torch already loaded, and every CUDA torch variant ships files with these names. `libtorch_cuda.so` only exists in CUDA builds of torch, which is why the extra conflicts with `cpu`.

The CUDA runtime is linked statically, so the kernels don't depend on the CUDA runtime version that torch ships.

### One wheel for all Python versions

The op library doesn't use the Python C API, so the wheel is tagged `py3-none-linux_x86_64` and works with every Python version `dltoolbox` supports.

### torch dependency limited to Linux

`kernels/pyproject.toml` requires `torch>=2.10.0; sys_platform == 'linux'`. As a workspace member, `dltoolbox-kernels` is resolved for every platform in `dltoolbox`'s lock, including macOS x86_64, where no torch from 2.10 on exists. The marker keeps that resolution possible; the package itself is never installed outside Linux.
