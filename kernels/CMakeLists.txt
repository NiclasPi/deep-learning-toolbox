cmake_minimum_required(VERSION 3.26)

# Build for the GPUs of the build machine unless CMAKE_CUDA_ARCHITECTURES or the CUDAARCHS environment variable
# (e.g. CUDAARCHS="80;89;90") lists the targets. Without a GPU, fail instead of nvcc's silent fallback to its oldest
# default architecture. Must be set before project() enables CUDA.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  execute_process(
    COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
    OUTPUT_VARIABLE gpu_compute_caps
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE nvidia_smi_result
    ERROR_QUIET
  )
  if(NOT nvidia_smi_result EQUAL 0 OR gpu_compute_caps STREQUAL "")
    message(FATAL_ERROR
      "No GPU found to build the kernels for. Set CUDAARCHS to the compute capabilities of the target GPUs, "
      "e.g. CUDAARCHS=\"80;89;90\".")
  endif()
  # "8.9\n9.0" -> "89;90"
  string(REPLACE "." "" gpu_compute_caps "${gpu_compute_caps}")
  string(REPLACE "\n" ";" gpu_compute_caps "${gpu_compute_caps}")
  list(REMOVE_DUPLICATES gpu_compute_caps)
  set(CMAKE_CUDA_ARCHITECTURES "${gpu_compute_caps}")
endif()

project(dltoolbox_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Locate torch's headers and libraries without importing it and without find_package(Torch), which
# would detect CUDA and link the full, variant-specific libtorch
find_package(Python REQUIRED COMPONENTS Interpreter)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c
          "import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec('torch').origin).parent)"
  OUTPUT_VARIABLE TORCH_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY
)

# A plain module library that registers its kernels with the dispatcher via STABLE_TORCH_LIBRARY_IMPL.
# It uses only the stable ABI, whose C-shim symbols (aoti_torch_*) live in libtorch_cpu.so and, for
# the CUDA stream, libtorch_cuda.so. torch loads those without RTLD_GLOBAL, so the symbols don't
# resolve unless the .so names the libraries in DT_NEEDED. They are linked by soname with no RPATH:
# at load time the soname matches the copies the importing torch already loaded, and every CUDA
# torch variant ships them under the same name, so no variant is baked in. cudart is linked
# statically for the same reason.
add_library(dltoolbox_kernels_ops MODULE csrc/ops.cpp csrc/bm3d_match.cu csrc/bm3d_filter.cu)
set_target_properties(dltoolbox_kernels_ops PROPERTIES
  PREFIX "lib"
  OUTPUT_NAME "dltoolbox_kernels_ops"
  CUDA_RUNTIME_LIBRARY Static
  SKIP_BUILD_RPATH ON
)
target_include_directories(dltoolbox_kernels_ops SYSTEM PRIVATE "${TORCH_DIR}/include")
target_link_libraries(dltoolbox_kernels_ops PRIVATE
  "${TORCH_DIR}/lib/libtorch_cpu.so"
  "${TORCH_DIR}/lib/libtorch_cuda.so"
)
# Pin the visible stable API to the 2.10 floor of the torch dependency. USE_CUDA exposes the CUDA
# parts of the C shim, e.g. aoti_torch_get_current_cuda_stream.
target_compile_definitions(dltoolbox_kernels_ops PRIVATE
  USE_CUDA
  TORCH_TARGET_VERSION=0x020a000000000000
)
# No --use_fast_math: its flush-to-zero also applies to the exact kernel variants, which must round like
# the PyTorch reference. FMA contraction stays on; the exact variants use intrinsics that are never contracted.
target_compile_options(dltoolbox_kernels_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --extra-device-vectorization>
)
# Build time: one nvcc per .cu runs its optimizer and ptxas single-threaded. --split-compile spreads both over
# all cores (same SASS for these kernels), --threads compiles the CUDAARCHS targets in parallel.
target_compile_options(dltoolbox_kernels_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:--split-compile=0 --threads=0>
)

# the pure-Python shim ships via [tool.scikit-build] wheel.packages
install(TARGETS dltoolbox_kernels_ops LIBRARY DESTINATION dltoolbox_kernels)
