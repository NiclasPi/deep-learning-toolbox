#include <cuda_runtime.h>

#include "placeholder_scale.h"

namespace {

constexpr int kThreadsPerBlock = 256;

__global__ void placeholder_scale_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t n, float factor) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = x[i] * factor;
  }
}

}  // namespace

const char* launch_placeholder_scale(const float* x, float* out, int64_t n, float factor, void* stream) {
  if (n == 0) {
    return nullptr;  // a launch with zero blocks is invalid
  }
  const auto blocks = static_cast<unsigned int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);
  placeholder_scale_kernel<<<blocks, kThreadsPerBlock, 0, static_cast<cudaStream_t>(stream)>>>(x, out, n, factor);
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
