#pragma once
// Device code shared by the BM3D kernels. No torch headers.
//
// Every kernel exists in two variants. The exact variant (Exact = true) rounds every product and sum
// separately in the order the PyTorch reference in dltoolbox.images.filters._bm3d_ops uses, so both give
// the same bits. It uses the __f*_rn intrinsics, which nvcc never contracts into fused multiply-adds, so
// the file can still be compiled with FMA contraction for the fast variant (Exact = false).

#include <cstdint>

namespace bm3d {

constexpr unsigned kFullMask = 0xffffffffu;
constexpr int kWarpSize = 32;

template <bool Exact>
struct Arith;

template <>
struct Arith<true> {
  static __device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
  static __device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }
  static __device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
  static __device__ __forceinline__ float div(float a, float b) { return __fdiv_rn(a, b); }
  // a * b + c, rounded twice
  static __device__ __forceinline__ float madd(float a, float b, float c) { return __fadd_rn(__fmul_rn(a, b), c); }
};

template <>
struct Arith<false> {
  static __device__ __forceinline__ float add(float a, float b) { return a + b; }
  static __device__ __forceinline__ float sub(float a, float b) { return a - b; }
  static __device__ __forceinline__ float mul(float a, float b) { return a * b; }
  static __device__ __forceinline__ float div(float a, float b) { return a / b; }
  static __device__ __forceinline__ float madd(float a, float b, float c) { return fmaf(a, b, c); }
};

// Minimum of a 64-bit key over the lanes in `mask`, returned to every lane of it. All lanes in `mask`
// must call it, and `width` must be a power of two covering them.
__device__ __forceinline__ uint64_t warp_min(uint64_t key, unsigned mask, int width) {
  for (int offset = width / 2; offset > 0; offset /= 2) {
    const uint64_t other = __shfl_xor_sync(mask, key, offset, width);
    key = other < key ? other : key;
  }
  return key;
}

// Sum of an int over the lanes in `mask`, returned to every lane of it.
__device__ __forceinline__ int warp_sum(int value, unsigned mask, int width) {
  for (int offset = width / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(mask, value, offset, width);
  }
  return value;
}

// Largest power of two <= n, for n >= 1.
__device__ __forceinline__ int floor_power_of_two(int n) { return 1 << (31 - __clz(n)); }

// Position along one axis of reference block `i` in [0, count): margin + min(i * step, size - patch).
__device__ __forceinline__ int reference_position(int i, int margin, int size, int patch, int step) {
  return margin + min(i * step, size - patch);
}

}  // namespace bm3d
