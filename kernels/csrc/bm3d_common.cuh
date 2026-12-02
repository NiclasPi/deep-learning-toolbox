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

// Minimum of a 64-bit key over the warp, returned to every lane. All lanes must call it. From sm_80 on, two
// single-instruction reductions: the minimum high word, then the minimum low word among its lanes.
__device__ __forceinline__ uint64_t warp_min(uint64_t key) {
#if __CUDA_ARCH__ >= 800
  const auto high = static_cast<unsigned>(key >> 32);
  const unsigned min_high = __reduce_min_sync(kFullMask, high);
  const unsigned min_low = __reduce_min_sync(kFullMask, high == min_high ? static_cast<unsigned>(key) : ~0u);
  return (static_cast<uint64_t>(min_high) << 32) | min_low;
#else
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    const uint64_t other = __shfl_xor_sync(kFullMask, key, offset);
    key = other < key ? other : key;
  }
  return key;
#endif
}

// Sum of an int over the warp, returned to every lane. All lanes must call it.
__device__ __forceinline__ int warp_sum(int value) {
#if __CUDA_ARCH__ >= 800
  return __reduce_add_sync(kFullMask, value);
#else
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(kFullMask, value, offset);
  }
  return value;
#endif
}

// Largest power of two <= n, for n >= 1.
__device__ __forceinline__ int floor_power_of_two(int n) { return 1 << (31 - __clz(n)); }

// Position along one axis of reference block `i` in [0, count): margin + min(i * step, size - patch).
__device__ __forceinline__ int reference_position(int i, int margin, int size, int patch, int step) {
  return margin + min(i * step, size - patch);
}

constexpr int kPatch = 8;
constexpr int kPatchArea = kPatch * kPatch;

// The separable 2D transform Y = M X M^T of transform_2d in _bm3d_constants runs as two passes, rows first,
// so that a patch can be split across lanes between them. Each output is sum_k M[i][k] * t[k], summed
// sequentially over k from the first product. `m` is the row-major 8x8 matrix; as a kernel parameter, its
// elements are constant-bank operands of the multiplications and need no registers.

// Row pass, in place, on Rows full rows of a patch, stored x[r * kPatch + c].
template <bool Exact, int Rows>
__device__ __forceinline__ void transform_rows(float (&x)[Rows * kPatch], const float (&m)[kPatchArea]) {
  using A = Arith<Exact>;
  float t[kPatch];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
#pragma unroll
    for (int k = 0; k < kPatch; ++k) {
      t[k] = x[r * kPatch + k];
    }
#pragma unroll
    for (int i = 0; i < kPatch; ++i) {
      float acc = A::mul(m[i * kPatch], t[0]);
#pragma unroll
      for (int k = 1; k < kPatch; ++k) {
        acc = A::madd(m[i * kPatch + k], t[k], acc);
      }
      x[r * kPatch + i] = acc;
    }
  }
}

// Column pass, in place, on Columns full columns of a patch, stored x[r * Columns + j] for row r.
template <bool Exact, int Columns>
__device__ __forceinline__ void transform_columns(float (&x)[kPatch * Columns], const float (&m)[kPatchArea]) {
  using A = Arith<Exact>;
  float t[kPatch];
#pragma unroll
  for (int j = 0; j < Columns; ++j) {
#pragma unroll
    for (int k = 0; k < kPatch; ++k) {
      t[k] = x[k * Columns + j];
    }
#pragma unroll
    for (int i = 0; i < kPatch; ++i) {
      float acc = A::mul(m[i * kPatch], t[0]);
#pragma unroll
      for (int k = 1; k < kPatch; ++k) {
        acc = A::madd(m[i * kPatch + k], t[k], acc);
      }
      x[i * Columns + j] = acc;
    }
  }
}

// float32(1 / sqrt(2)), as the reference rounds it
__device__ __forceinline__ float inv_sqrt2() { return __int_as_float(0x3f3504f3); }

// One butterfly of a Haar level: the low position of a pair becomes (x + partner) * c, the high one
// (partner - x) * c. The difference is computed as (-x) + partner, which IEEE 754 rounds identically, so
// that both positions share one addition; the exact variant would otherwise branch per element.
template <bool Exact>
__device__ __forceinline__ float haar_butterfly(float x, float partner, bool low, bool active) {
  using A = Arith<Exact>;
  const float y = A::mul(A::add(low ? x : -x, partner), inv_sqrt2());
  return active ? y : x;
}

// Orthonormal full dyadic Haar transform across the lanes of a group, like haar_forward in
// _bm3d_constants: lane `slot` holds group position `slot` of a group of size `n` (a power of two
// <= Width). At level h, positions i and i + h (i a multiple of 2h) become (a + b) * c and (a - b) * c.
// All 32 lanes of the warp must call it; lanes with slot >= n only take part in the shuffles.
template <bool Exact, int Width, int Values>
__device__ __forceinline__ void haar_forward(float (&x)[Values], int slot, int n) {
#pragma unroll
  for (int h = 1; h < Width; h *= 2) {
    const bool active = h < n && slot % h == 0;
    const bool low = slot % (2 * h) == 0;
#pragma unroll
    for (int e = 0; e < Values; ++e) {
      x[e] = haar_butterfly<Exact>(x[e], __shfl_xor_sync(kFullMask, x[e], h), low, active);
    }
  }
}

// Inverse of haar_forward: levels in reverse order with a = (s + d) * c and b = (s - d) * c.
template <bool Exact, int Width, int Values>
__device__ __forceinline__ void haar_inverse(float (&x)[Values], int slot, int n) {
#pragma unroll
  for (int h = Width / 2; h >= 1; h /= 2) {
    const bool active = h < n && slot % h == 0;
    const bool low = slot % (2 * h) == 0;
#pragma unroll
    for (int e = 0; e < Values; ++e) {
      x[e] = haar_butterfly<Exact>(x[e], __shfl_xor_sync(kFullMask, x[e], h), low, active);
    }
  }
}

// Sum over the Width lanes of each aligned lane segment, returned to all of them.
template <int Width>
__device__ __forceinline__ int segment_sum(int value) {
#pragma unroll
  for (int offset = Width / 2; offset > 0; offset /= 2) {
    value += __shfl_xor_sync(kFullMask, value, offset);
  }
  return value;
}

// round_half_even(x * 2^32) as int64, the fixed-point format of the aggregation buffers
__device__ __forceinline__ unsigned long long to_fixed_point(float x) {
  return static_cast<unsigned long long>(__float2ll_rn(__fmul_rn(x, 4294967296.0f)));
}

}  // namespace bm3d
