#include <cuda_runtime.h>

#include "bm3d_common.cuh"
#include "bm3d_filter.h"

namespace {

using bm3d::Arith;
using bm3d::kPatch;
using bm3d::kPatchArea;

constexpr int kThreads = 256;
constexpr int kChannels = 3;

struct Thresholds {
  float value[kChannels];
};

// One group per GroupLanes lanes: lane `slot` of the segment holds patch `slot` of the group.
template <bool Exact, int GroupLanes>
__global__ void __launch_bounds__(kThreads)
    hard_threshold_kernel(const float* __restrict__ noisy, const int32_t* __restrict__ indices,
                          unsigned long long* __restrict__ numerator, unsigned long long* __restrict__ denominator,
                          int height, int width, int64_t num_groups, int num_refs, const float* __restrict__ transform,
                          const float* __restrict__ inverse, const float* __restrict__ kaiser,
                          Thresholds thresholds) {
  using A = Arith<Exact>;
  __shared__ float forward_m[kPatchArea];
  __shared__ float inverse_m[kPatchArea];
  __shared__ float window[kPatchArea];
  for (int i = threadIdx.x; i < kPatchArea; i += blockDim.x) {
    forward_m[i] = transform[i];
    inverse_m[i] = inverse[i];
    window[i] = kaiser[i];
  }
  __syncthreads();

  constexpr int kGroupsPerBlock = kThreads / GroupLanes;
  const int lane = threadIdx.x % bm3d::kWarpSize;
  const int slot = lane % GroupLanes;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + threadIdx.x / GroupLanes;
  const bool group_exists = group < num_groups;
  const int position = group_exists ? indices[group * GroupLanes + slot] : -1;
  const bool holds_patch = position >= 0;
  // groups are filled from slot 0, so the number of patches is the number of valid slots
  const unsigned segment_mask = (GroupLanes == 32 ? bm3d::kFullMask : ((1u << GroupLanes) - 1))
                                << (lane / GroupLanes * GroupLanes);
  const int n = __popc(__ballot_sync(bm3d::kFullMask, holds_patch) & segment_mask);

  const int64_t plane = static_cast<int64_t>(height) * width;
  const int64_t batch_offset = group_exists ? group / num_refs * kChannels * plane : 0;
  const int py = holds_patch ? position / width : 0;
  const int px = holds_patch ? position % width : 0;

  for (int channel = 0; channel < kChannels; ++channel) {
    const int64_t base = batch_offset + channel * plane + static_cast<int64_t>(py) * width + px;
    float x[kPatchArea];
#pragma unroll
    for (int r = 0; r < kPatch; ++r) {
#pragma unroll
      for (int c = 0; c < kPatch; ++c) {
        x[r * kPatch + c] = holds_patch ? __ldg(noisy + base + r * width + c) : 0.0f;
      }
    }
    bm3d::transform_2d<Exact>(x, forward_m);
    bm3d::haar_forward<Exact, GroupLanes>(x, slot, n);

    const float threshold = thresholds.value[channel];
    int retained = 0;
#pragma unroll
    for (int e = 0; e < kPatchArea; ++e) {
      const bool keep = fabsf(x[e]) > threshold;
      retained += keep && holds_patch;
      x[e] = keep ? x[e] : 0.0f;
    }
    retained = bm3d::segment_sum<GroupLanes>(retained);
    const float weight = retained > 0 ? A::div(1.0f, static_cast<float>(retained)) : 1.0f;

    bm3d::haar_inverse<Exact, GroupLanes>(x, slot, n);
    bm3d::transform_2d<Exact>(x, inverse_m);

    if (holds_patch) {
#pragma unroll
      for (int r = 0; r < kPatch; ++r) {
#pragma unroll
        for (int c = 0; c < kPatch; ++c) {
          const float weighted_window = A::mul(weight, window[r * kPatch + c]);
          const int64_t pixel = base + r * width + c;
          atomicAdd(numerator + pixel, bm3d::to_fixed_point(A::mul(weighted_window, x[r * kPatch + c])));
          atomicAdd(denominator + pixel, bm3d::to_fixed_point(weighted_window));
        }
      }
    }
  }
}

// out = numerator / denominator in float64, rounded to float32; 0 where the denominator is 0
__global__ void finalize_kernel(const int64_t* __restrict__ numerator, const int64_t* __restrict__ denominator,
                                float* __restrict__ out, int64_t size) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    const int64_t den = denominator[i];
    out[i] = den > 0 ? __double2float_rn(__ddiv_rn(__ll2double_rn(numerator[i]), __ll2double_rn(den))) : 0.0f;
  }
}

template <bool Exact, int GroupLanes>
cudaError_t launch_hard(const float* noisy, const int32_t* indices, int64_t* numerator, int64_t* denominator,
                        int height, int width, int64_t num_groups, int num_refs, const float* transform,
                        const float* inverse, const float* kaiser, Thresholds thresholds, cudaStream_t stream) {
  constexpr int kGroupsPerBlock = kThreads / GroupLanes;
  const auto blocks = static_cast<unsigned>((num_groups + kGroupsPerBlock - 1) / kGroupsPerBlock);
  hard_threshold_kernel<Exact, GroupLanes><<<blocks, kThreads, 0, stream>>>(
      noisy, indices, reinterpret_cast<unsigned long long*>(numerator),
      reinterpret_cast<unsigned long long*>(denominator), height, width, num_groups, num_refs, transform, inverse,
      kaiser, thresholds);
  return cudaGetLastError();
}

cudaError_t finalize(const int64_t* numerator, const int64_t* denominator, float* out, int64_t size,
                     cudaStream_t stream) {
  constexpr int kFinalizeThreads = 256;
  const auto blocks = static_cast<unsigned>((size + kFinalizeThreads - 1) / kFinalizeThreads);
  finalize_kernel<<<blocks, kFinalizeThreads, 0, stream>>>(numerator, denominator, out, size);
  return cudaGetLastError();
}

}  // namespace

const char* launch_bm3d_hard_threshold(const float* noisy, const int32_t* indices, int64_t* numerator,
                                       int64_t* denominator, float* out, int64_t batch, int64_t height,
                                       int64_t width, int64_t num_refs, int64_t max_group, const float* transform,
                                       const float* inverse, const float* kaiser, float threshold_y,
                                       float threshold_u, float threshold_v, bool exact, void* stream) {
  if (max_group != 16 && max_group != 32) {
    return "bm3d_hard_threshold: max_group must be 16 or 32";
  }
  const int64_t num_groups = batch * num_refs;
  const int64_t size = batch * kChannels * height * width;
  if (size == 0) {
    return nullptr;
  }
  const auto s = static_cast<cudaStream_t>(stream);
  const Thresholds thresholds{{threshold_y, threshold_u, threshold_v}};
  const int h = static_cast<int>(height);
  const int w = static_cast<int>(width);
  const int r = static_cast<int>(num_refs);
  cudaError_t error = cudaSuccess;
  if (num_groups > 0) {
    if (exact) {
      error = max_group == 16 ? launch_hard<true, 16>(noisy, indices, numerator, denominator, h, w, num_groups, r,
                                                      transform, inverse, kaiser, thresholds, s)
                              : launch_hard<true, 32>(noisy, indices, numerator, denominator, h, w, num_groups, r,
                                                      transform, inverse, kaiser, thresholds, s);
    } else {
      error = max_group == 16 ? launch_hard<false, 16>(noisy, indices, numerator, denominator, h, w, num_groups, r,
                                                       transform, inverse, kaiser, thresholds, s)
                              : launch_hard<false, 32>(noisy, indices, numerator, denominator, h, w, num_groups, r,
                                                       transform, inverse, kaiser, thresholds, s);
    }
  }
  if (error == cudaSuccess) {
    error = finalize(numerator, denominator, out, size, s);
  }
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
