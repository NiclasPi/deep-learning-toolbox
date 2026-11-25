#include <cuda_runtime.h>

#include "bm3d_common.cuh"
#include "bm3d_filter.h"

namespace {

using bm3d::Arith;
using bm3d::kPatch;
using bm3d::kPatchArea;

constexpr int kChannels = 3;

// One float per channel: hard thresholds of step 1, noise variances of step 2
struct PerChannel {
  float value[kChannels];
};

template <int GroupLanes>
__device__ __forceinline__ void load_patch(float (&x)[kPatchArea], const float* __restrict__ canvas, int64_t base,
                                           int width, bool holds_patch) {
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
#pragma unroll
    for (int c = 0; c < kPatch; ++c) {
      x[r * kPatch + c] = holds_patch ? __ldg(canvas + base + r * width + c) : 0.0f;
    }
  }
}

// Collaborative filtering and aggregation of both BM3D steps. One group per GroupLanes lanes: lane
// `slot` of the segment holds patch `slot` of the group. Step 1 (Wiener = false) hard-thresholds the
// spectrum of `noisy`; step 2 (Wiener = true) scales it by Wiener coefficients from the spectrum of `basic`.
template <bool Wiener>
__host__ __device__ constexpr int threads_per_block() {
  // step 2 stages its Wiener coefficients in shared memory, 64 floats per thread
  return Wiener ? 128 : 256;
}

template <bool Exact, int GroupLanes, bool Wiener>
__global__ void __launch_bounds__(threads_per_block<Wiener>())
    filter_kernel(const float* __restrict__ noisy, const float* __restrict__ basic,
                  const int32_t* __restrict__ indices, unsigned long long* __restrict__ numerator,
                  unsigned long long* __restrict__ denominator, int height, int width, int64_t num_groups,
                  int num_refs, const float* __restrict__ transform, const float* __restrict__ inverse,
                  const float* __restrict__ kaiser, PerChannel per_channel) {
  using A = Arith<Exact>;
  constexpr int kBlockThreads = threads_per_block<Wiener>();
  __shared__ float forward_m[kPatchArea];
  __shared__ float inverse_m[kPatchArea];
  __shared__ float window[kPatchArea];
  // the Wiener coefficients of each thread, element-major so that neighboring threads use neighboring banks;
  // keeping them in registers next to the noisy spectrum spills
  __shared__ float staged[Wiener ? kPatchArea * kBlockThreads : 1];
  for (int i = threadIdx.x; i < kPatchArea; i += blockDim.x) {
    forward_m[i] = transform[i];
    inverse_m[i] = inverse[i];
    window[i] = kaiser[i];
  }
  __syncthreads();

  constexpr int kGroupsPerBlock = kBlockThreads / GroupLanes;
  const int lane = threadIdx.x % bm3d::kWarpSize;
  const int slot = lane % GroupLanes;
  const int segment_base = lane / GroupLanes * GroupLanes;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + threadIdx.x / GroupLanes;
  const bool group_exists = group < num_groups;
  const int position = group_exists ? indices[group * GroupLanes + slot] : -1;
  const bool holds_patch = position >= 0;
  // groups are filled from slot 0, so the number of patches is the number of valid slots
  const unsigned segment_mask = (GroupLanes == 32 ? bm3d::kFullMask : ((1u << GroupLanes) - 1)) << segment_base;
  const int n = __popc(__ballot_sync(bm3d::kFullMask, holds_patch) & segment_mask);

  const int64_t plane = static_cast<int64_t>(height) * width;
  const int64_t batch_offset = group_exists ? group / num_refs * kChannels * plane : 0;
  const int py = holds_patch ? position / width : 0;
  const int px = holds_patch ? position % width : 0;

  // not unrolled: three copies of the filtering need more registers than are available
#pragma unroll 1
  for (int channel = 0; channel < kChannels; ++channel) {
    const int64_t base = batch_offset + channel * plane + static_cast<int64_t>(py) * width + px;
    // a select, not an indexed load, keeps per_channel out of local memory
    const float channel_value =
        channel == 0 ? per_channel.value[0] : (channel == 1 ? per_channel.value[1] : per_channel.value[2]);
    float x[kPatchArea];
    float weight;
    if constexpr (Wiener) {
      // Wiener coefficients from the basic estimate, W = B^2 / (B^2 + sigma^2)
      float w[kPatchArea];
      load_patch<GroupLanes>(w, basic, base, width, holds_patch);
      bm3d::transform_2d<Exact>(w, forward_m);
      bm3d::haar_forward<Exact, GroupLanes>(w, slot, n);
      const float sigma2 = channel_value;
      float norm2 = 0.0f;
#pragma unroll
      for (int e = 0; e < kPatchArea; ++e) {
        const float energy = A::mul(w[e], w[e]);
        const float coefficient = A::div(energy, A::add(energy, sigma2));
        staged[e * kBlockThreads + threadIdx.x] = coefficient;
        norm2 = e == 0 ? A::mul(coefficient, coefficient) : A::madd(coefficient, coefficient, norm2);
      }
      norm2 = holds_patch ? norm2 : 0.0f;
      // fold across the group like fold_sum: the lower half adds the upper half
#pragma unroll
      for (int h = GroupLanes / 2; h >= 1; h /= 2) {
        const float upper = __shfl_down_sync(bm3d::kFullMask, norm2, h);
        if (h < n && slot < h) {
          norm2 = A::add(norm2, upper);
        }
      }
      norm2 = __shfl_sync(bm3d::kFullMask, norm2, segment_base);
      weight = A::div(1.0f, fmaxf(norm2, 1.0f));

      load_patch<GroupLanes>(x, noisy, base, width, holds_patch);
      bm3d::transform_2d<Exact>(x, forward_m);
      bm3d::haar_forward<Exact, GroupLanes>(x, slot, n);
#pragma unroll
      for (int e = 0; e < kPatchArea; ++e) {
        x[e] = A::mul(staged[e * kBlockThreads + threadIdx.x], x[e]);
      }
    } else {
      load_patch<GroupLanes>(x, noisy, base, width, holds_patch);
      bm3d::transform_2d<Exact>(x, forward_m);
      bm3d::haar_forward<Exact, GroupLanes>(x, slot, n);
      const float threshold = channel_value;
      int retained = 0;
#pragma unroll
      for (int e = 0; e < kPatchArea; ++e) {
        const bool keep = fabsf(x[e]) > threshold;
        retained += keep && holds_patch;
        x[e] = keep ? x[e] : 0.0f;
      }
      retained = bm3d::segment_sum<GroupLanes>(retained);
      weight = retained > 0 ? A::div(1.0f, static_cast<float>(retained)) : 1.0f;
    }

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

struct FilterArgs {
  const float* noisy;
  const float* basic;
  const int32_t* indices;
  int64_t* numerator;
  int64_t* denominator;
  int height;
  int width;
  int64_t num_groups;
  int num_refs;
  const float* transform;
  const float* inverse;
  const float* kaiser;
  PerChannel per_channel;
};

template <bool Exact, int GroupLanes, bool Wiener>
cudaError_t launch_filter(const FilterArgs& a, cudaStream_t stream) {
  constexpr int kBlockThreads = threads_per_block<Wiener>();
  constexpr int kGroupsPerBlock = kBlockThreads / GroupLanes;
  const auto blocks = static_cast<unsigned>((a.num_groups + kGroupsPerBlock - 1) / kGroupsPerBlock);
  filter_kernel<Exact, GroupLanes, Wiener><<<blocks, kBlockThreads, 0, stream>>>(
      a.noisy, a.basic, a.indices, reinterpret_cast<unsigned long long*>(a.numerator),
      reinterpret_cast<unsigned long long*>(a.denominator), a.height, a.width, a.num_groups, a.num_refs, a.transform,
      a.inverse, a.kaiser, a.per_channel);
  return cudaGetLastError();
}

template <bool Wiener>
const char* run(const FilterArgs& a, int64_t max_group, int64_t size, float* out, bool exact, cudaStream_t stream) {
  if (max_group != 16 && max_group != 32) {
    return "bm3d filter: max_group must be 16 or 32";
  }
  if (size == 0) {
    return nullptr;
  }
  cudaError_t error = cudaSuccess;
  if (a.num_groups > 0) {
    if (exact) {
      error = max_group == 16 ? launch_filter<true, 16, Wiener>(a, stream) : launch_filter<true, 32, Wiener>(a, stream);
    } else {
      error =
          max_group == 16 ? launch_filter<false, 16, Wiener>(a, stream) : launch_filter<false, 32, Wiener>(a, stream);
    }
  }
  if (error == cudaSuccess) {
    constexpr int kFinalizeThreads = 256;
    const auto blocks = static_cast<unsigned>((size + kFinalizeThreads - 1) / kFinalizeThreads);
    finalize_kernel<<<blocks, kFinalizeThreads, 0, stream>>>(a.numerator, a.denominator, out, size);
    error = cudaGetLastError();
  }
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}

}  // namespace

const char* launch_bm3d_hard_threshold(const float* noisy, const int32_t* indices, int64_t* numerator,
                                       int64_t* denominator, float* out, int64_t batch, int64_t height,
                                       int64_t width, int64_t num_refs, int64_t max_group, const float* transform,
                                       const float* inverse, const float* kaiser, float threshold_y,
                                       float threshold_u, float threshold_v, bool exact, void* stream) {
  const FilterArgs args{noisy,
                        nullptr,
                        indices,
                        numerator,
                        denominator,
                        static_cast<int>(height),
                        static_cast<int>(width),
                        batch * num_refs,
                        static_cast<int>(num_refs),
                        transform,
                        inverse,
                        kaiser,
                        PerChannel{{threshold_y, threshold_u, threshold_v}}};
  return run<false>(args, max_group, batch * kChannels * height * width, out, exact,
                    static_cast<cudaStream_t>(stream));
}

const char* launch_bm3d_wiener(const float* noisy, const float* basic, const int32_t* indices, int64_t* numerator,
                               int64_t* denominator, float* out, int64_t batch, int64_t height, int64_t width,
                               int64_t num_refs, int64_t max_group, const float* transform, const float* inverse,
                               const float* kaiser, float sigma2_y, float sigma2_u, float sigma2_v, bool exact,
                               void* stream) {
  const FilterArgs args{noisy,
                        basic,
                        indices,
                        numerator,
                        denominator,
                        static_cast<int>(height),
                        static_cast<int>(width),
                        batch * num_refs,
                        static_cast<int>(num_refs),
                        transform,
                        inverse,
                        kaiser,
                        PerChannel{{sigma2_y, sigma2_u, sigma2_v}}};
  return run<true>(args, max_group, batch * kChannels * height * width, out, exact,
                   static_cast<cudaStream_t>(stream));
}
