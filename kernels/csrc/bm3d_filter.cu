#include <cuda_runtime.h>

#include <climits>

#include "bm3d_common.cuh"
#include "bm3d_filter.h"

namespace {

using bm3d::Arith;
using bm3d::kPatch;
using bm3d::kPatchArea;

constexpr int kChannels = 3;

// Constants of a filter launch, passed by value: kernel parameters live in the constant bank, from where the
// multiplications read them directly, without registers or shared-memory loads.
struct Constants {
  float forward[kPatchArea];  // row-major 8x8 matrices
  float inverse[kPatchArea];
  float window[kPatchArea];
  float per_channel[kChannels];  // hard thresholds of step 1, noise variances of step 2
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
  // step 2 stages its Wiener coefficients in shared memory, 64 floats per thread; 256 threads measured slower
  return Wiener ? 128 : 256;
}

// Pixels of the shared-memory accumulators per block. They cover the bounding box of the patches of the
// block's consecutive groups within one row of reference blocks: 46 x 91 pixels for 16 groups of step 1
// and 46 x 55 for 4 groups of step 2 (search radius 19, step 3). Step 2 also stages its Wiener coefficients
// in this memory, which needs 64 floats per thread.
template <bool Wiener>
__host__ __device__ constexpr int accumulator_capacity() {
  return Wiener ? 2560 : 4224;
}

template <bool Wiener>
constexpr int shared_bytes() {
  return 2 * accumulator_capacity<Wiener>() * static_cast<int>(sizeof(unsigned long long));
}
static_assert(shared_bytes<true>() >= kPatchArea * threads_per_block<true>() * static_cast<int>(sizeof(float)),
              "the step 2 accumulators must hold the staged Wiener coefficients");

// Adds `value` modulo 2^64 to the sum at `i` of a shared array of Capacity low words followed by Capacity
// high words: the old low word tells whether the low addition carries into the high word. sm_89 has native
// shared atomics for 32-bit integers only; 64-bit ones are compare-and-swap loops.
template <int Capacity>
__device__ __forceinline__ void shared_add(unsigned* sums, int i, unsigned long long value) {
  const auto low = static_cast<unsigned>(value);
  const unsigned old = atomicAdd(sums + i, low);
  const unsigned carry = old + low < old ? 1u : 0u;
  atomicAdd(sums + Capacity + i, static_cast<unsigned>(value >> 32) + carry);
}

template <int Capacity>
__device__ __forceinline__ unsigned long long shared_value(const unsigned* sums, int i) {
  return (static_cast<unsigned long long>(sums[Capacity + i]) << 32) | sums[i];
}

template <bool Exact, int GroupLanes, bool Wiener>
__global__ void __launch_bounds__(threads_per_block<Wiener>(), Wiener ? 2 : 1)
    filter_kernel(const float* __restrict__ noisy, const float* __restrict__ basic,
                  const int32_t* __restrict__ indices, unsigned long long* __restrict__ numerator,
                  unsigned long long* __restrict__ denominator, int height, int width, int64_t num_groups,
                  int num_refs, const Constants constants) {
  using A = Arith<Exact>;
  constexpr int kBlockThreads = threads_per_block<Wiener>();
  constexpr int kCapacity = accumulator_capacity<Wiener>();
  __shared__ int box[4];  // min y, min x, max y, max x of the block's patch positions
  // numerator and denominator accumulators of the block's bounding box, row-major; step 2 first stages each
  // thread's Wiener coefficients here, element-major so that neighboring threads use neighboring banks
  // (keeping them in registers next to the noisy spectrum spills)
  extern __shared__ unsigned long long accumulators[];
  // each 64-bit sum is two 32-bit words, low words first, since sm_89 has native shared atomics for 32 bits only
  unsigned* local_numerator = reinterpret_cast<unsigned*>(accumulators);
  unsigned* local_denominator = local_numerator + 2 * kCapacity;
  float* staged = reinterpret_cast<float*>(accumulators);
  if (threadIdx.x == 0) {
    box[0] = box[1] = INT_MAX;
    box[2] = box[3] = -1;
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

  // Aggregate in shared memory if the bounding box of the block's patches fits and all its groups are of one
  // image; integer sums don't depend on the order, so both paths give the same result.
  if (holds_patch) {
    atomicMin(&box[0], py);
    atomicMin(&box[1], px);
    atomicMax(&box[2], py);
    atomicMax(&box[3], px);
  }
  __syncthreads();
  const int box_y = box[0];
  const int box_x = box[1];
  const int box_width = box[3] + kPatch - box_x;
  const int box_size = (box[2] + kPatch - box_y) * box_width;
  const int64_t first_group = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock;
  const int64_t last_group = min(first_group + kGroupsPerBlock, num_groups) - 1;
  const bool aggregate_locally = box[2] >= 0 && box_size <= kCapacity && first_group / num_refs == last_group / num_refs;
  const int64_t block_batch_offset = first_group / num_refs * kChannels * plane;

  // not unrolled: three copies of the filtering need more registers than are available
#pragma unroll 1
  for (int channel = 0; channel < kChannels; ++channel) {
    const int64_t base = batch_offset + channel * plane + static_cast<int64_t>(py) * width + px;
    // a select, not an indexed load, keeps the parameters out of local memory
    const float channel_value =
        channel == 0 ? constants.per_channel[0]
                     : (channel == 1 ? constants.per_channel[1] : constants.per_channel[2]);
    float x[kPatchArea];
    float weight;
    if constexpr (Wiener) {
      // Wiener coefficients from the basic estimate, W = B^2 / (B^2 + sigma^2)
      float w[kPatchArea];
      load_patch<GroupLanes>(w, basic, base, width, holds_patch);
      bm3d::transform_2d<Exact>(w, constants.forward);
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
      bm3d::transform_2d<Exact>(x, constants.forward);
      bm3d::haar_forward<Exact, GroupLanes>(x, slot, n);
#pragma unroll
      for (int e = 0; e < kPatchArea; ++e) {
        x[e] = A::mul(staged[e * kBlockThreads + threadIdx.x], x[e]);
      }
    } else {
      load_patch<GroupLanes>(x, noisy, base, width, holds_patch);
      bm3d::transform_2d<Exact>(x, constants.forward);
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
    bm3d::transform_2d<Exact>(x, constants.inverse);

    if (aggregate_locally) {
      __syncthreads();  // all threads are done with the staged Wiener coefficients
      for (int i = threadIdx.x; i < box_size; i += kBlockThreads) {
        local_numerator[i] = 0;
        local_numerator[kCapacity + i] = 0;
        local_denominator[i] = 0;
        local_denominator[kCapacity + i] = 0;
      }
      __syncthreads();
    }
    if (holds_patch) {
      const int local_base = (py - box_y) * box_width + (px - box_x);
#pragma unroll
      for (int r = 0; r < kPatch; ++r) {
#pragma unroll
        for (int c = 0; c < kPatch; ++c) {
          const float weighted_window = A::mul(weight, constants.window[r * kPatch + c]);
          const unsigned long long value = bm3d::to_fixed_point(A::mul(weighted_window, x[r * kPatch + c]));
          const unsigned long long weight_value = bm3d::to_fixed_point(weighted_window);
          if (aggregate_locally) {
            const int pixel = local_base + r * box_width + c;
            shared_add<kCapacity>(local_numerator, pixel, value);
            shared_add<kCapacity>(local_denominator, pixel, weight_value);
          } else {
            const int64_t pixel = base + r * width + c;
            atomicAdd(numerator + pixel, value);
            atomicAdd(denominator + pixel, weight_value);
          }
        }
      }
    }
    if (aggregate_locally) {
      __syncthreads();
      // every contribution has a positive weight, so pixels without one have a zero denominator
      const int64_t plane_offset = block_batch_offset + channel * plane;
      for (int i = threadIdx.x; i < box_size; i += kBlockThreads) {
        const unsigned long long weight_sum = shared_value<kCapacity>(local_denominator, i);
        if (weight_sum != 0) {
          const int64_t pixel = plane_offset + static_cast<int64_t>(box_y + i / box_width) * width + box_x + i % box_width;
          atomicAdd(numerator + pixel, shared_value<kCapacity>(local_numerator, i));
          atomicAdd(denominator + pixel, weight_sum);
        }
      }
    }
    __syncthreads();  // the accumulators are reused by the next channel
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
  Constants constants;
};

// Kernel constants from host matrices and per-channel values.
Constants make_constants(const float* transform, const float* inverse, const float* kaiser, float y, float u,
                         float v) {
  Constants constants{};
  for (int i = 0; i < kPatchArea; ++i) {
    constants.forward[i] = transform[i];
    constants.inverse[i] = inverse[i];
    constants.window[i] = kaiser[i];
  }
  constants.per_channel[0] = y;
  constants.per_channel[1] = u;
  constants.per_channel[2] = v;
  return constants;
}

template <bool Exact, int GroupLanes, bool Wiener>
cudaError_t launch_filter(const FilterArgs& a, cudaStream_t stream) {
  constexpr int kBlockThreads = threads_per_block<Wiener>();
  constexpr int kGroupsPerBlock = kBlockThreads / GroupLanes;
  const auto blocks = static_cast<unsigned>((a.num_groups + kGroupsPerBlock - 1) / kGroupsPerBlock);
  const cudaError_t error = cudaFuncSetAttribute(filter_kernel<Exact, GroupLanes, Wiener>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes<Wiener>());
  if (error != cudaSuccess) {
    return error;
  }
  filter_kernel<Exact, GroupLanes, Wiener><<<blocks, kBlockThreads, shared_bytes<Wiener>(), stream>>>(
      a.noisy, a.basic, a.indices, reinterpret_cast<unsigned long long*>(a.numerator),
      reinterpret_cast<unsigned long long*>(a.denominator), a.height, a.width, a.num_groups, a.num_refs, a.constants);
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
                        make_constants(transform, inverse, kaiser, threshold_y, threshold_u, threshold_v)};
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
                        make_constants(transform, inverse, kaiser, sigma2_y, sigma2_u, sigma2_v)};
  return run<true>(args, max_group, batch * kChannels * height * width, out, exact,
                   static_cast<cudaStream_t>(stream));
}
