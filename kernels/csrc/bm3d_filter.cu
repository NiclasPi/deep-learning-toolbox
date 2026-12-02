#include <cuda_runtime.h>

#include <climits>

#include "bm3d_common.cuh"
#include "bm3d_filter.h"

namespace {

using bm3d::Arith;
using bm3d::kPatch;
using bm3d::kPatchArea;

constexpr int kChannels = 3;
// Each patch is split across a pair of threads: half 0 holds rows 0-3 and half 1 rows 4-7 for the row
// pass, then half 0 columns 0-3 and half 1 columns 4-7 for the column pass and everything after it.
constexpr int kHalf = kPatch / 2;
constexpr int kHalfArea = kPatchArea / 2;
constexpr int kBlockThreads = 256;
// Floats of a pair's tile: its patch plus 4 floats of padding, so that the float4 accesses of 8 consecutive
// lanes hit distinct banks. The padding also passes scalars between the two halves.
constexpr int kTileStride = kPatchArea + 4;

// Pixels of the shared-memory accumulators per block. They cover the bounding box of the patches of the
// block's consecutive groups within one row of reference blocks: 46 x 67 pixels for 8 groups of 16 and
// 46 x 55 for 4 groups of 32 (search radius 19, step 3). At 48.25 KiB, two blocks fit in an SM's 100 KiB.
constexpr int kCapacity = 3088;
constexpr int kSharedBytes = 2 * kCapacity * static_cast<int>(sizeof(unsigned long long));
static_assert(kSharedBytes >= kBlockThreads / 2 * kTileStride * static_cast<int>(sizeof(float)),
              "the accumulators must hold the tiles of all pairs");

// Constants of a filter launch, passed by value: kernel parameters live in the constant bank, from where the
// multiplications read them directly, without registers or shared-memory loads.
struct Constants {
  float forward[kPatchArea];  // row-major 8x8 matrices
  float inverse[kPatchArea];
  float window[kPatchArea];
  float per_channel[kChannels];  // hard thresholds of step 1, noise variances of step 2
};

// Loads the half's 4 rows of a patch, x[i * kPatch + c]; `base` is the position of the half's first row.
__device__ __forceinline__ void load_rows(float (&x)[kHalfArea], const float* __restrict__ canvas, int64_t base,
                                          int width, bool holds_patch) {
#pragma unroll
  for (int i = 0; i < kHalf; ++i) {
#pragma unroll
    for (int c = 0; c < kPatch; ++c) {
      x[i * kPatch + c] = holds_patch ? __ldg(canvas + base + i * width + c) : 0.0f;
    }
  }
}

// Barrier of the threads of a group, which includes both threads of each pair: one warp for groups of 16,
// two warps for groups of 32.
template <int GroupLanes>
__device__ __forceinline__ void pair_sync() {
  if constexpr (GroupLanes == bm3d::kWarpSize) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}

// Moves the pair's patch from rows (x[i * kPatch + c], row kHalf * half + i) to columns (x[r * kHalf + j],
// column kHalf * half + j) through the pair's row-major tile. All threads of the block must call it.
template <int GroupLanes>
__device__ __forceinline__ void rows_to_columns(float (&x)[kHalfArea], float* tile, int half) {
#pragma unroll
  for (int i = 0; i < kHalf; ++i) {
#pragma unroll
    for (int c = 0; c < kPatch; c += 4) {
      const int e = i * kPatch + c;
      *reinterpret_cast<float4*>(tile + (kHalf * half + i) * kPatch + c) =
          make_float4(x[e], x[e + 1], x[e + 2], x[e + 3]);
    }
  }
  pair_sync<GroupLanes>();
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
    const float4 v = *reinterpret_cast<const float4*>(tile + r * kPatch + kHalf * half);
    x[r * kHalf] = v.x;
    x[r * kHalf + 1] = v.y;
    x[r * kHalf + 2] = v.z;
    x[r * kHalf + 3] = v.w;
  }
  pair_sync<GroupLanes>();
}

// The group layout, for the Haar transform across the group in registers: thread t = half * GroupLanes + slot
// of a group holds coefficients t + k * 2 * GroupLanes (raster order, k < kGroupPositions) of all GroupLanes
// patches of the group, x[k * GroupLanes + s] for patch s. The group's tiles are consecutive, so a warp's
// threads access consecutive floats of one tile.
template <int GroupLanes>
__host__ __device__ constexpr int group_positions() {
  return kHalfArea / GroupLanes;
}

// Stores the group layout to the group's tiles, as row-major patches.
template <int GroupLanes>
__device__ __forceinline__ void store_group(const float (&x)[kHalfArea], float* group_tiles, int group_thread) {
#pragma unroll
  for (int k = 0; k < group_positions<GroupLanes>(); ++k) {
#pragma unroll
    for (int s = 0; s < GroupLanes; ++s) {
      group_tiles[s * kTileStride + group_thread + k * 2 * GroupLanes] = x[k * GroupLanes + s];
    }
  }
}

// Moves the pair's patch from columns (x[r * kHalf + j], column kHalf * half + j) to the group layout through
// the group's tiles. All threads of the block must call it.
template <int GroupLanes>
__device__ __forceinline__ void columns_to_group(float (&x)[kHalfArea], float* tile, const float* group_tiles,
                                                 int half, int group_thread) {
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
    *reinterpret_cast<float4*>(tile + r * kPatch + kHalf * half) =
        make_float4(x[r * kHalf], x[r * kHalf + 1], x[r * kHalf + 2], x[r * kHalf + 3]);
  }
  pair_sync<GroupLanes>();
#pragma unroll
  for (int k = 0; k < group_positions<GroupLanes>(); ++k) {
#pragma unroll
    for (int s = 0; s < GroupLanes; ++s) {
      x[k * GroupLanes + s] = group_tiles[s * kTileStride + group_thread + k * 2 * GroupLanes];
    }
  }
  pair_sync<GroupLanes>();
}

// Moves the group layout to the half's rows of the pair's patch (x[i * kPatch + c], row kHalf * half + i)
// through the group's tiles. All threads of the block must call it.
template <int GroupLanes>
__device__ __forceinline__ void group_to_rows(float (&x)[kHalfArea], const float* tile, float* group_tiles,
                                              int half, int group_thread) {
  store_group<GroupLanes>(x, group_tiles, group_thread);
  pair_sync<GroupLanes>();
#pragma unroll
  for (int i = 0; i < kHalf; ++i) {
#pragma unroll
    for (int c = 0; c < kPatch; c += 4) {
      const int e = i * kPatch + c;
      const float4 v = *reinterpret_cast<const float4*>(tile + (kHalf * half + i) * kPatch + c);
      x[e] = v.x;
      x[e + 1] = v.y;
      x[e + 2] = v.z;
      x[e + 3] = v.w;
    }
  }
  pair_sync<GroupLanes>();
}

// The 3D spectrum of the group in the group layout: the 2D transform with `forward` of each patch, then Haar
// across the group. All threads of the block must call it.
template <bool Exact, int GroupLanes>
__device__ __forceinline__ void forward_spectrum(float (&x)[kHalfArea], const float* __restrict__ canvas,
                                                 int64_t half_base, int width, bool holds_patch,
                                                 const float (&forward)[kPatchArea], float* tile,
                                                 const float* group_tiles, int half, int group_thread, int n) {
  load_rows(x, canvas, half_base, width, holds_patch);
  bm3d::transform_rows<Exact, kHalf>(x, forward);
  rows_to_columns<GroupLanes>(x, tile, half);
  bm3d::transform_columns<Exact, kHalf>(x, forward);
  columns_to_group<GroupLanes>(x, tile, group_tiles, half, group_thread);
  bm3d::haar_forward<Exact, GroupLanes, group_positions<GroupLanes>()>(x, n);
}

// Sum of w^2 over the pair's whole patch, w in the group layout, summed sequentially in raster order like the
// reference; both threads of the pair compute it. All threads of the block must call it.
template <bool Exact, int GroupLanes>
__device__ __forceinline__ float patch_norm2(const float (&w)[kHalfArea], const float* tile, float* group_tiles,
                                             int group_thread) {
  using A = Arith<Exact>;
  store_group<GroupLanes>(w, group_tiles, group_thread);
  pair_sync<GroupLanes>();
  float norm2 = 0.0f;
#pragma unroll
  for (int e = 0; e < kPatchArea; e += 4) {
    const float4 v = *reinterpret_cast<const float4*>(tile + e);
    norm2 = e == 0 ? A::mul(v.x, v.x) : A::madd(v.x, v.x, norm2);
    norm2 = A::madd(v.y, v.y, norm2);
    norm2 = A::madd(v.z, v.z, norm2);
    norm2 = A::madd(v.w, v.w, norm2);
  }
  pair_sync<GroupLanes>();
  return norm2;
}

// Sum of an int over the 2 * GroupLanes threads of a group, returned to all of them. All threads of the
// block must call it.
template <int GroupLanes>
__device__ __forceinline__ int group_sum(int value, float* tile, int half) {
  value = bm3d::segment_sum<GroupLanes>(value);
  if constexpr (GroupLanes == bm3d::kWarpSize) {
    int* scalars = reinterpret_cast<int*>(tile + kPatchArea);
    scalars[half] = value;
    __syncthreads();
    value += scalars[1 - half];
    __syncthreads();
  } else {
    value += __shfl_xor_sync(bm3d::kFullMask, value, GroupLanes);
  }
  return value;
}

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

// Width and pixel count of a block's box {min y, min x, max y, max x}. The filter kernel reads them from
// shared memory where it needs them, instead of keeping them in registers through its channel loop.
__device__ __forceinline__ int box_width(const int* box) { return box[3] + kPatch - box[1]; }
__device__ __forceinline__ int box_size(const int* box) { return (box[2] + kPatch - box[0]) * box_width(box); }

// Collaborative filtering and aggregation of both BM3D steps. One group per 2 * GroupLanes threads: the
// thread pair of `slot` holds patch `slot` of the group, one half each, for the 2D transforms. The halves are
// two lane segments of one warp for groups of 16 and two warps for groups of 32. For the Haar transform across
// the group and the shrinkage, the threads hold the group layout (see group_positions). Step 1 (Wiener =
// false) hard-thresholds the spectrum of `noisy`; step 2 (Wiener = true) scales it by Wiener coefficients from
// the spectrum of `basic`.
template <bool Exact, int GroupLanes, bool Wiener>
__global__ void __launch_bounds__(kBlockThreads, 2)
    filter_kernel(const float* __restrict__ noisy, const float* __restrict__ basic,
                  const int32_t* __restrict__ indices, unsigned long long* __restrict__ numerator,
                  unsigned long long* __restrict__ denominator, int height, int width, int64_t num_groups,
                  int num_refs, const Constants constants) {
  using A = Arith<Exact>;
  __shared__ int box[4];  // min y, min x, max y, max x of the block's patch positions
  // numerator and denominator accumulators of the block's bounding box, row-major; during filtering, the
  // tiles of the pairs
  extern __shared__ unsigned long long accumulators[];
  // each 64-bit sum is two 32-bit words, low words first, since sm_89 has native shared atomics for 32 bits only
  unsigned* local_numerator = reinterpret_cast<unsigned*>(accumulators);
  unsigned* local_denominator = local_numerator + 2 * kCapacity;
  if (threadIdx.x == 0) {
    box[0] = box[1] = INT_MAX;
    box[2] = box[3] = -1;
  }
  __syncthreads();

  constexpr int kGroupThreads = 2 * GroupLanes;
  constexpr int kGroupsPerBlock = kBlockThreads / kGroupThreads;
  const int lane = threadIdx.x % bm3d::kWarpSize;
  const int slot = threadIdx.x % GroupLanes;
  const int half = threadIdx.x / GroupLanes % 2;
  const int segment_base = lane / GroupLanes * GroupLanes;
  const int local_group = threadIdx.x / kGroupThreads;
  const int group_thread = threadIdx.x % kGroupThreads;
  float* group_tiles = reinterpret_cast<float*>(accumulators) + local_group * GroupLanes * kTileStride;
  float* tile = group_tiles + slot * kTileStride;
  const int64_t group = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock + local_group;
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
  const int64_t first_group = static_cast<int64_t>(blockIdx.x) * kGroupsPerBlock;
  const int64_t last_group = min(first_group + kGroupsPerBlock, num_groups) - 1;
  const bool aggregate_locally =
      box[2] >= 0 && box_size(box) <= kCapacity && first_group / num_refs == last_group / num_refs;
  // computed once to keep few values live through the channel loop: the patch's offset in channel 0, the
  // half's first accumulator, and the block's image
  const int64_t patch_offset = batch_offset + static_cast<int64_t>(py) * width + px;
  const int local_base = (py - box_y) * box_width(box) + (px - box_x) + kHalf * half;
  const int block_image = static_cast<int>(first_group / num_refs);

  // not unrolled: three copies of the filtering need more registers than are available
#pragma unroll 1
  for (int channel = 0; channel < kChannels; ++channel) {
    const int64_t base = patch_offset + channel * plane;
    const int64_t half_base = base + static_cast<int64_t>(kHalf * half) * width;
    // a select, not an indexed load, keeps the parameters out of local memory
    const float channel_value =
        channel == 0 ? constants.per_channel[0]
                     : (channel == 1 ? constants.per_channel[1] : constants.per_channel[2]);
    // the group layout from forward_spectrum to group_to_rows, around it the half's rows or columns
    float x[kHalfArea];
    float weight;
    forward_spectrum<Exact, GroupLanes>(x, noisy, half_base, width, holds_patch, constants.forward, tile,
                                        group_tiles, half, group_thread, n);
    if constexpr (Wiener) {
      // Wiener coefficients from the basic estimate, W = B^2 / (B^2 + sigma^2), applied as they are computed,
      // so that only the noisy spectrum stays live while the tiles hold W for its norm
      float w[kHalfArea];
      forward_spectrum<Exact, GroupLanes>(w, basic, half_base, width, holds_patch, constants.forward, tile,
                                          group_tiles, half, group_thread, n);
      const float sigma2 = channel_value;
#pragma unroll
      for (int e = 0; e < kHalfArea; ++e) {
        const float energy = A::mul(w[e], w[e]);
        w[e] = A::div(energy, A::add(energy, sigma2));
        x[e] = A::mul(w[e], x[e]);
      }
      float norm2 = patch_norm2<Exact, GroupLanes>(w, tile, group_tiles, group_thread);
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
    } else {
      const float threshold = channel_value;
      int retained = 0;
#pragma unroll
      for (int e = 0; e < kHalfArea; ++e) {
        const bool keep = fabsf(x[e]) > threshold;
        // x[e] belongs to patch e % GroupLanes; groups are filled from patch 0
        retained += keep && e % GroupLanes < n;
        x[e] = keep ? x[e] : 0.0f;
      }
      retained = group_sum<GroupLanes>(retained, tile, half);
      weight = retained > 0 ? A::div(1.0f, static_cast<float>(retained)) : 1.0f;
    }

    bm3d::haar_inverse<Exact, GroupLanes, group_positions<GroupLanes>()>(x, n);
    group_to_rows<GroupLanes>(x, tile, group_tiles, half, group_thread);
    bm3d::transform_rows<Exact, kHalf>(x, constants.inverse);
    rows_to_columns<GroupLanes>(x, tile, half);
    bm3d::transform_columns<Exact, kHalf>(x, constants.inverse);

    if (aggregate_locally) {
      __syncthreads();  // all threads are done with their tiles
      const int size = box_size(box);
      for (int i = threadIdx.x; i < size; i += kBlockThreads) {
        local_numerator[i] = 0;
        local_numerator[kCapacity + i] = 0;
        local_denominator[i] = 0;
        local_denominator[kCapacity + i] = 0;
      }
      __syncthreads();
    }
    if (holds_patch && aggregate_locally) {
      // an opaque copy of `half` keeps the compiler from hoisting the window selects below out of the channel
      // loop, which would hold 32 registers through the filtering
      int window_half;
      asm volatile("mov.b32 %0, %1;" : "=r"(window_half) : "r"(half));
      const int row_stride = box_width(box);
#pragma unroll
      for (int r = 0; r < kPatch; ++r) {
#pragma unroll
        for (int j = 0; j < kHalf; ++j) {
          // a select of two constant-bank operands; an indexed load would read two addresses per warp
          const float window =
              window_half == 0 ? constants.window[r * kPatch + j] : constants.window[r * kPatch + kHalf + j];
          const float weighted_window = A::mul(weight, window);
          const int pixel = local_base + r * row_stride + j;
          shared_add<kCapacity>(local_numerator, pixel,
                                bm3d::to_fixed_point(A::mul(weighted_window, x[r * kHalf + j])));
          shared_add<kCapacity>(local_denominator, pixel, bm3d::to_fixed_point(weighted_window));
        }
      }
    } else if (holds_patch) {
      // Global atomics, for the rare blocks whose box doesn't fit. The values go through the half's part of
      // the tile, free here, so that a rolled loop with few registers adds them.
      float* staged = tile + kHalfArea * half;
#pragma unroll
      for (int e = 0; e < kHalfArea; e += 4) {
        *reinterpret_cast<float4*>(staged + e) = make_float4(x[e], x[e + 1], x[e + 2], x[e + 3]);
      }
      const int64_t global_base = base + kHalf * half;
#pragma unroll 1
      for (int e = 0; e < kHalfArea; ++e) {
        const int r = e / kHalf;
        const int j = e % kHalf;
        const float weighted_window = A::mul(weight, constants.window[r * kPatch + kHalf * half + j]);
        const int64_t pixel = global_base + r * width + j;
        atomicAdd(numerator + pixel, bm3d::to_fixed_point(A::mul(weighted_window, staged[e])));
        atomicAdd(denominator + pixel, bm3d::to_fixed_point(weighted_window));
      }
    }
    if (aggregate_locally) {
      __syncthreads();
      // every contribution has a positive weight, so pixels without one have a zero denominator
      const int64_t box_offset = (static_cast<int64_t>(block_image) * kChannels + channel) * plane +
                                 static_cast<int64_t>(box[0]) * width + box[1];
      const int size = box_size(box);
      const int row_stride = box_width(box);
      for (int i = threadIdx.x; i < size; i += kBlockThreads) {
        const unsigned long long weight_sum = shared_value<kCapacity>(local_denominator, i);
        if (weight_sum != 0) {
          const int64_t pixel = box_offset + static_cast<int64_t>(i / row_stride) * width + i % row_stride;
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
  constexpr int kGroupsPerBlock = kBlockThreads / (2 * GroupLanes);
  const auto blocks = static_cast<unsigned>((a.num_groups + kGroupsPerBlock - 1) / kGroupsPerBlock);
  const cudaError_t error = cudaFuncSetAttribute(filter_kernel<Exact, GroupLanes, Wiener>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes);
  if (error != cudaSuccess) {
    return error;
  }
  filter_kernel<Exact, GroupLanes, Wiener><<<blocks, kBlockThreads, kSharedBytes, stream>>>(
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
