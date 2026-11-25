#include <cuda_runtime.h>

#include <algorithm>

#include "bm3d_common.cuh"
#include "bm3d_match.h"

namespace {

using bm3d::Arith;

constexpr int kPatch = 8;
// a thread block handles a tile of kTileRows x kTileCols reference blocks, one warp each
constexpr int kTileRows = 2;
constexpr int kTileCols = 4;
constexpr int kThreads = kTileRows * kTileCols * bm3d::kWarpSize;
// SSD bits of a slot without a (remaining) match; above the bits of every finite or infinite SSD
constexpr uint32_t kNoMatch = 0xffffffffu;
constexpr int kMaxSharedBytes = 48 * 1024;

// Selection key: SSD bits, then whether the candidate isn't the reference block, then the candidate
// index in raster order of the clipped search window, which orders like the flat canvas position.
__device__ __forceinline__ uint64_t selection_key(uint32_t bits, int candidate, int reference) {
  return (static_cast<uint64_t>(bits) << 32) | (static_cast<uint64_t>(candidate != reference) << 31) |
         static_cast<uint64_t>(candidate);
}

// keys each lane keeps sorted during selection
constexpr int kListSize = 4;
constexpr uint64_t kNoKey = ~uint64_t{0};

// Fill `list` with the lane's kListSize smallest keys, ascending, padded with kNoKey; with `bounded`, only
// keys above `floor`. Slots without a match have SSD bits kNoMatch and are skipped.
template <int Slots>
__device__ __forceinline__ void fill_list(uint64_t (&list)[kListSize], const uint32_t (&bits)[Slots], int lane,
                                          int reference, uint64_t floor, bool bounded) {
#pragma unroll
  for (int i = 0; i < kListSize; ++i) {
    list[i] = kNoKey;
  }
#pragma unroll
  for (int j = 0; j < Slots; ++j) {
    uint64_t key = selection_key(bits[j], lane + j * bm3d::kWarpSize, reference);
    if (bits[j] == kNoMatch || (bounded && key <= floor)) {
      continue;
    }
    // insertion into the sorted list, dropping the largest
#pragma unroll
    for (int i = 0; i < kListSize; ++i) {
      const uint64_t smaller = key < list[i] ? key : list[i];
      key = key < list[i] ? list[i] : key;
      list[i] = smaller;
    }
  }
}

// SSDs of Chunk candidate patches at `offsets` in `region` with the reference patch, each summed row by row
// from left to right and then over the rows from top to bottom. Every reference pixel is loaded once for
// all candidates of the chunk.
template <bool Exact, int Chunk>
__device__ __forceinline__ void chunk_ssd(float (&total)[Chunk], const float* region, const int (&offsets)[Chunk],
                                          const float* reference, int row_stride) {
  using A = Arith<Exact>;
  float row[Chunk];
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
#pragma unroll
    for (int x = 0; x < kPatch; ++x) {
      const float p = reference[r * row_stride + x];
#pragma unroll
      for (int i = 0; i < Chunk; ++i) {
        const float d = A::sub(region[offsets[i] + r * row_stride + x], p);
        row[i] = x == 0 ? A::mul(d, d) : A::madd(d, d, row[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < Chunk; ++i) {
      total[i] = r == 0 ? row[i] : A::add(total[i], row[i]);
    }
  }
}

// Slots: candidates per lane, at least ceil(search_size^2 / 32)
template <bool Exact, int MaxGroup, int Slots>
__global__ void __launch_bounds__(kThreads) block_match_kernel(const float* __restrict__ luma,
                                                                int32_t* __restrict__ out, int height, int width,
                                                                int margin, int step, int radius, int num_rows,
                                                                int num_cols, float threshold, bool strict) {
  extern __shared__ float region[];
  const float* image = luma + static_cast<int64_t>(blockIdx.z) * height * width;
  const int inner_height = height - 2 * margin;
  const int inner_width = width - 2 * margin;
  const int last_y = height - kPatch;
  const int last_x = width - kPatch;

  // load the union of the tile's search windows
  const int row0 = blockIdx.y * kTileRows;
  const int col0 = blockIdx.x * kTileCols;
  const int row1 = min(row0 + kTileRows, num_rows) - 1;
  const int col1 = min(col0 + kTileCols, num_cols) - 1;
  const int y_lo = max(0, bm3d::reference_position(row0, margin, inner_height, kPatch, step) - radius);
  const int x_lo = max(0, bm3d::reference_position(col0, margin, inner_width, kPatch, step) - radius);
  const int y_hi = min(last_y, bm3d::reference_position(row1, margin, inner_height, kPatch, step) + radius) + kPatch;
  const int x_hi = min(last_x, bm3d::reference_position(col1, margin, inner_width, kPatch, step) + radius) + kPatch;
  const int region_width = x_hi - x_lo;
  const int region_size = (y_hi - y_lo) * region_width;
  for (int i = threadIdx.x; i < region_size; i += blockDim.x) {
    const int r = i / region_width;
    region[i] = image[static_cast<int64_t>(y_lo + r) * width + x_lo + (i - r * region_width)];
  }
  __syncthreads();

  const int warp = threadIdx.x / bm3d::kWarpSize;
  const int lane = threadIdx.x % bm3d::kWarpSize;
  const int grid_row = row0 + warp / kTileCols;
  const int grid_col = col0 + warp % kTileCols;
  if (grid_row >= num_rows || grid_col >= num_cols) {
    return;
  }
  const int ry = bm3d::reference_position(grid_row, margin, inner_height, kPatch, step);
  const int rx = bm3d::reference_position(grid_col, margin, inner_width, kPatch, step);
  const int wy0 = max(0, ry - radius);
  const int wx0 = max(0, rx - radius);
  const int window_width = min(last_x, rx + radius) - wx0 + 1;
  const int num_candidates = (min(last_y, ry + radius) - wy0 + 1) * window_width;
  const int reference = (ry - wy0) * window_width + (rx - wx0);
  const float* reference_patch = region + (ry - y_lo) * region_width + (rx - x_lo);

  constexpr int kChunk = Slots < 8 ? Slots : 8;
  static_assert(Slots % kChunk == 0, "Slots must be a multiple of the chunk size");
  const int reference_offset = (ry - y_lo) * region_width + (rx - x_lo);
  uint32_t bits[Slots];
  int count = 0;
#pragma unroll
  for (int j0 = 0; j0 < Slots; j0 += kChunk) {
    // the slots of a chunk lie beyond the window for every lane, or not
    if (j0 * bm3d::kWarpSize >= num_candidates) {
#pragma unroll
      for (int i = 0; i < kChunk; ++i) {
        bits[j0 + i] = kNoMatch;
      }
      continue;
    }
    int offsets[kChunk];
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      const int c = lane + (j0 + i) * bm3d::kWarpSize;
      const int cy = wy0 + c / window_width;
      const int cx = wx0 + c % window_width;
      // candidates beyond the window read the reference patch, which stays within the region
      offsets[i] = c < num_candidates ? (cy - y_lo) * region_width + (cx - x_lo) : reference_offset;
    }
    float ssd[kChunk];
    chunk_ssd<Exact, kChunk>(ssd, region, offsets, reference_patch, region_width);
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      const int c = lane + (j0 + i) * bm3d::kWarpSize;
      const bool match =
          c < num_candidates && (c == reference || (strict ? ssd[i] < threshold : ssd[i] <= threshold));
      bits[j0 + i] = match ? __float_as_uint(ssd[i]) : kNoMatch;
      count += match;
    }
  }
  const int lane_matches = count;
  count = bm3d::warp_sum(count, bm3d::kFullMask, bm3d::kWarpSize);
  const int group_size = bm3d::floor_power_of_two(min(count, MaxGroup));

  // Each lane keeps its kListSize smallest remaining keys sorted; a round takes the warp minimum of the
  // list heads, and only the winning lane pops it, refilling its list from its slots once it runs empty.
  // Lane i keeps the i-th smallest key.
  uint64_t list[kListSize];
#pragma unroll
  for (int i = 0; i < kListSize; ++i) {
    list[i] = kNoKey;
  }
  int popped = 0;
  uint64_t last_popped = 0;
  int position = -1;
  for (int round = 0; round < group_size; ++round) {
    if (list[0] == kNoKey && popped < lane_matches) {
      fill_list<Slots>(list, bits, lane, reference, last_popped, popped > 0);
    }
    const uint64_t best = bm3d::warp_min(list[0], bm3d::kFullMask, bm3d::kWarpSize);
    if (list[0] == best) {
#pragma unroll
      for (int i = 0; i + 1 < kListSize; ++i) {
        list[i] = list[i + 1];
      }
      list[kListSize - 1] = kNoKey;
      ++popped;
      last_popped = best;
    }
    if (lane == round) {
      const int winner = static_cast<int>(best & 0x7fffffffu);
      position = (wy0 + winner / window_width) * width + wx0 + winner % window_width;
    }
  }
  if (lane < MaxGroup) {
    const int64_t group = static_cast<int64_t>(blockIdx.z) * num_rows * num_cols + grid_row * num_cols + grid_col;
    out[group * MaxGroup + lane] = position;
  }
}

template <bool Exact, int MaxGroup, int Slots>
cudaError_t launch(dim3 grid, int shared_bytes, cudaStream_t stream, const float* luma, int32_t* out, int height,
                   int width, int margin, int step, int radius, int num_rows, int num_cols, float threshold,
                   bool strict) {
  block_match_kernel<Exact, MaxGroup, Slots><<<grid, kThreads, shared_bytes, stream>>>(
      luma, out, height, width, margin, step, radius, num_rows, num_cols, threshold, strict);
  return cudaGetLastError();
}

template <bool Exact, int MaxGroup>
cudaError_t launch_slots(int slots_needed, dim3 grid, int shared_bytes, cudaStream_t stream, const float* luma,
                         int32_t* out, int height, int width, int margin, int step, int radius, int num_rows,
                         int num_cols, float threshold, bool strict) {
  if (slots_needed <= 4) {
    return launch<Exact, MaxGroup, 4>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
                                      num_rows, num_cols, threshold, strict);
  }
  if (slots_needed <= 16) {
    return launch<Exact, MaxGroup, 16>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
                                       num_rows, num_cols, threshold, strict);
  }
  return launch<Exact, MaxGroup, 48>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
                                     num_rows, num_cols, threshold, strict);
}

}  // namespace

const char* launch_bm3d_block_match(const float* luma, int32_t* out, int64_t batch, int64_t height, int64_t width,
                                    int64_t margin, int64_t patch_size, int64_t step, int64_t search_size,
                                    int64_t max_group, float threshold, bool strict, bool exact, void* stream) {
  if (patch_size != kPatch) {
    return "bm3d_block_match: patch_size must be 8";
  }
  if (max_group != 16 && max_group != 32) {
    return "bm3d_block_match: max_group must be 16 or 32";
  }
  if (search_size < 1 || search_size % 2 == 0 || search_size > 39) {
    return "bm3d_block_match: search_size must be odd and at most 39";
  }
  if (step < 1) {
    return "bm3d_block_match: step must be positive";
  }
  const int64_t num_rows = bm3d_num_reference_positions(height, margin, patch_size, step);
  const int64_t num_cols = bm3d_num_reference_positions(width, margin, patch_size, step);
  if (batch == 0 || num_rows == 0 || num_cols == 0) {
    return nullptr;
  }
  const int64_t radius = search_size / 2;
  const int64_t region_rows = std::min<int64_t>(height, (kTileRows - 1) * step + 2 * radius + kPatch);
  const int64_t region_cols = std::min<int64_t>(width, (kTileCols - 1) * step + 2 * radius + kPatch);
  const int64_t shared_bytes = region_rows * region_cols * static_cast<int64_t>(sizeof(float));
  if (shared_bytes > kMaxSharedBytes) {
    return "bm3d_block_match: step and search_size need more shared memory than supported";
  }
  const dim3 grid(static_cast<unsigned>((num_cols + kTileCols - 1) / kTileCols),
                  static_cast<unsigned>((num_rows + kTileRows - 1) / kTileRows), static_cast<unsigned>(batch));
  if (grid.y > 65535 || batch > 65535) {
    return "bm3d_block_match: image or batch too large";
  }
  const int slots_needed = static_cast<int>((search_size * search_size + bm3d::kWarpSize - 1) / bm3d::kWarpSize);
  const auto s = static_cast<cudaStream_t>(stream);
  const int shared = static_cast<int>(shared_bytes);
  const int h = static_cast<int>(height);
  const int w = static_cast<int>(width);
  const int m = static_cast<int>(margin);
  const int st = static_cast<int>(step);
  const int r = static_cast<int>(radius);
  const int rows = static_cast<int>(num_rows);
  const int cols = static_cast<int>(num_cols);

  cudaError_t error;
  if (exact) {
    error = max_group == 16
                ? launch_slots<true, 16>(slots_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                         threshold, strict)
                : launch_slots<true, 32>(slots_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                         threshold, strict);
  } else {
    error = max_group == 16
                ? launch_slots<false, 16>(slots_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                          threshold, strict)
                : launch_slots<false, 32>(slots_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                          threshold, strict);
  }
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
