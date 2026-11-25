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

template <bool Exact>
__device__ __forceinline__ float patch_ssd(const float* candidate, const float* reference, int row_stride) {
  using A = Arith<Exact>;
  float total = 0.0f;
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
    const float* c = candidate + r * row_stride;
    const float* p = reference + r * row_stride;
    float d = A::sub(c[0], p[0]);
    float row = A::mul(d, d);
#pragma unroll
    for (int x = 1; x < kPatch; ++x) {
      d = A::sub(c[x], p[x]);
      row = A::madd(d, d, row);
    }
    total = r == 0 ? row : A::add(total, row);
  }
  return total;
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

  uint32_t bits[Slots];
  int count = 0;
#pragma unroll
  for (int j = 0; j < Slots; ++j) {
    const int c = lane + j * bm3d::kWarpSize;
    bits[j] = kNoMatch;
    if (c < num_candidates) {
      const int cy = wy0 + c / window_width;
      const int cx = wx0 + c % window_width;
      const float ssd =
          patch_ssd<Exact>(region + (cy - y_lo) * region_width + (cx - x_lo), reference_patch, region_width);
      if (c == reference || (strict ? ssd < threshold : ssd <= threshold)) {
        bits[j] = __float_as_uint(ssd);
        ++count;
      }
    }
  }
  count = bm3d::warp_sum(count, bm3d::kFullMask, bm3d::kWarpSize);
  const int group_size = bm3d::floor_power_of_two(min(count, MaxGroup));

  // lane i keeps the i-th smallest key
  int position = -1;
  for (int round = 0; round < group_size; ++round) {
    uint64_t best = ~uint64_t{0};
#pragma unroll
    for (int j = 0; j < Slots; ++j) {
      const uint64_t key = selection_key(bits[j], lane + j * bm3d::kWarpSize, reference);
      best = key < best ? key : best;
    }
    best = bm3d::warp_min(best, bm3d::kFullMask, bm3d::kWarpSize);
    const int winner = static_cast<int>(best & 0x7fffffffu);
#pragma unroll
    for (int j = 0; j < Slots; ++j) {
      if (lane + j * bm3d::kWarpSize == winner) {
        bits[j] = kNoMatch;
      }
    }
    if (lane == round) {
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
