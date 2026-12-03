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

// A lane evaluates runs of kRun horizontally consecutive candidates. They share kPatch - 1 pixels of each row,
// so a row of a run takes kRun + kPatch - 1 candidate loads instead of kRun * kPatch. Runs tile each row of the
// search window from its left edge, in raster order; 13 tiles the 39-pixel window of the Normal Profile
// exactly, in 3 runs per row and 4 rounds of the warp.
constexpr int kRun = 13;
constexpr int kRunPixels = kRun + kPatch - 1;
// Floats behind the shared region: a run beyond the window's right edge reads up to kRun - 1 pixels past its row.
constexpr int kRegionPadding = kRun - 1;

// Selection key: SSD bits, then whether the candidate isn't the reference block, then its order, run * kRun +
// position in the run. Runs don't overlap and lie in raster order, so the order sorts the candidates like
// their flat canvas positions.
__device__ __forceinline__ uint64_t selection_key(uint32_t bits, int order, int reference_order) {
  return (static_cast<uint64_t>(bits) << 32) | (static_cast<uint64_t>(order != reference_order) << 31) |
         static_cast<uint64_t>(order);
}

constexpr uint64_t kNoKey = ~uint64_t{0};

// Keys each lane keeps sorted in the fallback selection, which refills them from all its slots. A run's
// neighboring candidates often are the best matches together and all lie in one lane, so larger groups need
// longer lists to refill them less often.
template <int MaxGroup>
__host__ __device__ constexpr int list_size() {
  return MaxGroup / 4;
}

// Order (see selection_key) of slot `slot` of `lane`: candidate slot % kRun of the lane's run in round
// slot / kRun.
__device__ __forceinline__ int slot_order(int lane, int slot) {
  return (slot / kRun * bm3d::kWarpSize + lane) * kRun + slot % kRun;
}

// Fill `list` with the lane's ListSize smallest keys, ascending, padded with kNoKey; with `bounded`, only
// keys above `floor`. Slots without a match have SSD bits kNoMatch and are skipped.
template <int ListSize, int Rounds>
__device__ __forceinline__ void fill_list(uint64_t (&list)[ListSize], const uint32_t (&bits)[Rounds * kRun],
                                          int lane, int reference_order, uint64_t floor, bool bounded) {
#pragma unroll
  for (int i = 0; i < ListSize; ++i) {
    list[i] = kNoKey;
  }
  // an opaque copy keeps the compiler from hoisting all slot orders out of the selection loop, which would
  // hold one register per slot
  int opaque_lane;
  asm volatile("mov.b32 %0, %1;" : "=r"(opaque_lane) : "r"(lane));
#pragma unroll
  for (int j = 0; j < Rounds * kRun; ++j) {
    uint64_t key = selection_key(bits[j], slot_order(opaque_lane, j), reference_order);
    if (bits[j] == kNoMatch || (bounded && key <= floor)) {
      continue;
    }
    // insertion into the sorted list, dropping the largest
#pragma unroll
    for (int i = 0; i < ListSize; ++i) {
      const uint64_t smaller = key < list[i] ? key : list[i];
      key = key < list[i] ? list[i] : key;
      list[i] = smaller;
    }
  }
}

// Slots each lane keeps for the bounded selection (see the kernel), staged in shared memory slot-major, so
// that the lanes' stores and loads hit distinct banks: the SSD bits, then the slot indices.
constexpr int kMaxKept = 16;
constexpr int kKeptWords = 2 * kMaxKept * bm3d::kWarpSize;
constexpr int kSelectionWords = kTileRows * kTileCols * kKeptWords;

__device__ __forceinline__ void compare_exchange(uint64_t& a, uint64_t& b) {
  const uint64_t smaller = b < a ? b : a;
  b = b < a ? a : b;
  a = smaller;
}

// Sorts 16 keys ascending with Batcher's odd-even merge sort, 63 comparators.
__device__ __forceinline__ void sort16(uint64_t (&x)[kMaxKept]) {
  static_assert(kMaxKept == 16, "the network sorts 16 keys");
  constexpr int kPairs[63][2] = {
      {0, 1},   {2, 3},   {0, 2},   {1, 3},   {1, 2},   {4, 5},   {6, 7},   {4, 6},   {5, 7},   {5, 6},
      {0, 4},   {2, 6},   {2, 4},   {1, 5},   {3, 7},   {3, 5},   {1, 2},   {3, 4},   {5, 6},   {8, 9},
      {10, 11}, {8, 10},  {9, 11},  {9, 10},  {12, 13}, {14, 15}, {12, 14}, {13, 15}, {13, 14}, {8, 12},
      {10, 14}, {10, 12}, {9, 13},  {11, 15}, {11, 13}, {9, 10},  {11, 12}, {13, 14}, {0, 8},   {4, 12},
      {4, 8},   {2, 10},  {6, 14},  {6, 10},  {2, 4},   {6, 8},   {10, 12}, {1, 9},   {5, 13},  {5, 9},
      {3, 11},  {7, 15},  {7, 11},  {3, 5},   {7, 9},   {11, 13}, {1, 2},   {3, 4},   {5, 6},   {7, 8},
      {9, 10},  {11, 12}, {13, 14}};
#pragma unroll
  for (int p = 0; p < 63; ++p) {
    compare_exchange(x[kPairs[p][0]], x[kPairs[p][1]]);
  }
}

// Drops the head of a sorted list.
template <int ListSize>
__device__ __forceinline__ void pop(uint64_t (&list)[ListSize]) {
#pragma unroll
  for (int i = 0; i + 1 < ListSize; ++i) {
    list[i] = list[i + 1];
  }
  list[ListSize - 1] = kNoKey;
}

// SSDs of the kRun candidate patches whose top-left pixels are candidates[0 .. kRun - 1] with the reference
// patch, each summed row by row from left to right and then over the rows from top to bottom. Each pixel of
// a row is loaded once for all candidates of the run.
template <bool Exact>
__device__ __forceinline__ void run_ssd(float (&total)[kRun], const float* candidates, const float* reference,
                                        int row_stride) {
  using A = Arith<Exact>;
#pragma unroll
  for (int r = 0; r < kPatch; ++r) {
    float pixels[kRunPixels];
#pragma unroll
    for (int t = 0; t < kRunPixels; ++t) {
      pixels[t] = candidates[r * row_stride + t];
    }
    float row[kRun];
#pragma unroll
    for (int x = 0; x < kPatch; ++x) {
      const float p = reference[r * row_stride + x];
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        const float d = A::sub(pixels[x + i], p);
        row[i] = x == 0 ? A::mul(d, d) : A::madd(d, d, row[i]);
      }
    }
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      total[i] = r == 0 ? row[i] : A::add(total[i], row[i]);
    }
  }
}

// Rounds: runs per lane, at least ceil(search_size * ceil(search_size / kRun) / 32)
template <bool Exact, int MaxGroup, int Rounds>
__global__ void __launch_bounds__(kThreads) block_match_kernel(const float* __restrict__ luma,
                                                                int32_t* __restrict__ out, int height, int width,
                                                                int margin, int step, int radius, int num_rows,
                                                                int num_cols, float threshold, bool strict) {
  // the warps' staging for the bounded selection, then the region
  extern __shared__ float shared[];
  uint32_t* const selection = reinterpret_cast<uint32_t*>(shared);
  float* const region = shared + kSelectionWords;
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
  // the padding behind the last row is read by runs extending beyond the window's last row
  for (int i = threadIdx.x; i < region_size + kRegionPadding; i += blockDim.x) {
    const int r = i / region_width;
    region[i] = i < region_size ? image[static_cast<int64_t>(y_lo + r) * width + x_lo + (i - r * region_width)] : 0.0f;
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
  const int window_height = min(last_y, ry + radius) - wy0 + 1;
  const float* reference_patch = region + (ry - y_lo) * region_width + (rx - x_lo);

  // the last run of a row may extend beyond the window, and its candidates there don't match
  const int runs_per_row = (window_width + kRun - 1) / kRun;
  const int num_runs = window_height * runs_per_row;
  const int reference_order = ((ry - wy0) * runs_per_row + (rx - wx0) / kRun) * kRun + (rx - wx0) % kRun;
  uint32_t bits[Rounds * kRun];
  int count = 0;
#pragma unroll
  for (int round = 0; round < Rounds; ++round) {
    // the runs of a round lie beyond the window for every lane, or not
    if (round * bm3d::kWarpSize >= num_runs) {
#pragma unroll
      for (int i = 0; i < kRun; ++i) {
        bits[round * kRun + i] = kNoMatch;
      }
      continue;
    }
    const int run = lane + round * bm3d::kWarpSize;
    const int wy = run / runs_per_row;
    const int wx = run % runs_per_row * kRun;
    // runs beyond the window read the reference patch, which stays within the padded region
    const float* candidates =
        run < num_runs ? region + (wy0 + wy - y_lo) * region_width + (wx0 + wx - x_lo) : reference_patch;
    float ssd[kRun];
    run_ssd<Exact>(ssd, candidates, reference_patch, region_width);
#pragma unroll
    for (int i = 0; i < kRun; ++i) {
      const bool match = run < num_runs && wx + i < window_width &&
                         (run * kRun + i == reference_order ||
                          (strict ? ssd[i] < threshold : ssd[i] <= threshold));
      bits[round * kRun + i] = match ? __float_as_uint(ssd[i]) : kNoMatch;
      count += match;
    }
  }
  const int lane_matches = count;
  count = bm3d::warp_sum(count);
  // at least 1: the reference block always matches
  const int group_size = bm3d::floor_power_of_two(min(count, MaxGroup));

  // Lane i keeps the i-th smallest key: each round takes the warp minimum of the lanes' sorted list heads,
  // and the winning lane pops it.
  uint64_t mine = kNoKey;

  // Bounded selection: each lane takes its kBoundList smallest SSD bits, and the bound is the group_size-th
  // smallest of all of them. At least group_size slots lie at or below it, so the group_size smallest keys all
  // do; it is their largest SSD bits unless a lane holds more than kBoundList of them. Each lane stages its
  // slots at or below the bound and sorts them; non-matches have bits kNoMatch and are staged only if the
  // bound is kNoMatch, which overflows. Without overflow, no list ever needs a refill.
  constexpr int kBoundList = MaxGroup / 8;
  uint32_t smallest[kBoundList];
#pragma unroll
  for (int i = 0; i < kBoundList; ++i) {
    smallest[i] = kNoMatch;
  }
#pragma unroll
  for (int j = 0; j < Rounds * kRun; ++j) {
    uint32_t value = bits[j];
#pragma unroll
    for (int i = 0; i < kBoundList; ++i) {
      const uint32_t smaller = min(value, smallest[i]);
      value = max(value, smallest[i]);
      smallest[i] = smaller;
    }
  }
  // the smallest value with at least group_size values at or below it, bit by bit from the top
  uint32_t bound = 0;
#pragma unroll 1
  for (int b = 31; b >= 0; --b) {
    const uint32_t trial = bound | ((1u << b) - 1);
    int below = 0;
#pragma unroll
    for (int i = 0; i < kBoundList; ++i) {
      below += smallest[i] <= trial;
    }
    if (bm3d::warp_sum(below) < group_size) {
      bound |= 1u << b;
    }
  }
  uint32_t* const kept_bits = selection + warp * kKeptWords;
  uint32_t* const kept_slots = kept_bits + kMaxKept * bm3d::kWarpSize;
  int kept = 0;
#pragma unroll
  for (int j = 0; j < Rounds * kRun; ++j) {
    if (bits[j] <= bound) {
      if (kept < kMaxKept) {
        kept_bits[kept * bm3d::kWarpSize + lane] = bits[j];
        kept_slots[kept * bm3d::kWarpSize + lane] = j;
      }
      ++kept;
    }
  }
  if (!__any_sync(bm3d::kFullMask, kept > kMaxKept)) {
    uint64_t list[kMaxKept];
#pragma unroll
    for (int i = 0; i < kMaxKept; ++i) {
      list[i] = i < kept ? selection_key(kept_bits[i * bm3d::kWarpSize + lane],
                                         slot_order(lane, kept_slots[i * bm3d::kWarpSize + lane]), reference_order)
                         : kNoKey;
    }
    sort16(list);
    // The sorted keys go back to the lane's staging slots, high and low words, so that a pop loads the next
    // head instead of shifting the whole list, which every lane would execute predicated.
#pragma unroll
    for (int i = 0; i < kMaxKept; ++i) {
      kept_bits[i * bm3d::kWarpSize + lane] = static_cast<uint32_t>(list[i] >> 32);
      kept_slots[i * bm3d::kWarpSize + lane] = static_cast<uint32_t>(list[i]);
    }
    uint64_t head = list[0];
    const uint32_t* next_bits = kept_bits + bm3d::kWarpSize + lane;
    const uint32_t* const end_bits = kept_bits + kMaxKept * bm3d::kWarpSize;
    for (int round = 0; round < group_size; ++round) {
      const uint64_t best = bm3d::warp_min(head);
      if (head == best) {
        head = next_bits < end_bits
                   ? (static_cast<uint64_t>(next_bits[0]) << 32) | next_bits[kMaxKept * bm3d::kWarpSize]
                   : kNoKey;
        next_bits += bm3d::kWarpSize;
      }
      mine = lane == round ? best : mine;
    }
  } else {
    // Each lane keeps its kListSize smallest remaining keys and refills the list from its slots once it
    // runs empty.
    constexpr int kListSize = list_size<MaxGroup>();
    uint64_t list[kListSize];
#pragma unroll
    for (int i = 0; i < kListSize; ++i) {
      list[i] = kNoKey;
    }
    int popped = 0;
    uint64_t last_popped = 0;
    for (int round = 0; round < group_size; ++round) {
      if (list[0] == kNoKey && popped < lane_matches) {
        fill_list<kListSize, Rounds>(list, bits, lane, reference_order, last_popped, popped > 0);
      }
      const uint64_t best = bm3d::warp_min(list[0]);
      if (list[0] == best) {
        pop(list);
        ++popped;
        last_popped = best;
      }
      mine = lane == round ? best : mine;
    }
  }
  int position = -1;
  if (lane < group_size) {
    const int order = static_cast<int>(mine & 0x7fffffffu);
    const int run = order / kRun;
    const int wy = run / runs_per_row;
    position = (wy0 + wy) * width + wx0 + (run - wy * runs_per_row) * kRun + order % kRun;
  }
  if (lane < MaxGroup) {
    const int64_t group = static_cast<int64_t>(blockIdx.z) * num_rows * num_cols + grid_row * num_cols + grid_col;
    out[group * MaxGroup + lane] = position;
  }
}

template <bool Exact, int MaxGroup, int Rounds>
cudaError_t launch(dim3 grid, int shared_bytes, cudaStream_t stream, const float* luma, int32_t* out, int height,
                   int width, int margin, int step, int radius, int num_rows, int num_cols, float threshold,
                   bool strict) {
  block_match_kernel<Exact, MaxGroup, Rounds><<<grid, kThreads, shared_bytes, stream>>>(
      luma, out, height, width, margin, step, radius, num_rows, num_cols, threshold, strict);
  return cudaGetLastError();
}

// Rounds for search windows up to 13, 25 and 39 pixels.
template <bool Exact, int MaxGroup>
cudaError_t launch_rounds(int rounds_needed, dim3 grid, int shared_bytes, cudaStream_t stream, const float* luma,
                          int32_t* out, int height, int width, int margin, int step, int radius, int num_rows,
                          int num_cols, float threshold, bool strict) {
  if (rounds_needed <= 1) {
    return launch<Exact, MaxGroup, 1>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
                                      num_rows, num_cols, threshold, strict);
  }
  if (rounds_needed <= 2) {
    return launch<Exact, MaxGroup, 2>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
                                      num_rows, num_cols, threshold, strict);
  }
  return launch<Exact, MaxGroup, 4>(grid, shared_bytes, stream, luma, out, height, width, margin, step, radius,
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
  const int64_t shared_bytes =
      (kSelectionWords + region_rows * region_cols + kRegionPadding) * static_cast<int64_t>(sizeof(float));
  if (shared_bytes > kMaxSharedBytes) {
    return "bm3d_block_match: step and search_size need more shared memory than supported";
  }
  const dim3 grid(static_cast<unsigned>((num_cols + kTileCols - 1) / kTileCols),
                  static_cast<unsigned>((num_rows + kTileRows - 1) / kTileRows), static_cast<unsigned>(batch));
  if (grid.y > 65535 || batch > 65535) {
    return "bm3d_block_match: image or batch too large";
  }
  const int64_t runs = search_size * ((search_size + kRun - 1) / kRun);
  const int rounds_needed = static_cast<int>((runs + bm3d::kWarpSize - 1) / bm3d::kWarpSize);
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
                ? launch_rounds<true, 16>(rounds_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                          threshold, strict)
                : launch_rounds<true, 32>(rounds_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                          threshold, strict);
  } else {
    error = max_group == 16
                ? launch_rounds<false, 16>(rounds_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                           threshold, strict)
                : launch_rounds<false, 32>(rounds_needed, grid, shared, s, luma, out, h, w, m, st, r, rows, cols,
                                           threshold, strict);
  }
  return error == cudaSuccess ? nullptr : cudaGetErrorString(error);
}
