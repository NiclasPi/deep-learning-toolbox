#pragma once
#include <cstdint>

// Block matching of BM3D on a float32 luminance canvas of shape (batch, height, width), contiguous, on
// `stream` (a cudaStream_t). Writes the int32 groups of shape (batch, R, max_group) to `out`, with R the
// number of reference blocks; semantics as dltoolbox.images.filters._bm3d_ops.bm3d_block_match.
// Supports patch_size 8, max_group 16 or 32 and odd search_size up to 39.
// Returns nullptr on success, or an error message.
const char* launch_bm3d_block_match(const float* luma, int32_t* out, int64_t batch, int64_t height, int64_t width,
                                    int64_t margin, int64_t patch_size, int64_t step, int64_t search_size,
                                    int64_t max_group, float threshold, bool strict, bool exact, void* stream);

// Number of reference positions along a canvas axis of `size` with `margin` on both sides.
inline int64_t bm3d_num_reference_positions(int64_t size, int64_t margin, int64_t patch_size, int64_t step) {
  return (size - 2 * margin - patch_size + step - 1) / step + 1;
}
