#pragma once
#include <cstdint>

// Collaborative hard thresholding and aggregation of BM3D step 1 on `stream` (a cudaStream_t), with the
// semantics of dltoolbox.images.filters._bm3d_ops.bm3d_hard_threshold.
//   noisy: float32 YUV canvas (batch, 3, height, width), contiguous
//   indices: int32 groups (batch, num_refs, max_group) from block matching, max_group 16 or 32
//   numerator, denominator: int64 buffers of the canvas' size, zeroed
//   out: float32 result of the canvas' size
//   transform, inverse, kaiser: float32 row-major 8x8 matrices
// Returns nullptr on success, or an error message.
const char* launch_bm3d_hard_threshold(const float* noisy, const int32_t* indices, int64_t* numerator,
                                       int64_t* denominator, float* out, int64_t batch, int64_t height,
                                       int64_t width, int64_t num_refs, int64_t max_group, const float* transform,
                                       const float* inverse, const float* kaiser, float threshold_y,
                                       float threshold_u, float threshold_v, bool exact, void* stream);

// Collaborative Wiener filtering and aggregation of BM3D step 2, with the semantics of
// dltoolbox.images.filters._bm3d_ops.bm3d_wiener. Arguments as for launch_bm3d_hard_threshold, plus the
// float32 basic-estimate canvas `basic` of the shape of `noisy` and the per-channel noise variances.
const char* launch_bm3d_wiener(const float* noisy, const float* basic, const int32_t* indices, int64_t* numerator,
                               int64_t* denominator, float* out, int64_t batch, int64_t height, int64_t width,
                               int64_t num_refs, int64_t max_group, const float* transform, const float* inverse,
                               const float* kaiser, float sigma2_y, float sigma2_u, float sigma2_v, bool exact,
                               void* stream);
