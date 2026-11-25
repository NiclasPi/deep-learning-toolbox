#pragma once

#include <cstdint>

// Writes `out[i] = x[i] * factor` for `n` contiguous float32 values on `stream` (a cudaStream_t).
// Returns nullptr on success, or the CUDA error message if the launch failed.
const char* launch_placeholder_scale(const float* x, float* out, int64_t n, float factor, void* stream);
