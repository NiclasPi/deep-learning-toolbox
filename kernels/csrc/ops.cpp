// CUDA implementations of the ops that dltoolbox defines in Python (schemas and reference
// implementations live in dltoolbox.images.filters._bm3d_ops). Only the LibTorch stable ABI is used.

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/shim_utils.h>

#include <cstdint>
#include <vector>

#include "bm3d_filter.h"
#include "bm3d_match.h"

namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

void* current_stream(const Tensor& x) {
  void* stream = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(x.get_device_index(), &stream));
  return stream;
}

Tensor bm3d_block_match_cuda(const Tensor& luma, int64_t margin, int64_t patch_size, int64_t step, int64_t search_size,
                             int64_t max_group, double threshold, bool strict, bool exact) {
  STD_TORCH_CHECK(luma.is_cuda(), "bm3d_block_match: luma must be a CUDA tensor");
  STD_TORCH_CHECK(luma.scalar_type() == ScalarType::Float, "bm3d_block_match: luma must be float32");
  STD_TORCH_CHECK(luma.dim() == 3, "bm3d_block_match: luma must have shape (B, H, W)");
  const int64_t batch = luma.size(0);
  const int64_t height = luma.size(1);
  const int64_t width = luma.size(2);
  STD_TORCH_CHECK(margin >= 0 && height - 2 * margin >= patch_size && width - 2 * margin >= patch_size,
                  "bm3d_block_match: the image within the margin must be at least patch_size in each dimension");
  STD_TORCH_CHECK(height * width < (int64_t{1} << 31), "bm3d_block_match: H * W must be below 2^31");

  const torch::stable::accelerator::DeviceGuard guard(luma.get_device_index());
  const Tensor src = torch::stable::contiguous(luma);
  const int64_t num_refs = bm3d_num_reference_positions(height, margin, patch_size, step) *
                           bm3d_num_reference_positions(width, margin, patch_size, step);
  Tensor out = torch::stable::new_empty(src, std::vector<int64_t>{batch, num_refs, max_group}, ScalarType::Int);

  const char* error = launch_bm3d_block_match(src.const_data_ptr<float>(), out.mutable_data_ptr<int32_t>(), batch,
                                              height, width, margin, patch_size, step, search_size, max_group,
                                              static_cast<float>(threshold), strict, exact, current_stream(src));
  STD_TORCH_CHECK(error == nullptr, error);
  return out;
}

void check_canvas(const Tensor& canvas, const Tensor& like, const char* message) {
  STD_TORCH_CHECK(canvas.is_cuda() && canvas.get_device_index() == like.get_device_index(), message,
                  " must be on the same CUDA device as noisy");
  STD_TORCH_CHECK(canvas.scalar_type() == ScalarType::Float, message, " must be float32");
}

// The 8x8 constants are read on the host and passed to the kernels as parameters, so they must be CPU
// tensors; that needs no synchronization with the device.
void check_matrix(const Tensor& matrix, const char* name) {
  STD_TORCH_CHECK(matrix.is_cpu(), name, " must be a CPU tensor");
  STD_TORCH_CHECK(matrix.scalar_type() == ScalarType::Float, name, " must be float32");
  STD_TORCH_CHECK(matrix.dim() == 2 && matrix.size(0) == 8 && matrix.size(1) == 8, name, " must have shape (8, 8)");
}

// Checks shared by the filter ops; returns max_group.
int64_t check_filter_inputs(const char* op, const Tensor& noisy, const Tensor& indices, const Tensor& transform,
                            const Tensor& inverse, const Tensor& kaiser) {
  STD_TORCH_CHECK(noisy.is_cuda(), op, ": noisy must be a CUDA tensor");
  STD_TORCH_CHECK(noisy.scalar_type() == ScalarType::Float, op, ": noisy must be float32");
  STD_TORCH_CHECK(noisy.dim() == 4 && noisy.size(1) == 3, op, ": noisy must have shape (B, 3, H, W)");
  STD_TORCH_CHECK(indices.is_cuda() && indices.get_device_index() == noisy.get_device_index(), op,
                  ": indices must be on the same CUDA device as noisy");
  STD_TORCH_CHECK(indices.scalar_type() == ScalarType::Int, op, ": indices must be int32");
  STD_TORCH_CHECK(indices.dim() == 3 && indices.size(0) == noisy.size(0), op,
                  ": indices must have shape (B, R, N) with the batch size of noisy");
  const int64_t max_group = indices.size(2);
  STD_TORCH_CHECK(max_group == 16 || max_group == 32, op, ": the group size N of indices must be 16 or 32");
  check_matrix(transform, "transform");
  check_matrix(inverse, "inverse");
  check_matrix(kaiser, "kaiser");
  return max_group;
}

Tensor bm3d_hard_threshold_cuda(const Tensor& noisy, const Tensor& indices, const Tensor& transform,
                                const Tensor& inverse, const Tensor& kaiser, double threshold_y, double threshold_u,
                                double threshold_v, bool exact) {
  const int64_t max_group = check_filter_inputs("bm3d_hard_threshold", noisy, indices, transform, inverse, kaiser);

  const torch::stable::accelerator::DeviceGuard guard(noisy.get_device_index());
  const Tensor src = torch::stable::contiguous(noisy);
  const Tensor groups = torch::stable::contiguous(indices);
  const Tensor forward_m = torch::stable::contiguous(transform);
  const Tensor inverse_m = torch::stable::contiguous(inverse);
  const Tensor window = torch::stable::contiguous(kaiser);
  const std::vector<int64_t> shape{src.size(0), src.size(1), src.size(2), src.size(3)};
  Tensor numerator = torch::stable::new_zeros(src, shape, ScalarType::Long);
  Tensor denominator = torch::stable::new_zeros(src, shape, ScalarType::Long);
  Tensor out = torch::stable::new_empty(src, shape);

  const char* error = launch_bm3d_hard_threshold(
      src.const_data_ptr<float>(), groups.const_data_ptr<int32_t>(), numerator.mutable_data_ptr<int64_t>(),
      denominator.mutable_data_ptr<int64_t>(), out.mutable_data_ptr<float>(), src.size(0), src.size(2), src.size(3),
      groups.size(1), max_group, forward_m.const_data_ptr<float>(), inverse_m.const_data_ptr<float>(),
      window.const_data_ptr<float>(), static_cast<float>(threshold_y), static_cast<float>(threshold_u),
      static_cast<float>(threshold_v), exact, current_stream(src));
  STD_TORCH_CHECK(error == nullptr, error);
  return out;
}

Tensor bm3d_wiener_cuda(const Tensor& noisy, const Tensor& basic, const Tensor& indices, const Tensor& transform,
                        const Tensor& inverse, const Tensor& kaiser, double sigma2_y, double sigma2_u, double sigma2_v,
                        bool exact) {
  const int64_t max_group = check_filter_inputs("bm3d_wiener", noisy, indices, transform, inverse, kaiser);
  check_canvas(basic, noisy, "basic");
  STD_TORCH_CHECK(basic.dim() == 4 && basic.size(0) == noisy.size(0) && basic.size(1) == noisy.size(1) &&
                      basic.size(2) == noisy.size(2) && basic.size(3) == noisy.size(3),
                  "bm3d_wiener: basic must have the shape of noisy");

  const torch::stable::accelerator::DeviceGuard guard(noisy.get_device_index());
  const Tensor src = torch::stable::contiguous(noisy);
  const Tensor pilot = torch::stable::contiguous(basic);
  const Tensor groups = torch::stable::contiguous(indices);
  const Tensor forward_m = torch::stable::contiguous(transform);
  const Tensor inverse_m = torch::stable::contiguous(inverse);
  const Tensor window = torch::stable::contiguous(kaiser);
  const std::vector<int64_t> shape{src.size(0), src.size(1), src.size(2), src.size(3)};
  Tensor numerator = torch::stable::new_zeros(src, shape, ScalarType::Long);
  Tensor denominator = torch::stable::new_zeros(src, shape, ScalarType::Long);
  Tensor out = torch::stable::new_empty(src, shape);

  const char* error = launch_bm3d_wiener(
      src.const_data_ptr<float>(), pilot.const_data_ptr<float>(), groups.const_data_ptr<int32_t>(),
      numerator.mutable_data_ptr<int64_t>(), denominator.mutable_data_ptr<int64_t>(), out.mutable_data_ptr<float>(),
      src.size(0), src.size(2), src.size(3), groups.size(1), max_group, forward_m.const_data_ptr<float>(),
      inverse_m.const_data_ptr<float>(), window.const_data_ptr<float>(), static_cast<float>(sigma2_y),
      static_cast<float>(sigma2_u), static_cast<float>(sigma2_v), exact, current_stream(src));
  STD_TORCH_CHECK(error == nullptr, error);
  return out;
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(dltoolbox, CUDA, m) {
  m.impl("bm3d_block_match", TORCH_BOX(&bm3d_block_match_cuda));
  m.impl("bm3d_hard_threshold", TORCH_BOX(&bm3d_hard_threshold_cuda));
  m.impl("bm3d_wiener", TORCH_BOX(&bm3d_wiener_cuda));
}
