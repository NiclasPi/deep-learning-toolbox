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

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(dltoolbox, CUDA, m) {
  m.impl("bm3d_block_match", TORCH_BOX(&bm3d_block_match_cuda));
}
