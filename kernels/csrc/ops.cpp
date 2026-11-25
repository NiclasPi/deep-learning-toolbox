// CUDA implementations of the ops that dltoolbox defines in Python (schema and reference
// implementation live in dltoolbox.images.filters._ops). Only the LibTorch stable ABI is used.

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/shim_utils.h>

#include "placeholder_scale.h"

namespace {

using torch::stable::Tensor;

Tensor placeholder_scale_cuda(const Tensor& x, double factor) {
  STD_TORCH_CHECK(x.is_cuda(), "placeholder_scale: x must be a CUDA tensor");
  STD_TORCH_CHECK(x.scalar_type() == torch::headeronly::ScalarType::Float, "placeholder_scale: x must be float32");

  const torch::stable::accelerator::DeviceGuard guard(x.get_device_index());
  const Tensor src = torch::stable::contiguous(x);
  Tensor out = torch::stable::empty_like(src);

  void* stream = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(src.get_device_index(), &stream));
  const char* error = launch_placeholder_scale(
      src.const_data_ptr<float>(), out.mutable_data_ptr<float>(), src.numel(), static_cast<float>(factor), stream);
  STD_TORCH_CHECK(error == nullptr, "placeholder_scale: CUDA kernel launch failed: ", error);
  return out;
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(dltoolbox, CUDA, m) {
  m.impl("placeholder_scale", TORCH_BOX(&placeholder_scale_cuda));
}
