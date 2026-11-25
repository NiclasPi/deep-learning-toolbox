import sys

import pytest
import torch

import dltoolbox._custom_ops as custom_ops_module
from dltoolbox.images.filters._ops import placeholder_scale

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or not custom_ops_module.HAS_KERNELS,
    reason="CUDA with dltoolbox-kernels not available",
)
requires_opcheck = pytest.mark.skipif(
    not hasattr(torch.library, "opcheck"), reason="torch.library.opcheck needs torch >= 2.4"
)

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
FACTOR = 1.7


def random_input(device: str, *, contiguous: bool = True, seed: int = 0) -> torch.Tensor:
    """Float32 tensor of shape (3, 40, 50) on ``device``; transposed to (3, 50, 40) if not ``contiguous``."""
    x = torch.randn((3, 40, 50), generator=torch.Generator().manual_seed(seed)).to(device)
    return x if contiguous else x.transpose(-1, -2)


@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_placeholder_scale_multiplies(device: str, contiguous: bool) -> None:
    x = random_input(device, contiguous=contiguous)

    out = placeholder_scale(x, FACTOR)

    torch.testing.assert_close(out, x * FACTOR, rtol=0, atol=0)
    assert out.is_contiguous()


@requires_opcheck
@pytest.mark.parametrize("contiguous", [True, False])
@pytest.mark.parametrize("device", DEVICES)
def test_placeholder_scale_passes_opcheck(device: str, contiguous: bool) -> None:
    torch.library.opcheck(
        torch.ops.dltoolbox.placeholder_scale.default, (random_input(device, contiguous=contiguous), FACTOR)
    )


@requires_kernels
def test_kernels_register_cuda_implementation() -> None:
    assert torch._C._dispatch_has_kernel_for_dispatch_key("dltoolbox::placeholder_scale", "CUDA")


@requires_kernels
@pytest.mark.parametrize("contiguous", [True, False])
def test_cuda_kernel_matches_cpu_reference(contiguous: bool) -> None:
    x = random_input("cpu", contiguous=contiguous)

    out = placeholder_scale(x.cuda(), FACTOR)

    torch.testing.assert_close(out.cpu(), placeholder_scale(x, FACTOR), rtol=0, atol=0)


@requires_kernels
def test_cuda_kernel_rejects_float64() -> None:
    # the reference accepts float64, so this raising also shows that CUDA tensors reach the kernel
    with pytest.raises(RuntimeError, match="x must be float32"):
        placeholder_scale(random_input("cuda").double(), FACTOR)


# Tests: whether _load_kernels() imports the kernels.
# Can't test: CUDA falling back to the reference, since loaded kernels stay registered for the process.
# Covered by: running this file with DLTOOLBOX_DISABLE_KERNELS=1.


def test_load_kernels_honors_disable_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLTOOLBOX_DISABLE_KERNELS", "1")

    assert custom_ops_module._load_kernels() is False


def test_load_kernels_tolerates_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DLTOOLBOX_DISABLE_KERNELS", raising=False)
    monkeypatch.setitem(sys.modules, "dltoolbox_kernels", None)  # makes `import dltoolbox_kernels` raise ImportError

    assert custom_ops_module._load_kernels() is False
