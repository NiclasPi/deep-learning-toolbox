import sys
import types
from typing import Iterator

import pytest
import torch

from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters._ops import placeholder_scale

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or not load_kernels(), reason="CUDA with dltoolbox-kernels not available"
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


# Tests: whether load_kernels() imports the kernels.
# Can't test: CUDA falling back to the reference, since loaded kernels stay registered for the process.
# Covered by: running this file with DLTOOLBOX_DISABLE_KERNELS=1.


@pytest.fixture
def uncached_load_kernels() -> Iterator[None]:
    """Clear the cached result of load_kernels() before and after the test."""
    load_kernels.cache_clear()
    yield
    load_kernels.cache_clear()


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_honors_disable_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLTOOLBOX_DISABLE_KERNELS", "1")

    assert load_kernels() is False


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_tolerates_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DLTOOLBOX_DISABLE_KERNELS", raising=False)
    monkeypatch.setitem(sys.modules, "dltoolbox_kernels", None)  # makes `import dltoolbox_kernels` raise ImportError

    assert load_kernels() is False


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_keeps_first_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLTOOLBOX_DISABLE_KERNELS", "1")
    load_kernels()
    monkeypatch.delenv("DLTOOLBOX_DISABLE_KERNELS")
    # stand-in package, so that an uncached call would succeed whether or not the kernels are installed
    monkeypatch.setitem(sys.modules, "dltoolbox_kernels", types.ModuleType("dltoolbox_kernels"))

    assert load_kernels() is False
