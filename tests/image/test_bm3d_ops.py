"""CUDA kernels of the C-BM3D ops compared with their PyTorch references on the CPU."""

import functools
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters._bm3d_constants import pad_symmetric
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match

requires_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or not load_kernels(), reason="CUDA with dltoolbox-kernels not available"
)
requires_opcheck = pytest.mark.skipif(
    not hasattr(torch.library, "opcheck"), reason="torch.library.opcheck needs torch >= 2.4"
)
pytestmark = requires_kernels

PATCH = 8
STEP = 3
SEARCH = 39


@dataclass(frozen=True)
class MatchCase:
    height: int
    width: int
    margin: int
    max_group: int
    strict: bool
    batch: int = 1
    constant: bool = False

    @property
    def threshold(self) -> float:
        """Step 2 threshold for strict matching on a mildly noisy image, step 1 threshold otherwise."""
        return 400.0 * 64 if self.strict else 2500.0 * 64

    @property
    def sigma(self) -> float:
        return 5.0 if self.strict else 20.0


MATCH_CASES = [
    MatchCase(height, width, margin, max_group, strict)
    for height, width in [(37, 53), (64, 64), (96, 128)]
    for margin in [0, 19]
    for max_group, strict in [(16, False), (32, True)]
] + [
    MatchCase(37, 53, margin=0, max_group=16, strict=False, batch=3),
    MatchCase(64, 64, margin=19, max_group=32, strict=True, batch=3),
    MatchCase(37, 53, margin=0, max_group=16, strict=False, constant=True),
    MatchCase(64, 64, margin=19, max_group=32, strict=True, constant=True),
]


@functools.cache
def luma_canvas(case: MatchCase) -> torch.Tensor:
    """Float32 luminance canvas (B, H', W') on the CPU: a noisy synthetic image, or a constant one."""
    if case.constant:
        image = torch.full((case.batch, case.height, case.width), 93.25)
    else:
        yy, xx = np.mgrid[0 : case.height, 0 : case.width]
        clean = 128 + 60 * np.sin(xx / 7.0) * np.cos(yy / 11.0) + np.where((xx // 16 + yy // 16) % 2 == 0, 40, -40)
        noise = np.random.default_rng(0).normal(0, case.sigma, (case.batch, case.height, case.width))
        image = torch.from_numpy((clean + noise).astype(np.float32))
    return pad_symmetric(image, case.margin) if case.margin else image


def match(luma: torch.Tensor, case: MatchCase, *, exact: bool) -> torch.Tensor:
    return bm3d_block_match(luma, case.margin, PATCH, STEP, SEARCH, case.max_group, case.threshold, case.strict, exact)


@functools.cache
def reference_groups(case: MatchCase) -> torch.Tensor:
    return match(luma_canvas(case), case, exact=True)


def test_kernels_register_cuda_implementation() -> None:
    assert torch._C._dispatch_has_kernel_for_dispatch_key("dltoolbox::bm3d_block_match", "CUDA")


@pytest.mark.parametrize("case", MATCH_CASES, ids=str)
def test_exact_block_match_equals_reference(case: MatchCase) -> None:
    groups = match(luma_canvas(case).cuda(), case, exact=True).cpu()

    torch.testing.assert_close(groups, reference_groups(case), atol=0, rtol=0)


@pytest.mark.parametrize("case", MATCH_CASES, ids=str)
def test_fast_block_match_is_close_to_reference(case: MatchCase) -> None:
    expected = reference_groups(case)

    groups = match(luma_canvas(case).cuda(), case, exact=False).cpu()

    assert groups.shape == expected.shape
    sizes = (groups >= 0).sum(-1)
    assert ((sizes & (sizes - 1)) == 0).all()
    torch.testing.assert_close(groups[..., 0], expected[..., 0], atol=0, rtol=0)  # reference block first
    same_set = (groups.sort(-1).values == expected.sort(-1).values).all(-1)
    if case.constant:
        assert same_set.all()
    else:
        assert same_set.double().mean() >= 0.99


@requires_opcheck
def test_block_match_passes_opcheck() -> None:
    case = MATCH_CASES[2]
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_block_match.default,
        (
            luma_canvas(case).cuda(),
            case.margin,
            PATCH,
            STEP,
            SEARCH,
            case.max_group,
            case.threshold,
            case.strict,
            False,
        ),
    )


# Tests: the kernel rejects inputs that the reference would accept, so raising also shows that CUDA tensors
# reach the kernel.
# Can't test: rejecting CPU tensors, which the dispatcher sends to the reference.
@pytest.mark.parametrize(
    ("luma", "patch_size", "max_group", "match_error"),
    [
        (torch.zeros((1, 20, 20), dtype=torch.float64), PATCH, 16, "must be float32"),
        (torch.zeros((1, 20, 20)), 4, 16, "patch_size must be 8"),
        (torch.zeros((1, 20, 20)), PATCH, 8, "max_group must be 16 or 32"),
    ],
    ids=["float64", "patch_size", "max_group"],
)
def test_block_match_rejects_unsupported_input(
    luma: torch.Tensor, patch_size: int, max_group: int, match_error: str
) -> None:
    with pytest.raises(RuntimeError, match=match_error):
        bm3d_block_match(luma.cuda(), 0, patch_size, STEP, SEARCH, max_group, 1e5, False, True)


def test_block_match_rejects_wrong_dimensions() -> None:
    with pytest.raises(RuntimeError, match=r"shape \(B, H, W\)"):
        torch.ops.dltoolbox.bm3d_block_match.default(
            torch.zeros((1, 1, 20, 20), device="cuda"), 0, PATCH, STEP, SEARCH, 16, 1e5, False, True
        )
