"""CUDA kernels of the C-BM3D ops compared with their PyTorch references on the CPU."""

import functools
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters._bm3d_constants import (
    NORMAL_PROFILE,
    OPPONENT_MATRIX,
    channel_sigmas,
    kaiser_window,
    pad_symmetric,
    to_float32_tensor,
    transform_matrices,
)
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match, bm3d_hard_threshold, bm3d_wiener
from dltoolbox.images.filters.bm3d import _mix_channels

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


@dataclass(frozen=True)
class FilterCase:
    height: int
    width: int
    margin: int
    sigma: float
    batch: int = 1
    # None: the profile's group size of each step, 16 for hard thresholding and 32 for Wiener filtering
    max_group: int | None = None


FILTER_CASES = [
    FilterCase(37, 53, margin=0, sigma=5.0),
    FilterCase(64, 64, margin=19, sigma=25.0),
    FilterCase(96, 128, margin=0, sigma=40.0),
    FilterCase(96, 128, margin=19, sigma=25.0),
    FilterCase(37, 53, margin=19, sigma=25.0, batch=3),
    FilterCase(64, 64, margin=0, sigma=40.0, batch=3),
    FilterCase(64, 64, margin=19, sigma=25.0, max_group=32),
    FilterCase(64, 64, margin=0, sigma=25.0, max_group=16),
]


@dataclass(frozen=True)
class FilterInputs:
    """CPU tensors of one filter case: noisy YUV canvas, groups, matrices and per-channel thresholds."""

    noisy: torch.Tensor
    indices: torch.Tensor
    transform: torch.Tensor
    inverse: torch.Tensor
    kaiser: torch.Tensor
    thresholds: tuple[float, float, float]

    def args(self, device: str) -> tuple:
        """Op arguments with the canvas and groups on ``device``; the 8x8 constants stay on the CPU."""
        return (
            self.noisy.to(device),
            self.indices.to(device),
            self.transform,
            self.inverse,
            self.kaiser,
            *self.thresholds,
        )


@functools.cache
def hard_inputs(case: FilterCase) -> FilterInputs:
    """Noisy synthetic RGB in YUV, padded by the margin, grouped by the reference block matching of step 1."""
    yy, xx = np.mgrid[0 : case.height, 0 : case.width]
    clean = np.stack(
        [
            128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0),
            xx * 255 / case.width,
            np.where((xx // 16 + yy // 16) % 2 == 0, 200, 50),
        ]
    )
    noise = np.random.default_rng(1).normal(0, case.sigma, (case.batch, 3, case.height, case.width))
    rgb = torch.from_numpy(np.clip(clean + noise, 0, 255).astype(np.float32))
    yuv = _mix_channels(rgb, to_float32_tensor(OPPONENT_MATRIX, "cpu"))
    noisy = pad_symmetric(yuv, case.margin) if case.margin else yuv
    hard = NORMAL_PROFILE.hard
    max_group = case.max_group or hard.max_group
    indices = bm3d_block_match(
        noisy[:, 0].contiguous(), case.margin, PATCH, STEP, SEARCH, max_group, hard.threshold * 64, False, True
    )
    forward, inverse = transform_matrices(hard.transform, PATCH)
    matrices = [to_float32_tensor(m, "cpu") for m in (forward, inverse, kaiser_window(PATCH, hard.kaiser_beta))]
    thresholds = tuple(NORMAL_PROFILE.lambda_3d * s for s in channel_sigmas((case.sigma,) * 3))
    return FilterInputs(noisy.contiguous(), indices, *matrices, thresholds)


@functools.cache
def hard_reference(case: FilterCase) -> torch.Tensor:
    return bm3d_hard_threshold(*hard_inputs(case).args("cpu"), True)


def inner(x: torch.Tensor, margin: int) -> torch.Tensor:
    return x[..., margin : x.shape[-2] - margin, margin : x.shape[-1] - margin]


@pytest.mark.parametrize("case", FILTER_CASES, ids=str)
def test_exact_hard_threshold_equals_reference(case: FilterCase) -> None:
    out = bm3d_hard_threshold(*hard_inputs(case).args("cuda"), True).cpu()

    torch.testing.assert_close(out, hard_reference(case), atol=0, rtol=0)


@pytest.mark.parametrize("case", FILTER_CASES, ids=str)
def test_fast_hard_threshold_is_close_to_reference(case: FilterCase) -> None:
    out = bm3d_hard_threshold(*hard_inputs(case).args("cuda"), False).cpu()

    difference = (out - hard_reference(case)).abs()
    assert difference.max() <= 0.01
    assert difference.mean() <= 1e-4


@pytest.mark.parametrize("case", FILTER_CASES[:2], ids=str)
def test_exact_hard_threshold_without_thresholds_is_identity(case: FilterCase) -> None:
    inputs = hard_inputs(case)

    out = bm3d_hard_threshold(*inputs.args("cuda")[:5], 0.0, 0.0, 0.0, True).cpu()

    torch.testing.assert_close(inner(out, case.margin), inner(inputs.noisy, case.margin), atol=1e-3, rtol=0)


@pytest.mark.parametrize("exact", [True, False])
def test_hard_threshold_is_deterministic(exact: bool) -> None:
    args = hard_inputs(FILTER_CASES[3]).args("cuda")

    first = bm3d_hard_threshold(*args, exact)
    second = bm3d_hard_threshold(*args, exact)

    torch.testing.assert_close(first, second, atol=0, rtol=0)


@requires_opcheck
def test_hard_threshold_passes_opcheck() -> None:
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_hard_threshold.default, (*hard_inputs(FILTER_CASES[0]).args("cuda"), False)
    )


# Tests: the kernel rejects inputs that the reference would accept or fail on differently.
@pytest.mark.parametrize(
    ("change", "match_error"),
    [
        (lambda a: (a[0].double(), *a[1:]), "noisy must be float32"),
        (lambda a: (a[0][:, :2], *a[1:]), r"noisy must have shape \(B, 3, H, W\)"),
        (lambda a: (a[0], a[1].cpu(), *a[2:]), "indices must be on the same CUDA device"),
        (lambda a: (a[0], a[1].long(), *a[2:]), "indices must be int32"),
        (lambda a: (*a[:2], a[2][:4, :4], *a[3:]), r"transform must have shape \(8, 8\)"),
        (lambda a: (*a[:4], a[4].cuda(), *a[5:]), "kaiser must be a CPU tensor"),
        (lambda a: (*a[:3], a[3].double(), *a[4:]), "inverse must be float32"),
    ],
    ids=["float64", "channels", "indices-device", "indices-dtype", "matrix-shape", "matrix-device", "matrix-dtype"],
)
def test_hard_threshold_rejects_unsupported_input(change, match_error: str) -> None:
    args = change(hard_inputs(FILTER_CASES[0]).args("cuda"))

    with pytest.raises(RuntimeError, match=match_error):
        torch.ops.dltoolbox.bm3d_hard_threshold.default(*args, True)


@dataclass(frozen=True)
class WienerInputs:
    """CPU tensors of one Wiener case: noisy and basic YUV canvases, groups, matrices and per-channel variances."""

    noisy: torch.Tensor
    basic: torch.Tensor
    indices: torch.Tensor
    transform: torch.Tensor
    inverse: torch.Tensor
    kaiser: torch.Tensor
    variances: tuple[float, float, float]

    def args(self, device: str) -> tuple:
        """Op arguments with the canvases and groups on ``device``; the 8x8 constants stay on the CPU."""
        return (
            self.noisy.to(device),
            self.basic.to(device),
            self.indices.to(device),
            self.transform,
            self.inverse,
            self.kaiser,
            *self.variances,
        )


@functools.cache
def wiener_inputs(case: FilterCase) -> WienerInputs:
    """The reference basic estimate of the case, cropped and re-padded like bm3d() does, grouped by step 2 matching."""
    basic = hard_reference(case)
    if case.margin:
        basic = pad_symmetric(inner(basic, case.margin), case.margin).contiguous()
    wiener = NORMAL_PROFILE.wiener
    max_group = case.max_group or wiener.max_group
    indices = bm3d_block_match(
        basic[:, 0].contiguous(), case.margin, PATCH, STEP, SEARCH, max_group, wiener.threshold * 64, True, True
    )
    forward, inverse = transform_matrices(wiener.transform, PATCH)
    matrices = [to_float32_tensor(m, "cpu") for m in (forward, inverse, kaiser_window(PATCH, wiener.kaiser_beta))]
    variances = tuple(s * s for s in channel_sigmas((case.sigma,) * 3))
    return WienerInputs(hard_inputs(case).noisy, basic, indices, *matrices, variances)


@functools.cache
def wiener_reference(case: FilterCase) -> torch.Tensor:
    return bm3d_wiener(*wiener_inputs(case).args("cpu"), True)


@pytest.mark.parametrize("case", FILTER_CASES, ids=str)
def test_exact_wiener_equals_reference(case: FilterCase) -> None:
    out = bm3d_wiener(*wiener_inputs(case).args("cuda"), True).cpu()

    torch.testing.assert_close(out, wiener_reference(case), atol=0, rtol=0)


@pytest.mark.parametrize("case", FILTER_CASES, ids=str)
def test_fast_wiener_is_close_to_reference(case: FilterCase) -> None:
    out = bm3d_wiener(*wiener_inputs(case).args("cuda"), False).cpu()

    difference = (out - wiener_reference(case)).abs()
    assert difference.max() <= 0.01
    assert difference.mean() <= 1e-4


@pytest.mark.parametrize("case", FILTER_CASES[:2], ids=str)
def test_exact_wiener_without_noise_is_identity(case: FilterCase) -> None:
    inputs = wiener_inputs(case)
    noisy = inputs.noisy.cuda()

    # basic = noisy and a negligible variance give W = 1 without dividing 0 by 0 where a coefficient vanishes
    out = bm3d_wiener(noisy, noisy, *inputs.args("cuda")[2:6], 1e-20, 1e-20, 1e-20, True).cpu()

    torch.testing.assert_close(inner(out, case.margin), inner(inputs.noisy, case.margin), atol=1e-3, rtol=0)


@requires_opcheck
def test_wiener_passes_opcheck() -> None:
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_wiener.default, (*wiener_inputs(FILTER_CASES[0]).args("cuda"), False)
    )


def test_wiener_rejects_basic_of_another_shape() -> None:
    args = wiener_inputs(FILTER_CASES[0]).args("cuda")

    with pytest.raises(RuntimeError, match="basic must have the shape of noisy"):
        torch.ops.dltoolbox.bm3d_wiener.default(args[0], args[1][..., :-1], *args[2:], True)
