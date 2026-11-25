from dataclasses import dataclass

import numpy as np
import pytest
import torch

from dltoolbox.images.filters import _bm3d_ops
from dltoolbox.images.filters._bm3d_constants import (
    kaiser_window,
    pad_symmetric,
    reference_positions,
    to_float32_tensor,
    transform_matrices,
)
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match, bm3d_hard_threshold, bm3d_wiener

requires_opcheck = pytest.mark.skipif(
    not hasattr(torch.library, "opcheck"), reason="torch.library.opcheck needs torch >= 2.4"
)

PATCH = 8
STEP = 3


@dataclass(frozen=True)
class MatchCase:
    height: int
    width: int
    margin: int
    search_size: int
    max_group: int
    strict: bool
    batch: int = 1


MATCH_CASES = [
    MatchCase(16, 16, margin=0, search_size=7, max_group=16, strict=False),
    MatchCase(37, 53, margin=0, search_size=39, max_group=16, strict=False, batch=2),
    MatchCase(37, 53, margin=19, search_size=39, max_group=32, strict=True),
    MatchCase(20, 24, margin=3, search_size=7, max_group=32, strict=True, batch=2),
]


def integer_image(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    """Integer-valued float32 in [0, 255], so that SSDs are exact integers in float32 and float64."""
    return torch.randint(0, 256, shape, generator=torch.Generator().manual_seed(seed)).to(torch.float32)


def canvas_for(case: MatchCase, channels: int | None = None, *, seed: int = 0) -> torch.Tensor:
    """Integer-valued image of shape (B, H, W), or (B, C, H, W), padded symmetrically by the case's margin."""
    shape = (
        (case.batch, case.height, case.width) if channels is None else (case.batch, channels, case.height, case.width)
    )
    image = integer_image(shape, seed=seed)
    return pad_symmetric(image, case.margin) if case.margin else image


def match(canvas: torch.Tensor, case: MatchCase, threshold: float = 2500.0 * 64) -> torch.Tensor:
    return bm3d_block_match(
        canvas, case.margin, PATCH, STEP, case.search_size, case.max_group, threshold, case.strict, True
    )


def reference_blocks(case: MatchCase) -> list[tuple[int, int]]:
    rows = reference_positions(case.height, case.margin, PATCH, STEP)
    cols = reference_positions(case.width, case.margin, PATCH, STEP)
    return [(y, x) for y in rows for x in cols]


def brute_force_groups(luma: np.ndarray, case: MatchCase, threshold: float) -> list[list[int]]:
    """Groups of one float64 canvas (H', W'), with loops: an independent implementation of block matching."""
    height, width = luma.shape
    radius = case.search_size // 2
    groups = []
    for ry, rx in reference_blocks(case):
        reference = luma[ry : ry + PATCH, rx : rx + PATCH]
        keyed = []
        for y in range(max(0, ry - radius), min(height - PATCH, ry + radius) + 1):
            for x in range(max(0, rx - radius), min(width - PATCH, rx + radius) + 1):
                ssd = float(((luma[y : y + PATCH, x : x + PATCH] - reference) ** 2).sum())
                is_reference = (y, x) == (ry, rx)
                if is_reference or (ssd < threshold if case.strict else ssd <= threshold):
                    keyed.append((ssd, not is_reference, y * width + x))
        keyed.sort()
        size = 1 << (min(len(keyed), case.max_group).bit_length() - 1)
        groups.append([position for _, _, position in keyed[:size]])
    return groups


def group_lists(indices: torch.Tensor) -> list[list[int]]:
    """Int32 groups of shape (R, N) as lists without the -1 padding."""
    return [[p for p in row if p >= 0] for row in indices.tolist()]


@pytest.mark.parametrize("case", MATCH_CASES, ids=str)
def test_block_match_matches_brute_force(case: MatchCase) -> None:
    canvas = canvas_for(case)
    # a threshold within the range of the SSDs, so that the threshold decides
    threshold = 64 * 4000.0

    indices = match(canvas, case, threshold)

    for b in range(case.batch):
        assert group_lists(indices[b]) == brute_force_groups(canvas[b].double().numpy(), case, threshold)


@pytest.mark.parametrize("case", MATCH_CASES, ids=str)
def test_block_match_in_smallest_chunks_matches_brute_force(case: MatchCase, monkeypatch) -> None:
    monkeypatch.setattr(_bm3d_ops, "_CANDIDATE_ELEMENTS_PER_CHUNK", 1)
    canvas = canvas_for(case)
    threshold = 64 * 4000.0

    indices = match(canvas, case, threshold)

    for b in range(case.batch):
        assert group_lists(indices[b]) == brute_force_groups(canvas[b].double().numpy(), case, threshold)


@pytest.mark.parametrize("case", MATCH_CASES, ids=str)
def test_block_match_groups_are_well_formed(case: MatchCase) -> None:
    canvas = canvas_for(case)
    width = canvas.shape[-1]
    radius = case.search_size // 2

    indices = match(canvas, case)

    assert indices.dtype == torch.int32
    assert indices.shape == (case.batch, len(reference_blocks(case)), case.max_group)
    for b in range(case.batch):
        for (ry, rx), row in zip(reference_blocks(case), indices[b].tolist()):
            group = [p for p in row if p >= 0]
            assert group[0] == ry * width + rx
            assert len(group) & (len(group) - 1) == 0
            assert row[len(group) :] == [-1] * (case.max_group - len(group))
            assert all(abs(p // width - ry) <= radius and abs(p % width - rx) <= radius for p in group)


def test_block_match_constant_image_fills_groups_by_position() -> None:
    case = MatchCase(20, 24, margin=0, search_size=7, max_group=16, strict=True)
    canvas = torch.full((1, 20, 24), 77.0)
    width = 24

    indices = match(canvas, case)

    for (ry, rx), group in zip(reference_blocks(case), group_lists(indices[0])):
        window = [
            y * width + x
            for y in range(max(0, ry - 3), min(20 - PATCH, ry + 3) + 1)
            for x in range(max(0, rx - 3), min(width - PATCH, rx + 3) + 1)
            if (y, x) != (ry, rx)
        ]
        size = 1 << (min(len(window) + 1, 16).bit_length() - 1)
        assert group == [ry * width + rx] + sorted(window)[: size - 1]


def filter_inputs(case: MatchCase, name: str) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Canvas (B, 3, H', W') with values in [1, 255], its groups, and transform, inverse and Kaiser window."""
    canvas = canvas_for(case, channels=3).clamp_min(1.0)
    indices = match(canvas[:, 0].contiguous(), case)
    forward, inverse = transform_matrices(name, PATCH)
    matrices = [to_float32_tensor(m, "cpu") for m in (forward, inverse, kaiser_window(PATCH, 2.0))]
    return canvas, indices, matrices


def inner(x: torch.Tensor, margin: int) -> torch.Tensor:
    return x[..., margin : x.shape[-2] - margin, margin : x.shape[-1] - margin]


# Tests: with nothing thresholded or attenuated, filtering is the identity on every image pixel; a pixel
# without estimates would be 0 instead of its value in [1, 255].
# Covered by: test_bm3d.py checks that real thresholds denoise.
@pytest.mark.parametrize("case", MATCH_CASES[1:], ids=str)
def test_hard_threshold_without_thresholds_is_identity(case: MatchCase) -> None:
    canvas, indices, matrices = filter_inputs(case, "bior1.5")

    out = bm3d_hard_threshold(canvas, indices, *matrices, 0.0, 0.0, 0.0, True)

    torch.testing.assert_close(inner(out, case.margin), inner(canvas, case.margin), atol=1e-3, rtol=0)


@pytest.mark.parametrize("case", MATCH_CASES[1:], ids=str)
def test_wiener_without_noise_is_identity(case: MatchCase) -> None:
    canvas, indices, matrices = filter_inputs(case, "dct")

    # a negligible variance keeps W = 1 without dividing 0 by 0 where a coefficient vanishes
    out = bm3d_wiener(canvas, canvas, indices, *matrices, 1e-20, 1e-20, 1e-20, True)

    torch.testing.assert_close(inner(out, case.margin), inner(canvas, case.margin), atol=1e-3, rtol=0)


@requires_opcheck
def test_block_match_passes_opcheck() -> None:
    case = MATCH_CASES[3]
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_block_match.default,
        (canvas_for(case), case.margin, PATCH, STEP, case.search_size, case.max_group, 1e5, case.strict, True),
    )


@requires_opcheck
def test_hard_threshold_passes_opcheck() -> None:
    canvas, indices, matrices = filter_inputs(MATCH_CASES[3], "bior1.5")
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_hard_threshold.default, (canvas, indices, *matrices, 30.0, 20.0, 20.0, True)
    )


@requires_opcheck
def test_wiener_passes_opcheck() -> None:
    canvas, indices, matrices = filter_inputs(MATCH_CASES[3], "dct")
    torch.library.opcheck(
        torch.ops.dltoolbox.bm3d_wiener.default, (canvas, canvas * 0.9, indices, *matrices, 100.0, 50.0, 50.0, True)
    )
