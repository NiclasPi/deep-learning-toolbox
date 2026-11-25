"""C-BM3D stages as dltoolbox custom ops: block matching, hard-threshold filtering and Wiener filtering.

Each op has a pure-PyTorch reference implementation, registered for every device, and a CUDA kernel
in ``dltoolbox-kernels`` (see :mod:`dltoolbox.custom_ops`). The references compute every comparison
and output in the exact arithmetic order of ``_bm3d_constants``, so they give the same bits on every
device, and the exact variant of the kernels (``exact=True``) gives the same bits as the references.
The references always compute exactly and ignore ``exact``.

All ops work on a canvas: the image padded by ``margin`` pixels on each side (0 for no padding).
Reference blocks lie in the image, search windows are clipped to the canvas, and estimates are
aggregated on the whole canvas. Canvas tensors are float32 YUV with values on the [0, 255] scale.
"""

import torch

from dltoolbox.custom_ops import custom_op
from dltoolbox.images.filters._bm3d_constants import (
    fold_sum,
    haar_forward,
    haar_inverse,
    reference_positions,
    sequential_sum,
    transform_2d,
)

# Aggregation sums int64 fixed-point values, round(x * 2^32), so its result doesn't depend on the order
# of the additions. Overflow bound for 8x8 patches, step 3 and search radius 19: a pixel lies in at most
# 64 block positions, each matched by at most 14^2 reference blocks (12 grid steps per axis within the
# radius, plus the end of the grid), so it receives at most 2^13.6 contributions. Each is w * K * estimate
# with |w * K| <= 1 and |estimate| < 2^14 (the norm of a group of at most 32 patches of values within
# [-255, 255], times the condition number of the transforms), so the sum stays below 2^(13.6 + 14 + 32) < 2^63.
_FIXED_POINT_SCALE = 2.0**32
_INT64_MAX = torch.iinfo(torch.int64).max
# position bits of a selection key; canvas positions must fit
_POSITION_MASK = (1 << 31) - 1
# upper bound on the elements of each intermediate tensor of block matching
_CANDIDATE_ELEMENTS_PER_CHUNK = 1 << 24
# upper bound on the groups filtered at once
_GROUPS_PER_CHUNK = 2048


def num_reference_positions(size: int, margin: int, patch_size: int, step: int) -> int:
    """Number of reference positions along one canvas axis, ``len(reference_positions(size - 2 * margin, ...))``.

    Written as arithmetic so that fake implementations can evaluate it on symbolic sizes.

    Args:
        size: Canvas size along the axis.
        margin: Padding on each side of the image on the canvas.
        patch_size: Block size.
        step: Distance between neighboring reference positions.

    Returns:
        The number of positions.
    """
    return (size - 2 * margin - patch_size + step - 1) // step + 1


def _floor_power_of_two_table(max_group: int, device: torch.device) -> torch.Tensor:
    """Entry ``n`` is the largest power of two <= n, for n in [0, max_group]; entry 0 is 0."""
    table = [0] + [1 << (n.bit_length() - 1) for n in range(1, max_group + 1)]
    return torch.tensor(table, dtype=torch.int64, device=device)


@custom_op("bm3d_block_match")
def bm3d_block_match(
    luma: torch.Tensor,
    margin: int,
    patch_size: int,
    step: int,
    search_size: int,
    max_group: int,
    threshold: float,
    strict: bool,
    exact: bool,
) -> torch.Tensor:
    """Group similar blocks by block matching on the luminance canvas.

    For each reference block, the candidates are all block positions within ``search_size // 2`` pixels
    of it along each axis, clipped to the canvas. A candidate matches if the SSD of its pixels with
    the reference block's, summed in ``ssd_rows_then_total`` order, is ``<= threshold`` (``< threshold``
    if ``strict``). The reference block always matches. The group keeps the largest power of two not
    above min(matches, ``max_group``) matches, ordered by the key
    ``(float32 bits of SSD) << 32 | (not the reference block) << 31 | flat canvas position``: by SSD,
    the reference block first among equal SSDs, then by position.

    Args:
        luma: Float32 luminance canvas of shape (B, H', W'). ``H' * W'`` must be below 2^31.
        margin: Padding on each side of the image on the canvas. Reference blocks lie in the image.
        patch_size: Block size k.
        step: Distance between neighboring reference blocks; the last row and column of blocks are added.
        search_size: Side length of the search window; odd.
        max_group: Upper bound on the group size; a power of two.
        threshold: Match threshold on the SSD, i.e. ``tau * k^2``; rounded to float32.
        strict: Whether matches need ``SSD < threshold`` instead of ``SSD <= threshold``.
        exact: Whether the CUDA kernel computes bit-identically to this reference. Ignored here.

    Returns:
        Int32 tensor of shape (B, R, max_group): for each reference block in raster order of the
        reference positions, the flat canvas positions ``y * W' + x`` of its group, padded with -1.
    """
    batch, height, width = luma.shape
    device = luma.device
    k = patch_size
    rows = reference_positions(height - 2 * margin, margin, k, step)
    cols = reference_positions(width - 2 * margin, margin, k, step)
    cols_t = torch.tensor(cols, device=device)
    ref_y = torch.tensor(rows, device=device).repeat_interleave(len(cols))
    ref_x = cols_t.repeat(len(rows))
    radius = search_size // 2
    offsets = torch.arange(-radius, radius + 1, device=device)
    # candidates in raster order of the search window
    dy = offsets.repeat_interleave(len(offsets))
    dx = offsets.repeat(len(offsets))
    is_reference = (dy == 0) & (dx == 0)
    not_reference_bit = (~is_reference).to(torch.int64) << 31

    # zeros outside the canvas; the candidates that read them are not valid
    padded = torch.nn.functional.pad(luma, (radius,) * 4)
    last_y, last_x = height - k, width - k
    threshold_f32 = torch.tensor(threshold, dtype=torch.float32, device=device)
    group_size_of = _floor_power_of_two_table(max_group, device)
    take = min(max_group, len(dy))
    slots = torch.arange(take, device=device)

    out = torch.full((batch, len(ref_y), max_group), -1, dtype=torch.int32, device=device)
    # bounds the SSDs of a band, B * rows * cols * side^2, and one offset row of it in _band_ssd, B * side * span * W'
    by_candidates = _CANDIDATE_ELEMENTS_PER_CHUNK // (batch * len(cols) * len(dy))
    by_span = (_CANDIDATE_ELEMENTS_PER_CHUNK // (batch * len(offsets) * width) - k) // step + 1
    rows_per_band = max(1, min(by_candidates, by_span))
    for row_start in range(0, len(rows), rows_per_band):
        band = rows[row_start : row_start + rows_per_band]
        start, end = row_start * len(cols), (row_start + len(band)) * len(cols)
        ry, rx = ref_y[start:end], ref_x[start:end]
        cy, cx = ry[:, None] + dy, rx[:, None] + dx
        valid = (cy >= 0) & (cy <= last_y) & (cx >= 0) & (cx <= last_x)
        cy, cx = cy.clamp(0, last_y), cx.clamp(0, last_x)

        ssd = _band_ssd(luma, padded, band, cols_t, k, radius).flatten(1, 2).contiguous()  # (B, R_band, O)
        within = ssd < threshold_f32 if strict else ssd <= threshold_f32
        match = (within & valid) | is_reference
        keys = (ssd.view(torch.int32).to(torch.int64) << 32) | not_reference_bit | (cy * width + cx)
        keys = torch.where(match, keys, _INT64_MAX)

        group_size = group_size_of[match.sum(-1).clamp(max=max_group)]
        best = keys.topk(take, dim=-1, largest=False, sorted=True).values
        positions = torch.where(slots < group_size[..., None], best & _POSITION_MASK, -1)
        out[:, start:end, :take] = positions.to(torch.int32)
    return out


def _band_ssd(
    luma: torch.Tensor, padded: torch.Tensor, band: list[int], cols: torch.Tensor, k: int, radius: int
) -> torch.Tensor:
    """SSD of the reference blocks at rows ``band`` and columns ``cols`` with every candidate of their search windows.

    Computed per search offset on the canvas rows the band covers, and only at the reference positions:
    summing k shifted columns, then k shifted rows, adds the same values in the same order as
    ``ssd_rows_then_total`` on the gathered patches, so the result has the same bits.

    Args:
        luma: Float32 luminance canvas of shape (B, H', W').
        padded: ``luma`` zero padded by ``radius`` on each side.
        band: Consecutive reference rows, increasing.
        cols: Reference columns, int64 on ``luma``'s device.
        k: Block size.
        radius: Search radius; the window has ``2 * radius + 1`` offsets per axis.

    Returns:
        Float32 tensor of shape (B, len(band), len(cols), (2 * radius + 1)^2), offsets in raster order of the
        search window. Values of candidates outside the canvas are meaningless.
    """
    batch, _, width = luma.shape
    side = 2 * radius + 1
    top, bottom = band[0], band[-1] + k
    span = bottom - top
    band_rows = torch.tensor(band, device=luma.device) - top
    references = luma[:, None, None, top:bottom]  # (B, 1, 1, span, W')
    # windows[b, i, j] is the canvas rows [top, bottom) shifted by (i - radius, j - radius)
    windows = padded[:, top : bottom + 2 * radius].unfold(1, span, 1).unfold(2, width, 1)  # (B, side, side, span, W')
    dy_per_chunk = max(1, _CANDIDATE_ELEMENTS_PER_CHUNK // (batch * side * span * width))
    parts = []
    for i in range(0, side, dy_per_chunk):
        diff = windows[:, i : i + dy_per_chunk] - references
        squared = diff * diff
        row_sums = squared[..., cols]
        for t in range(1, k):
            row_sums = row_sums + squared[..., cols + t]
        total = row_sums[..., band_rows, :]
        for s in range(1, k):
            total = total + row_sums[..., band_rows + s, :]
        parts.append(total)  # (B, n, side, len(band), len(cols))
    return torch.cat(parts, dim=1).flatten(1, 2).permute(0, 2, 3, 1)


@bm3d_block_match.register_fake
def _(
    luma: torch.Tensor,
    margin: int,
    patch_size: int,
    step: int,
    search_size: int,
    max_group: int,
    threshold: float,
    strict: bool,
    exact: bool,
) -> torch.Tensor:
    batch, height, width = luma.shape
    num_refs = num_reference_positions(height, margin, patch_size, step) * num_reference_positions(
        width, margin, patch_size, step
    )
    return luma.new_empty((batch, num_refs, max_group), dtype=torch.int32)


def _to_fixed_point(x: torch.Tensor) -> torch.Tensor:
    """``round_half_even(x * 2^32)`` as int64; the scaling is exact in float32."""
    return torch.round(x * _FIXED_POINT_SCALE).to(torch.int64)


def _filter_groups(noisy, basic, indices, transform, inverse, kaiser, shrink) -> torch.Tensor:
    """Collaborative filtering and aggregation shared by both filter ops.

    ``shrink(spectrum, basic_spectrum)`` gets the 3D spectra of shape (M, n, C, k, k) of M groups of size n
    (``basic_spectrum`` is None without ``basic``) and returns the filtered spectrum and the weights (M, C).
    """
    batch, channels, height, width = noisy.shape
    device = noisy.device
    transform, inverse, kaiser = (m.to(device) for m in (transform, inverse, kaiser))
    k = transform.shape[0]
    num = torch.zeros(batch * channels * height * width, dtype=torch.int64, device=device)
    den = torch.zeros_like(num)

    num_refs = indices.shape[1]
    flat_indices = indices.flatten(0, 1)
    group_sizes = (flat_indices >= 0).sum(-1)
    batch_of_group = torch.arange(batch, device=device).repeat_interleave(num_refs)
    noisy_patches = noisy.unfold(2, k, 1).unfold(3, k, 1)  # (B, C, H' - k + 1, W' - k + 1, k, k) view
    basic_patches = None if basic is None else basic.unfold(2, k, 1).unfold(3, k, 1)
    r = torch.arange(k, device=device)
    pixel_offsets = r[:, None] * width + r[None, :]
    channel_offsets = torch.arange(channels, device=device) * (height * width)

    # Haar needs groups of one size at a time
    for n in group_sizes.unique().tolist():
        for groups in (group_sizes == n).nonzero().squeeze(1).split(_GROUPS_PER_CHUNK):
            b = batch_of_group[groups]
            positions = flat_indices[groups, :n].to(torch.int64)  # (M, n)
            py, px = positions // width, positions % width
            spectrum = haar_forward(transform_2d(noisy_patches[b[:, None], :, py, px], transform), dim=1)
            basic_spectrum = None
            if basic_patches is not None:
                basic_spectrum = haar_forward(transform_2d(basic_patches[b[:, None], :, py, px], transform), dim=1)

            filtered, weight = shrink(spectrum, basic_spectrum)
            estimate = transform_2d(haar_inverse(filtered, dim=1), inverse)  # (M, n, C, k, k)
            weighted_window = weight[:, None, :, None, None] * kaiser  # (M, 1, C, k, k)

            pixels = (
                (b * (channels * height * width))[:, None, None, None, None]
                + channel_offsets[None, None, :, None, None]
                + positions[:, :, None, None, None]
                + pixel_offsets
            ).flatten()
            num.index_add_(0, pixels, _to_fixed_point(weighted_window * estimate).flatten())
            den.index_add_(0, pixels, _to_fixed_point(weighted_window.expand_as(estimate)).flatten())

    ratio = (num.to(torch.float64) / den.to(torch.float64)).to(torch.float32)
    return torch.where(den > 0, ratio, 0.0).view(batch, channels, height, width)


@custom_op("bm3d_hard_threshold")
def bm3d_hard_threshold(
    noisy: torch.Tensor,
    indices: torch.Tensor,
    transform: torch.Tensor,
    inverse: torch.Tensor,
    kaiser: torch.Tensor,
    threshold_y: float,
    threshold_u: float,
    threshold_v: float,
    exact: bool,
) -> torch.Tensor:
    """Collaborative hard thresholding of the groups and aggregation into the basic estimate (BM3D step 1).

    Each group of size n is transformed by ``transform_2d`` with ``transform`` and ``haar_forward`` across
    the group. Per channel, coefficients with ``|c| <= threshold`` are zeroed; ``N_har`` is the number of
    retained coefficients and the group's weight is ``w = 1 / N_har``, or 1 if ``N_har = 0``. The inverse
    transforms give the block estimates, aggregated as ``sum(w * K * estimate) / sum(w * K)`` per pixel
    with the Kaiser window K, both sums in int64 fixed point.

    Args:
        noisy: Float32 YUV canvas of shape (B, 3, H', W').
        indices: Int32 groups of shape (B, R, N) from ``bm3d_block_match``.
        transform: Float32 (k, k) matrix of the 1D transform whose separable product is the 2D transform,
            on the CPU: the CUDA kernel reads it on the host and passes it as kernel parameters.
        inverse: Float32 (k, k) inverse of ``transform``, on the CPU.
        kaiser: Float32 (k, k) Kaiser window, on the CPU.
        threshold_y: Hard threshold of the Y channel, ``lambda_3d * sigma_y``; rounded to float32.
        threshold_u: Hard threshold of the U channel; rounded to float32.
        threshold_v: Hard threshold of the V channel; rounded to float32.
        exact: Whether the CUDA kernel computes bit-identically to this reference. Ignored here.

    Returns:
        The aggregated canvas of shape (B, 3, H', W'), 0 where no block estimate falls.
    """
    thresholds = torch.tensor([threshold_y, threshold_u, threshold_v], dtype=torch.float32, device=noisy.device)
    thresholds = thresholds[:, None, None]

    def shrink(spectrum: torch.Tensor, _: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        keep = spectrum.abs() > thresholds
        retained = keep.sum((1, 3, 4))
        weight = torch.where(retained > 0, torch.ones_like(spectrum[:, 0, :, 0, 0]) / retained, 1.0)
        return torch.where(keep, spectrum, 0.0), weight

    return _filter_groups(noisy, None, indices, transform, inverse, kaiser, shrink)


@bm3d_hard_threshold.register_fake
def _(
    noisy: torch.Tensor,
    indices: torch.Tensor,
    transform: torch.Tensor,
    inverse: torch.Tensor,
    kaiser: torch.Tensor,
    threshold_y: float,
    threshold_u: float,
    threshold_v: float,
    exact: bool,
) -> torch.Tensor:
    return torch.empty_like(noisy, memory_format=torch.contiguous_format)


@custom_op("bm3d_wiener")
def bm3d_wiener(
    noisy: torch.Tensor,
    basic: torch.Tensor,
    indices: torch.Tensor,
    transform: torch.Tensor,
    inverse: torch.Tensor,
    kaiser: torch.Tensor,
    sigma2_y: float,
    sigma2_u: float,
    sigma2_v: float,
    exact: bool,
) -> torch.Tensor:
    """Collaborative Wiener filtering of the groups and aggregation into the final estimate (BM3D step 2).

    Both the noisy and the basic-estimate groups are transformed as in ``bm3d_hard_threshold``. Per channel,
    the Wiener coefficients ``W = B^2 / (B^2 + sigma^2)`` of the basic spectrum B scale the noisy spectrum.
    ``||W||^2`` sums ``W^2`` sequentially over each patch's coefficients in raster order and then with
    ``fold_sum`` across the group; the group's weight is ``1 / max(||W||^2, 1)``. Aggregation as in
    ``bm3d_hard_threshold``.

    Args:
        noisy: Float32 YUV canvas of shape (B, 3, H', W').
        basic: Float32 basic-estimate canvas of the same shape.
        indices: Int32 groups of shape (B, R, N) from ``bm3d_block_match`` on the basic estimate.
        transform: Float32 (k, k) matrix of the 1D transform whose separable product is the 2D transform,
            on the CPU: the CUDA kernel reads it on the host and passes it as kernel parameters.
        inverse: Float32 (k, k) inverse of ``transform``, on the CPU.
        kaiser: Float32 (k, k) Kaiser window, on the CPU.
        sigma2_y: Noise variance of the Y channel; rounded to float32.
        sigma2_u: Noise variance of the U channel; rounded to float32.
        sigma2_v: Noise variance of the V channel; rounded to float32.
        exact: Whether the CUDA kernel computes bit-identically to this reference. Ignored here.

    Returns:
        The aggregated canvas of shape (B, 3, H', W'), 0 where no block estimate falls.
    """
    sigma2 = torch.tensor([sigma2_y, sigma2_u, sigma2_v], dtype=torch.float32, device=noisy.device)[:, None, None]

    def shrink(spectrum: torch.Tensor, basic_spectrum: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        energy = basic_spectrum * basic_spectrum
        coefficients = energy / (energy + sigma2)
        per_patch = sequential_sum((coefficients * coefficients).flatten(-2), dim=-1)  # (M, n, C)
        norm2 = fold_sum(per_patch, dim=1)
        weight = torch.ones_like(norm2) / norm2.clamp_min(1.0)
        return coefficients * spectrum, weight

    return _filter_groups(noisy, basic, indices, transform, inverse, kaiser, shrink)


@bm3d_wiener.register_fake
def _(
    noisy: torch.Tensor,
    basic: torch.Tensor,
    indices: torch.Tensor,
    transform: torch.Tensor,
    inverse: torch.Tensor,
    kaiser: torch.Tensor,
    sigma2_y: float,
    sigma2_u: float,
    sigma2_v: float,
    exact: bool,
) -> torch.Tensor:
    return torch.empty_like(noisy, memory_format=torch.contiguous_format)
