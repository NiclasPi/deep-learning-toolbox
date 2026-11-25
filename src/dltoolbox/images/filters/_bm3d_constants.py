"""Parameters, transforms and exact-order arithmetic for C-BM3D.

The constants are float64 numpy arrays. ``to_float32_tensor`` converts them into the float32 tensors
that both the PyTorch reference and the CUDA kernels use, so the two always share the same values.

The exact-order primitives compute sums in a fixed order with separately rounded products and
sums (no fused multiply-add), using only elementwise torch ops. The exact CUDA kernels compute the
same sequence, so both produce bit-identical results.

References:
    - [TIP] K. Dabov et al., "Image denoising by sparse 3D transform-domain collaborative filtering",
      IEEE TIP 16(8), 2007.
    - [ICIP] K. Dabov et al., "Color image denoising via sparse 3D collaborative filtering with grouping
      constraint in luminance-chrominance space", ICIP 2007.
    - [IPOL] M. Lebrun, "An analysis and implementation of the BM3D image denoising method", IPOL 2012,
      https://doi.org/10.5201/ipol.2012.l-bm3d
"""

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch


@dataclass(frozen=True)
class Bm3dStepParams:
    """Parameters of one BM3D step.

    Args:
        patch_size: Block size k; blocks are k x k pixels.
        max_group: Upper bound N on the number of blocks in a group.
        step: Distance in pixels between neighboring reference blocks along each axis.
        search_size: Side length of the square search window centered on a reference block.
        threshold: Match threshold on the normalized distance ``SSD / k^2``, on the [0, 255] scale.
        strict: Whether a match needs ``SSD / k^2 < threshold`` instead of ``<= threshold``.
        transform: Name of the 2D transform, ``"bior1.5"`` or ``"dct"``.
        kaiser_beta: Shape parameter of the Kaiser window used in the aggregation.
    """

    patch_size: int
    max_group: int
    step: int
    search_size: int
    threshold: float
    strict: bool
    transform: str
    kaiser_beta: float


@dataclass(frozen=True)
class Bm3dProfile:
    """Parameters of both BM3D steps.

    Args:
        hard: Step 1 (collaborative hard thresholding).
        wiener: Step 2 (collaborative Wiener filtering).
        lambda_3d: Hard threshold of step 1 in units of the channel's noise standard deviation.
    """

    hard: Bm3dStepParams
    wiener: Bm3dStepParams
    lambda_3d: float


# [TIP] Table I, Normal Profile for sigma <= 40; strictness from [TIP] eqs. (5) and (7)
NORMAL_PROFILE = Bm3dProfile(
    hard=Bm3dStepParams(
        patch_size=8,
        max_group=16,
        step=3,
        search_size=39,
        threshold=2500.0,
        strict=False,
        transform="bior1.5",
        kaiser_beta=2.0,
    ),
    wiener=Bm3dStepParams(
        patch_size=8,
        max_group=32,
        step=3,
        search_size=39,
        threshold=400.0,
        strict=True,
        transform="dct",
        kaiser_beta=2.0,
    ),
    lambda_3d=2.7,
)

# [TIP] eq. (13); [ICIP] eq. (1) misprints row 2 without the minus sign. The rows are orthogonal with
# squared norm 1/3, so the inverse is 3 * A^T.
OPPONENT_MATRIX = np.array(
    [
        [1 / 3, 1 / 3, 1 / 3],
        [1 / math.sqrt(6), 0.0, -1 / math.sqrt(6)],
        [1 / (3 * math.sqrt(2)), -math.sqrt(2) / 3, 1 / (3 * math.sqrt(2))],
    ]
)
OPPONENT_INVERSE = 3 * OPPONENT_MATRIX.T

# Bior1.5 filters from [IPOL] section 4.3.2: analysis (decomposition) low and high pass, synthesis
# (reconstruction) low and high pass
_BIOR15_LPD = math.sqrt(2) / 256 * np.array([3, -3, -22, 22, 128, 128, 22, -22, -3, 3], dtype=np.float64)
_BIOR15_HPD = math.sqrt(2) / 2 * np.array([0, 0, 0, 0, -1, 1, 0, 0, 0, 0], dtype=np.float64)
_BIOR15_LPR = math.sqrt(2) / 2 * np.array([0, 0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.float64)
_BIOR15_HPR = math.sqrt(2) / 256 * np.array([3, 3, -22, -22, 128, -128, 22, 22, -3, -3], dtype=np.float64)
# the periodically extended input starts this many samples before the signal, which pairs the
# central filter taps with samples (2i, 2i + 1)
_BIOR15_OFFSET = 4


def _filter_band(taps: np.ndarray, size: int) -> np.ndarray:
    """Matrix of shape (size // 2, size) of one filter applied with periodic extension and downsampling by 2.

    Row ``i`` holds ``taps[k]`` at column ``(2i + k - 4) mod size``, accumulating taps that wrap onto
    the same column for small sizes.
    """
    band = np.zeros((size // 2, size))
    for i in range(size // 2):
        for k, tap in enumerate(taps):
            band[i, (2 * i + k - _BIOR15_OFFSET) % size] += tap
    return band


def _check_power_of_two(size: int) -> None:
    if size < 1 or size & (size - 1):
        raise ValueError(f"Size must be a power of two, got {size}")


def bior15_analysis_level(size: int) -> np.ndarray:
    """One level of the Bior1.5 analysis filterbank as a (size, size) matrix: low pass rows, then high pass rows.

    Args:
        size: Signal length, an even number.

    Returns:
        The float64 matrix mapping a signal to its ``size // 2`` low-pass and ``size // 2`` high-pass coefficients.
    """
    return np.vstack([_filter_band(_BIOR15_LPD, size), _filter_band(_BIOR15_HPD, size)])


def bior15_synthesis_level(size: int) -> np.ndarray:
    """One level of the Bior1.5 synthesis filterbank, the inverse of ``bior15_analysis_level(size)``.

    Built from the reconstruction filters of [IPOL], reversed and with the analysis offset.

    Args:
        size: Signal length, an even number.

    Returns:
        The float64 (size, size) matrix mapping low-pass and high-pass coefficients back to the signal.
    """
    return np.hstack([_filter_band(_BIOR15_LPR[::-1], size).T, _filter_band(_BIOR15_HPR[::-1], size).T])


def _full_dyadic(level: Callable[[int], np.ndarray], size: int) -> np.ndarray:
    """Compose single-level matrices into a full dyadic decomposition, iterating on the low-pass part."""
    matrix = np.eye(size)
    n = size
    while n > 1:
        step = np.eye(size)
        step[:n, :n] = level(n)
        matrix = step @ matrix
        n //= 2
    return matrix


def bior15_analysis_matrix(size: int) -> np.ndarray:
    """Full dyadic Bior1.5 decomposition of length ``size``, as the filterbank computes it, rows not normalized.

    Applies the analysis filterbank of [IPOL] section 4.3.2 with periodic extension, iterated on the
    low-pass coefficients until one remains. Row 0 is then the constant (DC) basis vector.

    Args:
        size: Transform length, a power of two.

    Returns:
        The float64 (size, size) matrix.

    Raises:
        ValueError: If ``size`` is not a power of two.
    """
    _check_power_of_two(size)
    return _full_dyadic(bior15_analysis_level, size)


def bior15_matrices(size: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward and inverse matrices of the Bior1.5 transform that BM3D uses.

    The forward matrix is ``bior15_analysis_matrix(size)`` with each row scaled to unit Euclidean norm, as in
    the MATLAB implementation of [TIP]'s authors. White noise of standard deviation sigma then has standard
    deviation sigma in every coefficient, which the hard threshold ``lambda_3d * sigma`` assumes. For size 8,
    the filterbank's rows 1 to 3 have norms 1.057, 1.029 and 1.029.

    Args:
        size: Transform length, a power of two.

    Returns:
        ``(forward, inverse)`` as float64 arrays of shape (size, size), with ``inverse`` the matrix inverse
        of ``forward``.

    Raises:
        ValueError: If ``size`` is not a power of two.
    """
    analysis = bior15_analysis_matrix(size)
    forward = analysis / np.linalg.norm(analysis, axis=1, keepdims=True)
    return forward, np.linalg.inv(forward)


def bior15_synthesis_matrix(size: int) -> np.ndarray:
    """Inverse of the full dyadic Bior1.5 decomposition built from the synthesis filters alone.

    Args:
        size: Transform length, a power of two.

    Returns:
        The float64 (size, size) matrix, equal to ``np.linalg.inv(bior15_analysis_matrix(size))`` up to
        rounding.
    """
    _check_power_of_two(size)
    matrix = np.eye(size)
    n = 2
    while n <= size:
        step = np.eye(size)
        step[:n, :n] = bior15_synthesis_level(n)
        # undo the coarsest analysis level first
        matrix = step @ matrix
        n *= 2
    return matrix


def dct_matrix(size: int) -> np.ndarray:
    """Orthonormal DCT-II matrix: ``M[i, j] = s_i * cos(pi * (2j + 1) * i / (2 * size))``.

    ``s_0 = sqrt(1 / size)`` and ``s_i = sqrt(2 / size)`` otherwise, so the first coefficient is normalized
    too, as [IPOL] section 4.1 requires for hard thresholding.

    Args:
        size: Transform length.

    Returns:
        The float64 (size, size) matrix; its inverse is its transpose.
    """
    i = np.arange(size)[:, None]
    j = np.arange(size)[None, :]
    matrix = np.sqrt(2 / size) * np.cos(np.pi * (2 * j + 1) * i / (2 * size))
    matrix[0] = np.sqrt(1 / size)
    return matrix


def transform_matrices(name: str, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Forward and inverse matrices of the 1D transform ``name`` whose separable product forms the 2D transform.

    Args:
        name: ``"bior1.5"`` or ``"dct"``.
        size: Transform length.

    Returns:
        ``(forward, inverse)`` as float64 arrays of shape (size, size).

    Raises:
        ValueError: If ``name`` is unknown.
    """
    if name == "bior1.5":
        return bior15_matrices(size)
    if name == "dct":
        forward = dct_matrix(size)
        return forward, forward.T.copy()
    raise ValueError(f"Unknown transform {name!r}")


def kaiser_window(size: int, beta: float) -> np.ndarray:
    """2D Kaiser window ``outer(np.kaiser(size, beta), np.kaiser(size, beta))`` as float64.

    With ``size = 8`` and ``beta = 2.0`` it matches the table in [IPOL] section 4.4.

    Args:
        size: Window side length.
        beta: Kaiser shape parameter.

    Returns:
        The (size, size) window.
    """
    window = np.kaiser(size, beta)
    return np.outer(window, window)


def channel_sigmas(sigma_rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    """Noise standard deviations of the Y, U and V channels for independent RGB noise.

    Computes ``sqrt(A^2 @ sigma_rgb^2)`` with ``A = OPPONENT_MATRIX`` squared elementwise ([ICIP] section 4).

    Args:
        sigma_rgb: Noise standard deviations of the R, G and B channels.

    Returns:
        The standard deviations of Y, U and V.
    """
    variances = (OPPONENT_MATRIX**2) @ (np.asarray(sigma_rgb, dtype=np.float64) ** 2)
    y, u, v = np.sqrt(variances)
    return float(y), float(u), float(v)


def reference_positions(size: int, margin: int, patch_size: int, step: int) -> list[int]:
    """Positions of the reference blocks along one axis of the canvas.

    The blocks lie in the image, which starts at ``margin`` on the canvas: positions are
    ``margin + 0, margin + step, ...`` up to ``margin + size - patch_size``, plus ``margin + size - patch_size``
    itself if the step misses it, so every pixel of the image is covered.

    Args:
        size: Image size along the axis, without the margins. At least ``patch_size``.
        margin: Padding on each side of the image on the canvas.
        patch_size: Block size.
        step: Distance between neighboring positions.

    Returns:
        The strictly increasing canvas positions.

    Raises:
        ValueError: If ``size < patch_size``.
    """
    if size < patch_size:
        raise ValueError(f"Size {size} is smaller than the patch size {patch_size}")
    last = size - patch_size
    positions = list(range(0, last + 1, step))
    if positions[-1] != last:
        positions.append(last)
    return [margin + position for position in positions]


def _symmetric_indices(size: int, margin: int) -> list[int]:
    """Source index of each padded position for symmetric padding, mirroring repeatedly with period ``2 * size``."""
    indices = []
    for i in range(-margin, size + margin):
        j = i % (2 * size)
        indices.append(j if j < size else 2 * size - 1 - j)
    return indices


def pad_symmetric(x: torch.Tensor, margin: int) -> torch.Tensor:
    """Pad the last two dimensions symmetrically by ``margin``, repeating the edge pixel like numpy's ``"symmetric"``.

    Margins larger than the image mirror repeatedly.

    Args:
        x: Tensor of shape (..., H, W).
        margin: Padding on each side of both dimensions, at least 0.

    Returns:
        Tensor of shape (..., H + 2 * margin, W + 2 * margin).
    """
    rows = torch.tensor(_symmetric_indices(x.shape[-2], margin), device=x.device)
    cols = torch.tensor(_symmetric_indices(x.shape[-1], margin), device=x.device)
    return x.index_select(-2, rows).index_select(-1, cols)


def to_float32_tensor(array: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Convert a float64 constant to the contiguous float32 tensor that the reference and the kernels share.

    Args:
        array: The constant.
        device: Target device.

    Returns:
        The rounded float32 tensor on ``device``.
    """
    return torch.tensor(array, dtype=torch.float32, device=device)


def sequential_sum(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sum along ``dim`` from the first element to the last, rounding after every addition.

    Args:
        x: Tensor to reduce.
        dim: Dimension to sum over; it is removed.

    Returns:
        ``((x[0] + x[1]) + x[2]) + ...`` along ``dim``.
    """
    x = x.movedim(dim, 0)
    total = x[0]
    for i in range(1, x.shape[0]):
        total = total + x[i]
    return total


def fold_sum(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Sum along ``dim`` by repeatedly adding the second half to the first half.

    This is the order of a warp butterfly reduction: with size n, ``s[i] = s[i] + s[i + n/2]`` for
    ``i < n/2``, repeated until one value remains.

    Args:
        x: Tensor to reduce; its size along ``dim`` is a power of two.
        dim: Dimension to sum over; it is removed.

    Returns:
        The folded sum.

    Raises:
        ValueError: If the size along ``dim`` is not a power of two.
    """
    _check_power_of_two(x.shape[dim])
    x = x.movedim(dim, 0)
    while x.shape[0] > 1:
        half = x.shape[0] // 2
        x = x[:half] + x[half:]
    return x[0]


def ssd_rows_then_total(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Sum of squared differences of patches: each row summed left to right, then the row sums top to bottom.

    Args:
        a: Patches of shape (..., k, k).
        b: Patches broadcastable to ``a``.

    Returns:
        The SSD of shape (...).
    """
    diff = a - b
    return sequential_sum(sequential_sum(diff * diff, dim=-1), dim=-1)


def _matrix_times_vectors(matrix: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``out[..., i] = sum_k matrix[i, k] * x[..., k]``, summed sequentially over k from the first product."""
    outputs = []
    for i in range(matrix.shape[0]):
        acc = matrix[i, 0] * x[..., 0]
        for k in range(1, matrix.shape[1]):
            acc = acc + matrix[i, k] * x[..., k]
        outputs.append(acc)
    return torch.stack(outputs, dim=-1)


def transform_2d(patches: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """Separable 2D transform ``Y = M X M^T`` of each patch, rows first.

    First along rows, ``T[r, i] = sum_k M[i, k] * X[r, k]``, then along columns,
    ``Y[i, j] = sum_k M[i, k] * T[k, j]``. Both sums run sequentially over k, starting from the first
    product, with every product and sum rounded to float32.

    Args:
        patches: Float32 patches of shape (..., k, k).
        matrix: Float32 (k, k) matrix on the same device.

    Returns:
        The transformed patches of shape (..., k, k).
    """
    rows = _matrix_times_vectors(matrix, patches)
    return _matrix_times_vectors(matrix, rows.transpose(-1, -2)).transpose(-1, -2)


def _inv_sqrt2(x: torch.Tensor) -> torch.Tensor:
    return torch.tensor(1 / math.sqrt(2), dtype=torch.float32, device=x.device)


def haar_forward(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Orthonormal full dyadic Haar transform along ``dim``, as butterflies.

    At level h = 1, 2, 4, ... the pairs ``(a, b)`` at positions ``(i, i + h)``, for i a multiple of 2h,
    become ``s = (a + b) * c`` at i and ``d = (a - b) * c`` at i + h, with ``c = float32(1/sqrt(2))``.

    Args:
        x: Float32 tensor whose size along ``dim`` is a power of two.
        dim: Dimension to transform.

    Returns:
        The coefficients, the same shape as ``x``; position 0 holds the DC coefficient.

    Raises:
        ValueError: If the size along ``dim`` is not a power of two.
    """
    _check_power_of_two(x.shape[dim])
    c = _inv_sqrt2(x)
    out = x.movedim(dim, -1).clone()
    h = 1
    while h < out.shape[-1]:
        a = out[..., 0 :: 2 * h]
        b = out[..., h :: 2 * h]
        s, d = (a + b) * c, (a - b) * c
        out[..., 0 :: 2 * h] = s
        out[..., h :: 2 * h] = d
        h *= 2
    return out.movedim(-1, dim)


def haar_inverse(x: torch.Tensor, dim: int) -> torch.Tensor:
    """Inverse of ``haar_forward``: levels in reverse order with ``a = (s + d) * c`` and ``b = (s - d) * c``.

    Args:
        x: Float32 Haar coefficients whose size along ``dim`` is a power of two.
        dim: Dimension to transform.

    Returns:
        The reconstructed tensor, the same shape as ``x``.

    Raises:
        ValueError: If the size along ``dim`` is not a power of two.
    """
    _check_power_of_two(x.shape[dim])
    c = _inv_sqrt2(x)
    out = x.movedim(dim, -1).clone()
    h = out.shape[-1] // 2
    while h >= 1:
        s = out[..., 0 :: 2 * h]
        d = out[..., h :: 2 * h]
        a, b = (s + d) * c, (s - d) * c
        out[..., 0 :: 2 * h] = a
        out[..., h :: 2 * h] = b
        h //= 2
    return out.movedim(-1, dim)
