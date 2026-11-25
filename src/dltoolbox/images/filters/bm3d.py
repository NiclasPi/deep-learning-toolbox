"""C-BM3D denoising for 8-bit RGB images as PyTorch tensors.

C-BM3D removes additive white Gaussian noise. For each 8x8 block of the image, it finds similar blocks
nearby (block matching), stacks them into a group, filters the group jointly in a 3D transform domain
(collaborative filtering), and returns the filtered blocks to their places, averaging where they
overlap (aggregation). This runs twice: step 1 hard-thresholds the transform coefficients and gives a
basic estimate; step 2 matches blocks again on the basic estimate and Wiener-filters the noisy groups
with the basic estimate as pilot.

Call ``bm3d`` with an RGB image of shape (3, H, W) or a batch of shape (B, 3, H, W), either uint8 or
float32 with values in [0, 255], and the standard deviation of the noise on the same scale, either one
number or one per RGB channel. The result has the same shape, dtype and device as the input::

    import torch
    from dltoolbox.images.filters.bm3d import bm3d

    images = torch.randint(0, 256, (8, 3, 256, 256), dtype=torch.uint8, device="cuda")
    denoised = bm3d(images, sigma=25.0)
    denoised = bm3d(images, sigma=(25.0, 20.0, 30.0), border="symmetric", deterministic=True)

How color images are denoised
-----------------------------
The image is converted to the opponent color space of [TIP] eq. (13): a luminance Y = (R + G + B) / 3
and two chrominances U and V. Block matching runs on Y only, and U and V reuse Y's groups ([ICIP]'s
grouping constraint): Y has the highest signal-to-noise ratio, so its groups are the most reliable.
Each channel's noise standard deviation follows from the RGB ones as ``sqrt(sum_j A[c, j]^2 * sigma_j^2)``,
which is ``sigma / sqrt(3)`` for equal noise in R, G and B.

Parameters
----------
``bm3d`` uses the Normal Profile for sigma <= 40 of [TIP] Table I for every sigma:

====================  ===============  ===============
Parameter             Step 1           Step 2
====================  ===============  ===============
Block size            8 x 8            8 x 8
2D transform          Bior1.5          DCT
1D transform          Haar             Haar
Max blocks per group  16               32
Reference block step  3 pixels         3 pixels
Search window         39 x 39          39 x 39
Match threshold       SSD / 64 <= 2500 SSD / 64 < 400
Shrinkage             hard, 2.7 sigma  Wiener
Kaiser window beta    2.0              2.0
====================  ===============  ===============

Above sigma = 40 the quality drops, because the profile [TIP] uses there is not implemented (see
"Possible extensions").

Borders
-------
- ``border="clip"`` (default) clips the search windows to the image, so blocks near the border have fewer
  candidates to match.
- ``border="symmetric"`` pads the image symmetrically by half the search window (19 pixels, repeating the
  edge pixel), so every search window has full size. Reference blocks still lie in the image, and the
  estimates of the padding are discarded.

Which implementation runs
-------------------------
- CUDA tensors run the CUDA kernels of the optional ``dltoolbox-kernels`` package (``kernels`` extra) when
  it is installed and loaded; ``dltoolbox.custom_ops.load_kernels()`` tells whether it is.
- Everything else runs the PyTorch reference implementation on the tensor's device: CPU tensors, CUDA
  tensors without the kernels, and other devices. On CUDA it is more than 100 times slower than the fast
  kernels; ``kernels/docs/bm3d.md`` lists timings.

Exact and fast kernels
----------------------
- The reference rounds every operation in a fixed order, so it gives the same bits on every device and
  in every run.
- ``deterministic=True`` runs the exact CUDA kernels, which give the same bits as the reference: a CUDA
  result equals the CPU result bit for bit.
- ``deterministic=False`` (default) runs the fast CUDA kernels, about 1.5 times faster. They let the
  compiler fuse multiplications and additions, which rounds differently. Because block matching compares
  distances, a rounding difference can occasionally change a group, so results differ from the exact ones
  slightly and locally. The tests require a PSNR of at least 45 dB between fast and exact results and a
  PSNR against the clean image within 0.02 dB of the exact one; on synthetic test images the fast and exact
  results agree to more than 100 dB.

Deviations from the papers
--------------------------
- The block distance is computed on the pixels of Y ([TIP]'s lambda_2D = 0), as [IPOL] does. [TIP]
  computes it on Bior1.5 coefficients, which differs because Bior1.5 is not orthonormal.
- The Bior1.5 basis vectors are scaled to unit norm, as in the MATLAB implementation of [TIP]'s authors, so
  white noise has standard deviation sigma in every coefficient, as the hard threshold assumes. [IPOL] uses
  the filterbank without scaling.
- The opponent matrix is [TIP]'s eq. (13); [ICIP] eq. (1) prints its second row without the minus sign.
- The step 1 weight is ``1 / N_har`` without [TIP] eq. (10)'s ``1 / sigma^2``: the factor is constant per
  channel and cancels, because each channel is aggregated separately.
- The step 2 weight is ``1 / max(||W||^2, 1)`` instead of [TIP] eq. (11)'s ``sigma^-2 ||W||^-2``. The
  guard bounds the weight of groups with almost no signal, e.g. the chrominance of gray regions, like
  eq. (10)'s guard ``N_har >= 1``.
- Groups are ordered by distance, with the reference block first among equal distances and then by
  position, and keep the largest power of two of matches up to the maximum ([TIP] section IV-B). The
  reference block always matches.
- The papers don't specify the border handling; both modes above are this implementation's.

Possible extensions
-------------------
- Walsh-Hadamard as 1D transform: [IPOL] section 4.3 measured it slightly better than Haar. It costs the
  same, and in the kernels it is the Haar butterfly with every lane active at every level.
- [TIP]'s Normal Profile for sigma > 40: 12 x 12 DCT blocks in step 1, 11 x 11 in step 2, distances on
  hard-thresholded coefficients (lambda_2D = 2), lambda_3D = 2.8 and steps of 4 and 6 pixels. The kernels
  support 8 x 8 blocks only.
- Grayscale input, i.e. BM3D on a single channel.
- Checking the PSNR against the papers' tables (Lena, Peppers, House, Kodak) once test images are available.

References
----------
- [TIP] K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian, "Image denoising by sparse 3D transform-domain
  collaborative filtering", IEEE Trans. Image Process. 16(8), 2007, https://doi.org/10.1109/TIP.2007.901238
- [ICIP] K. Dabov, A. Foi, V. Katkovnik, K. Egiazarian, "Color image denoising via sparse 3D collaborative
  filtering with grouping constraint in luminance-chrominance space", IEEE ICIP 2007.
- [IPOL] M. Lebrun, "An analysis and implementation of the BM3D image denoising method", Image Processing
  On Line 2, 2012, https://doi.org/10.5201/ipol.2012.l-bm3d
"""

from typing import Literal

import torch

from dltoolbox.images.filters._bm3d_constants import (
    NORMAL_PROFILE,
    OPPONENT_INVERSE,
    OPPONENT_MATRIX,
    Bm3dStepParams,
    channel_sigmas,
    kaiser_window,
    pad_symmetric,
    to_float32_tensor,
    transform_matrices,
)
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match, bm3d_hard_threshold, bm3d_wiener

_BORDERS = ("clip", "symmetric")


def _mix_channels(x: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    """``out[c] = (m[c, 0] * x[0] + m[c, 1] * x[1]) + m[c, 2] * x[2]`` along dim 1, rounded after every op."""
    channels = [
        (matrix[c, 0] * x[:, 0] + matrix[c, 1] * x[:, 1]) + matrix[c, 2] * x[:, 2] for c in range(matrix.shape[0])
    ]
    return torch.stack(channels, dim=1)


def _margin(params: Bm3dStepParams, border: str) -> int:
    return params.search_size // 2 if border == "symmetric" else 0


def _pad(x: torch.Tensor, margin: int) -> torch.Tensor:
    return pad_symmetric(x, margin) if margin else x


def _crop(x: torch.Tensor, margin: int) -> torch.Tensor:
    return x[..., margin : x.shape[-2] - margin, margin : x.shape[-1] - margin] if margin else x


def _match(luma: torch.Tensor, params: Bm3dStepParams, margin: int, exact: bool) -> torch.Tensor:
    k = params.patch_size
    threshold = float(torch.tensor(params.threshold * k * k, dtype=torch.float32))
    return bm3d_block_match(
        luma.contiguous(), margin, k, params.step, params.search_size, params.max_group, threshold, params.strict, exact
    )


def _transforms(params: Bm3dStepParams) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transform, inverse and Kaiser window of a step as float32 CPU tensors, as the filter ops take them."""
    forward, inverse = transform_matrices(params.transform, params.patch_size)
    kaiser = kaiser_window(params.patch_size, params.kaiser_beta)
    return tuple(to_float32_tensor(m, "cpu") for m in (forward, inverse, kaiser))


def _denoise_yuv(
    yuv: torch.Tensor, sigma_rgb: tuple[float, float, float], border: str, exact: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run both BM3D steps on a float32 YUV batch and return the basic and the final estimate."""
    profile = NORMAL_PROFILE
    sigmas = channel_sigmas(sigma_rgb)

    hard = profile.hard
    margin = _margin(hard, border)
    canvas = _pad(yuv, margin).contiguous()
    indices = _match(canvas[:, 0], hard, margin, exact)
    thresholds = [profile.lambda_3d * sigma for sigma in sigmas]
    basic = bm3d_hard_threshold(canvas, indices, *_transforms(hard), *thresholds, exact)
    basic = _crop(basic, margin)

    wiener = profile.wiener
    margin = _margin(wiener, border)
    canvas = _pad(yuv, margin).contiguous()
    basic_canvas = _pad(basic, margin).contiguous()
    indices = _match(basic_canvas[:, 0], wiener, margin, exact)
    variances = [sigma * sigma for sigma in sigmas]
    final = bm3d_wiener(canvas, basic_canvas, indices, *_transforms(wiener), *variances, exact)
    return basic, _crop(final, margin)


def _validate(image: torch.Tensor, sigma: float | tuple[float, float, float], border: str) -> tuple[float, ...]:
    if not isinstance(image, torch.Tensor):
        raise TypeError(f"Image type {type(image)} not supported")
    if image.dtype not in (torch.uint8, torch.float32):
        raise TypeError(f"Image dtype must be uint8 or float32, got {image.dtype}")
    if not ((image.ndim == 3 and image.shape[0] == 3) or (image.ndim == 4 and image.shape[1] == 3)):
        raise ValueError(f"Image must be of shape (3, H, W) or (B, 3, H, W), got {tuple(image.shape)}")
    patch_size = NORMAL_PROFILE.hard.patch_size
    if min(image.shape[-2:]) < patch_size:
        raise ValueError(f"Image height and width must be at least {patch_size}, got {tuple(image.shape[-2:])}")
    # comparisons with NaN are False, so NaN fails this check too
    if image.dtype == torch.float32 and not ((image >= 0) & (image <= 255)).all():
        raise ValueError(
            f"Float32 image values must be in [0, 255], got values in [{image.min().item()}, {image.max().item()}]"
        )
    sigma_rgb = (float(sigma),) * 3 if isinstance(sigma, (int, float)) else tuple(float(s) for s in sigma)
    if len(sigma_rgb) != 3 or not all(s > 0 for s in sigma_rgb):
        raise ValueError(f"Sigma must be positive, as one number or one per RGB channel, got {sigma}")
    if border not in _BORDERS:
        raise ValueError(f"Border must be one of {_BORDERS}, got {border!r}")
    return sigma_rgb


def _denoise(
    image: torch.Tensor, sigma: float | tuple[float, float, float], border: str, deterministic: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate, run C-BM3D and return the basic and the final estimate as float32 RGB of shape (B, 3, H, W)."""
    sigma_rgb = _validate(image, sigma, border)
    batch = (image if image.ndim == 4 else image.unsqueeze(0)).to(torch.float32)
    forward = to_float32_tensor(OPPONENT_MATRIX, image.device)
    inverse = to_float32_tensor(OPPONENT_INVERSE, image.device)
    basic, final = _denoise_yuv(_mix_channels(batch, forward), sigma_rgb, border, deterministic)
    return _mix_channels(basic, inverse), _mix_channels(final, inverse)


def bm3d(
    image: torch.Tensor,
    sigma: float | tuple[float, float, float],
    *,
    border: Literal["clip", "symmetric"] = "clip",
    deterministic: bool = False,
) -> torch.Tensor:
    """Denoise RGB images with C-BM3D.

    The module docstring explains the algorithm, its parameters, which implementation runs, and how the
    result differs from the papers.

    Args:
        image: RGB image of shape (3, H, W) or batch of shape (B, 3, H, W), either uint8 or float32 with
            values in [0, 255]. Height and width must be at least 8.
        sigma: Standard deviation of the additive white Gaussian noise on the [0, 255] scale: one number
            for all channels, or one per RGB channel. Must be positive.
        border: How search windows near the image border are handled. ``"clip"`` clips them to the image.
            ``"symmetric"`` pads the image symmetrically by half the search window, so every window has
            full size, and discards the estimates of the padding.
        deterministic: Whether the CUDA kernels compute bit-identically to the PyTorch reference, which is
            also deterministic. The default runs the faster, not bit-identical variant. Ignored where the
            reference runs.

    Returns:
        The denoised image with the same shape, dtype and device as ``image``. uint8 results are rounded
        half to even and clamped to [0, 255]; float32 results are neither rounded nor clamped.

    Raises:
        TypeError: If ``image`` is not a torch tensor or its dtype is neither uint8 nor float32.
        ValueError: If any of these holds:

            - ``image`` is not of shape (3, H, W) or (B, 3, H, W).
            - Its height or width is below 8.
            - A float32 ``image`` has values outside [0, 255], including NaN.
            - ``sigma`` is not positive or has neither one nor three values.
            - ``border`` is unknown.
    """
    _, final = _denoise(image, sigma, border, deterministic)
    if image.dtype == torch.uint8:
        final = torch.round(final).clamp(0, 255).to(torch.uint8)
    return final if image.ndim == 4 else final.squeeze(0)
