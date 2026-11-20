"""Non-local means denoising for 8-bit RGB images, as numpy arrays or PyTorch tensors.

Non-local means replaces each pixel with a weighted average of the pixels in a surrounding search
window. Each candidate pixel is weighted by how similar the patch around it is to the patch around
the pixel being denoised, so similar structures anywhere nearby reinforce each other while edges
stay sharp.

Call ``non_local_means`` with an RGB image of shape (3, H, W), channels first for numpy arrays too,
either uint8 or float32 with values in [0, 255]. Tensors may also be a batch of shape (B, 3, H, W).
The result has the same type, shape, dtype and device as the input::

    import torch
    from dltoolbox.images.filters.non_local_means import non_local_means

    images = torch.randint(0, 256, (8, 3, 256, 256), dtype=torch.uint8, device="cuda")
    denoised = non_local_means(images, h=(5.0, 10.0))

The filter strength ``h`` is either one float for the whole image or a tuple
``(h_lightness, h_color)`` that sets lightness and color separately. Larger values remove more
noise but also more detail. ``non_local_means`` documents all parameters and their defaults.

Which implementation runs
-------------------------
- CUDA tensors use a Triton port of OpenCV's CUDA ``fastNlMeansDenoisingColored`` when Triton is
  installed. Triton comes with PyTorch's CUDA builds on Linux. The OpenCV packages on PyPI are built
  without CUDA, so the port is what lets GPU tensors be denoised on the GPU, batch included. On an
  RTX 4070 SUPER it took about 23 ms per megapixel, against about 200 ms for OpenCV on the CPU.
  Triton compiles the kernel once per window-size combination, which takes about a second.
- Everything else uses OpenCV's CPU function ``cv2.fastNlMeansDenoisingColored``: numpy arrays,
  CPU tensors, CUDA tensors without Triton, and images too small for the port's mirror padding
  (height or width at most ``search_window_size // 2 + template_window_size // 2``). Tensors are
  copied to the CPU, denoised one image at a time, and copied back. numpy arrays must be a single
  image.

The Triton port and OpenCV agree within a tolerance, not bit-exactly. The section on differences
from OpenCV says by how much and why.

How color images are denoised
-----------------------------
Both implementations convert the image from RGB to Lab, denoise there, and convert back. Lab
separates lightness from color into three channels: L is lightness, a is the green-red axis and b
is the blue-yellow axis. The L channel is denoised with ``h_lightness``, and the a and b channels
together with ``h_color``. Separate strengths let you smooth color noise, which shows up as colored
blotches, more strongly than lightness, where fine detail lives.

Both implementations compute Lab from the RGB values as if they were linear light, skipping the
sRGB gamma curve. For ordinary gamma-encoded 8-bit images, the result is therefore a Lab-like space
rather than true CIELAB. It still separates lightness from color, which is all the denoiser needs.
This document calls it linear Lab.

Lab values use OpenCV's 8-bit encoding: L is scaled from [0, 100] to [0, 255], and 128 is added to
a and b so that all three channels fit into uint8.

Differences from OpenCV and why
-------------------------------
The Triton port follows OpenCV's CUDA kernel, with two deliberate changes to the color conversion:

- It uses linear Lab, like OpenCV's CPU version, and unlike OpenCV's CUDA version, which applies
  the sRGB gamma curve. In OpenCV's names, the CPU version converts with ``COLOR_LBGR2Lab`` (linear
  BGR, OpenCV's channel order) and the CUDA version with ``COLOR_BGR2Lab``. Linear Lab keeps the
  port consistent with the OpenCV fallback: with the gamma curve, the two differed by up to 85
  levels per channel on the 0 to 255 RGB scale.
- It converts with the floating-point Lab formulas instead of reproducing OpenCV's 8-bit
  conversions, which use integer arithmetic and lookup tables, bit-exactly. An exact port needs
  several lookup tables and emulation of OpenCV's float32 rounding. Even then, results would not
  be identical, because OpenCV's CPU denoiser also computes its weights in integer arithmetic,
  which the port does not replicate.

As a result, the port's output differs from OpenCV's by 0 to 3 levels per RGB channel on over 99%
of pixels, and by up to about 10 levels in bright regions. Bright regions differ most because, in
linear Lab, one step of the 8-bit L channel spans 2 to 3 RGB levels near white, so small rounding
differences grow there. ``tests/test_non_local_means.py`` defines the accepted tolerances and how
they were calibrated.

References
----------
- Algorithm (Buades, Coll and Morel): https://doi.org/10.5201/ipol.2011.bcm_nlm
- OpenCV denoising API: https://docs.opencv.org/4.13.0/d1/d79/group__photo__denoise.html
- OpenCV CUDA version, which the Triton port follows:
  https://github.com/opencv/opencv/blob/5.x/modules/photo/src/denoising.cuda.cpp and
  https://github.com/opencv/opencv/blob/5.x/modules/photo/src/cuda/nlm.cu
- OpenCV CPU version: https://github.com/opencv/opencv/blob/5.x/modules/photo/src/denoising.cpp
- OpenCV fixed-point Lab conversions (``RGB2Lab_b``, ``Lab2RGBinteger``):
  https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/color_lab.cpp
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # no Triton, e.g. on Windows, macOS or CPU-only PyTorch; tensors then go through OpenCV
    triton = None


# RGB (D65) <-> XYZ constants as used by OpenCV's cvtColor
_RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
_XYZ_TO_RGB = ((3.240479, -1.53715, -0.498535), (-0.969256, 1.875991, 0.041556), (0.055648, -0.204043, 1.057311))
_WHITE_D65 = (0.950456, 1.0, 1.088754)
# the conversion matrices with the white point folded in, so they map to and from XYZ / white
_RGB_TO_XYZ_NORMALIZED = tuple(tuple(c / w for c in row) for row, w in zip(_RGB_TO_XYZ, _WHITE_D65))
_XYZ_NORMALIZED_TO_RGB = tuple(tuple(c * w for c, w in zip(row, _WHITE_D65)) for row in _XYZ_TO_RGB)

# Lab's f(t): t^(1/3) above _LAB_THRESHOLD, _LAB_SLOPE * t + _LAB_OFFSET below
_LAB_THRESHOLD = 0.008856
_LAB_SLOPE = 7.787
_LAB_OFFSET = 16.0 / 116.0
_LAB_KAPPA = 903.3
# the same threshold for the inverse conversion, expressed in L and in f(t)
_LAB_L_THRESHOLD = _LAB_THRESHOLD * _LAB_KAPPA
_LAB_F_THRESHOLD = _LAB_SLOPE * _LAB_THRESHOLD + _LAB_OFFSET

# OpenCV's 8-bit Lab encoding: L is scaled from [0, 100] to [0, 255], and a and b are shifted by 128
_LAB_L_SCALE_8BIT = 255.0 / 100.0
_LAB_AB_OFFSET_8BIT = 128.0


def _rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB in [0, 255] of shape (B, 3, H, W) to 8-bit Lab like OpenCV's ``COLOR_LRGB2Lab``.

    The RGB values are treated as linear, without sRGB gamma. The Lab values use OpenCV's 8-bit
    encoding and are returned rounded, as integer-valued float32.
    """
    rgb_to_xyz = torch.tensor(_RGB_TO_XYZ_NORMALIZED, device=rgb.device)
    xyz = torch.einsum("ij,bjhw->bihw", rgb_to_xyz, rgb.float() / 255.0)
    f = torch.where(xyz > _LAB_THRESHOLD, xyz ** (1.0 / 3.0), _LAB_SLOPE * xyz + _LAB_OFFSET)
    del xyz

    fx, fy, fz = f.unbind(dim=1)
    # channel by channel into the output to keep memory low
    lab = torch.empty_like(f)
    lab[:, 0] = (116.0 * fy - 16.0) * _LAB_L_SCALE_8BIT
    lab[:, 1] = 500.0 * (fx - fy) + _LAB_AB_OFFSET_8BIT
    lab[:, 2] = 200.0 * (fy - fz) + _LAB_AB_OFFSET_8BIT
    return lab.round_().clamp_(0, 255)


def _lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert 8-bit Lab of shape (B, 3, H, W) to uint8 RGB like OpenCV's ``COLOR_Lab2LRGB``.

    The Lab values are integer-valued float32 in OpenCV's 8-bit encoding. The RGB values are linear,
    without sRGB gamma, and truncated to uint8 as OpenCV does.
    """
    l = lab[:, 0] / _LAB_L_SCALE_8BIT  # noqa: E741
    a = lab[:, 1] - _LAB_AB_OFFSET_8BIT
    b = lab[:, 2] - _LAB_AB_OFFSET_8BIT

    is_linear = l <= _LAB_L_THRESHOLD
    fy = torch.where(is_linear, _LAB_SLOPE * (l / _LAB_KAPPA) + _LAB_OFFSET, (l + 16.0) / 116.0)
    y = torch.where(is_linear, l / _LAB_KAPPA, fy**3)

    fxz = torch.stack((a / 500.0 + fy, fy - b / 200.0), dim=1)
    xz = torch.where(fxz <= _LAB_F_THRESHOLD, (fxz - _LAB_OFFSET) / _LAB_SLOPE, fxz**3)
    del l, a, b, fy, fxz
    xyz = torch.stack((xz[:, 0], y, xz[:, 1]), dim=1)
    del xz, y

    rgb = torch.einsum("ij,bjhw->bihw", torch.tensor(_XYZ_NORMALIZED_TO_RGB, device=lab.device), xyz)
    return rgb.clamp_(0, 1).mul_(255.0).floor_().to(torch.uint8)


# the kernel's tl.constexpr annotations need Triton when the function is defined
if triton is not None:
    # one pixel per GPU thread; larger tiles per thread measured about half as fast
    _TILE_H = 4
    _TILE_W = 32
    _NUM_WARPS = 4

    @triton.jit
    def _nlm_lab_kernel(
        packed_ptr,
        out_ptr,
        height,
        width,
        padded_width,
        padded_plane_size,
        minus_h2_inv_l,
        minus_h2_inv_ab,
        SEARCH_RADIUS: tl.constexpr,
        BLOCK_RADIUS: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_W: tl.constexpr,
    ):
        """Fused Triton kernel for the non-local means core on CUDA tensors.

        Each GPU thread denoises one pixel: it loops over all search-window offsets and keeps the
        running sums in registers, instead of writing full-image buffers per offset. The Lab channels
        are whole numbers in [0, 255], so they are packed into one int32 per pixel (L in bits 0-7, a in
        8-15, b in 16-23). One load then fetches all three channels, and patch distances are summed
        exactly in integer arithmetic.
        """
        batch = tl.program_id(2).to(tl.int64)
        ys = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)[:, None]
        xs = tl.program_id(0) * TILE_W + tl.arange(0, TILE_W)[None, :]
        mask = (ys < height) & (xs < width)

        border: tl.constexpr = SEARCH_RADIUS + BLOCK_RADIUS
        patch_area: tl.constexpr = (2 * BLOCK_RADIUS + 1) * (2 * BLOCK_RADIUS + 1)
        packed = packed_ptr + batch * padded_plane_size
        # position of each output pixel in the padded image
        center = (ys + border) * padded_width + (xs + border)

        value_l = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
        value_a = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
        value_b = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
        weight_l = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
        weight_ab = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)

        for offset_y in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
            for offset_x in range(-SEARCH_RADIUS, SEARCH_RADIUS + 1):
                neighbor = center + offset_y * padded_width + offset_x
                dist_l = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
                dist_ab = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
                for patch_y in tl.static_range(-BLOCK_RADIUS, BLOCK_RADIUS + 1):
                    for patch_x in tl.static_range(-BLOCK_RADIUS, BLOCK_RADIUS + 1):
                        shift = patch_y * padded_width + patch_x
                        p = tl.load(packed + center + shift, mask=mask, other=0)
                        q = tl.load(packed + neighbor + shift, mask=mask, other=0)
                        diff_l = (p & 255) - (q & 255)
                        diff_a = ((p >> 8) & 255) - ((q >> 8) & 255)
                        diff_b = (p >> 16) - (q >> 16)
                        dist_l += diff_l * diff_l
                        dist_ab += diff_a * diff_a + diff_b * diff_b
                        if patch_y == 0 and patch_x == 0:
                            neighbor_value = q
                # -1 / (h^2 * cn) is folded into minus_h2_inv_l and minus_h2_inv_ab
                w_l = tl.exp(dist_l.to(tl.float32) / patch_area * minus_h2_inv_l)
                w_ab = tl.exp(dist_ab.to(tl.float32) / patch_area * minus_h2_inv_ab)
                weight_l += w_l
                weight_ab += w_ab
                value_l += w_l * (neighbor_value & 255).to(tl.float32)
                value_a += w_ab * ((neighbor_value >> 8) & 255).to(tl.float32)
                value_b += w_ab * (neighbor_value >> 16).to(tl.float32)

        plane_size = height * width
        out = out_ptr + batch * 3 * plane_size + ys * width + xs
        # rint rounds half to even like torch.round
        tl.store(out, tl.clamp(libdevice.rint(value_l / weight_l), 0.0, 255.0), mask=mask)
        tl.store(out + plane_size, tl.clamp(libdevice.rint(value_a / weight_ab), 0.0, 255.0), mask=mask)
        tl.store(out + 2 * plane_size, tl.clamp(libdevice.rint(value_b / weight_ab), 0.0, 255.0), mask=mask)

    def nlm_lab_triton(
        lab: torch.Tensor, *, h_lightness: float, h_color: float, template_window_size: int, search_window_size: int
    ) -> torch.Tensor:
        """Fast non-local means of 8-bit Lab of shape (B, 3, H, W) on a CUDA device.

        Args:
            lab: Integer-valued float32 Lab in [0, 255] on a CUDA device. Height and width must exceed
                ``search_window_size // 2 + template_window_size // 2``.

        Returns:
            The denoised Lab as integer-valued float32 in [0, 255], contiguous, on the same device.
        """
        n, _, height, width = lab.shape
        search_radius = search_window_size // 2
        block_radius = template_window_size // 2
        border = search_radius + block_radius

        # OpenCV's BORDER_DEFAULT is BORDER_REFLECT_101, which is torch's "reflect"
        padded = F.pad(lab, (border, border, border, border), mode="reflect").to(torch.int32)
        packed = (padded[:, 0] | (padded[:, 1] << 8) | (padded[:, 2] << 16)).contiguous()
        del padded
        out = torch.empty((n, 3, height, width), dtype=torch.float32, device=lab.device)

        grid = (triton.cdiv(width, _TILE_W), triton.cdiv(height, _TILE_H), n)
        _nlm_lab_kernel[grid](
            packed,
            out,
            height,
            width,
            packed.shape[-1],
            packed.shape[-2] * packed.shape[-1],
            -1.0 / (h_lightness * h_lightness),
            -1.0 / (h_color * h_color * 2),
            SEARCH_RADIUS=search_radius,
            BLOCK_RADIUS=block_radius,
            TILE_H=_TILE_H,
            TILE_W=_TILE_W,
            num_warps=_NUM_WARPS,
        )
        return out

else:
    nlm_lab_triton = None


def _nlm_opencv(
    image: np.ndarray, *, h_lightness: float, h_color: float, template_window_size: int, search_window_size: int
) -> np.ndarray:
    """Denoise one uint8 RGB image of shape (3, H, W) with OpenCV's CPU ``fastNlMeansDenoisingColored``."""
    src = np.ascontiguousarray(image[::-1].transpose(1, 2, 0))  # (3, H, W) RGB -> (H, W, 3) BGR
    dst = cv2.fastNlMeansDenoisingColored(
        src, h=h_lightness, hColor=h_color, templateWindowSize=template_window_size, searchWindowSize=search_window_size
    )
    return np.ascontiguousarray(dst[:, :, ::-1].transpose(2, 0, 1))  # (H, W, 3) BGR -> (3, H, W) RGB


def non_local_means(
    image: np.ndarray | torch.Tensor,
    *,
    h: float | tuple[float, float] = 3.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray | torch.Tensor:
    """Denoise 8-bit RGB images with non-local means, as OpenCV's ``fastNlMeansDenoisingColored`` does.

    CUDA tensors are denoised by a Triton port of it when Triton is installed, and everything else by
    OpenCV on the CPU. The two agree within a tolerance, not bit-exactly. The module docstring explains
    when each runs, the algorithm, the color handling and the differences.

    Args:
        image: RGB image of shape (3, H, W), either uint8 or float32 with values in [0, 255]. Tensors
            may also be a batch of shape (B, 3, H, W); numpy arrays must be a single image. Float32
            results are rounded to whole numbers like uint8 results, and OpenCV rounds float32 input
            to whole numbers first.
        h: Filter strength on the same scale as OpenCV's ``h`` and ``hColor``: one number for both
            lightness (L) and color (ab), or a tuple ``(h_lightness, h_color)``. Must be positive.
            Bigger values remove more noise but also more detail. For color, OpenCV suggests 10 as
            enough for most images.
        template_window_size: Size in pixels of the patch used to compute weights. Must be odd and
            positive.
        search_window_size: Size in pixels of the window used to compute the weighted average for a
            given pixel. Must be odd and positive. Denoising time grows linearly with its area.

    Returns:
        The denoised image with the same type, shape, dtype and device as ``image``.

    Raises:
        TypeError: If ``image`` is neither a numpy array nor a torch tensor, or its dtype is neither
            uint8 nor float32.
        ValueError: If any of these holds:

            - ``image`` is not of shape (3, H, W), or (B, 3, H, W) for tensors.
            - A float32 ``image`` has values outside [0, 255], including NaN.
            - ``h`` is not positive.
            - A window size is not odd and positive.
    """
    if isinstance(image, torch.Tensor):
        is_float32 = image.dtype == torch.float32
        is_valid_dtype = is_float32 or image.dtype == torch.uint8
        is_valid_shape = (image.ndim == 3 and image.shape[0] == 3) or (image.ndim == 4 and image.shape[1] == 3)
        expected_shape = "(3, H, W) or (B, 3, H, W)"
    elif isinstance(image, np.ndarray):
        is_float32 = image.dtype == np.float32
        is_valid_dtype = is_float32 or image.dtype == np.uint8
        is_valid_shape = image.ndim == 3 and image.shape[0] == 3
        expected_shape = "(3, H, W)"
    else:
        raise TypeError(f"Image type {type(image)} not supported")

    if not is_valid_dtype:
        raise TypeError(f"Image dtype must be uint8 or float32, got {image.dtype}")
    if not is_valid_shape:
        raise ValueError(f"Image must be of shape {expected_shape}, got {tuple(image.shape)}")
    # comparisons with NaN are False, so NaN fails this check too
    if is_float32 and not ((image >= 0) & (image <= 255)).all():
        raise ValueError(
            f"Float32 image values must be in [0, 255], got values in [{image.min().item()}, {image.max().item()}]"
        )

    h_lightness, h_color = (float(h), float(h)) if isinstance(h, (int, float)) else (float(h[0]), float(h[1]))
    if h_lightness <= 0 or h_color <= 0:
        raise ValueError(f"Filter strength h must be positive, got {h}")
    for name, size in (("template_window_size", template_window_size), ("search_window_size", search_window_size)):
        if size < 1 or size % 2 == 0:
            raise ValueError(f"{name} must be odd and positive, got {size}")

    kwargs = dict(
        h_lightness=h_lightness,
        h_color=h_color,
        template_window_size=template_window_size,
        search_window_size=search_window_size,
    )
    if isinstance(image, np.ndarray):
        # OpenCV needs uint8, so float32 input is rounded to whole numbers first
        src = np.rint(image).astype(np.uint8) if is_float32 else image
        return _nlm_opencv(src, **kwargs).astype(image.dtype)

    batch = image if image.ndim == 4 else image.unsqueeze(0)
    # the Triton port mirrors the image by this many pixels, which needs a larger image
    border = search_window_size // 2 + template_window_size // 2
    if image.is_cuda and nlm_lab_triton is not None and min(image.shape[-2:]) > border:
        dst = _lab_to_rgb(nlm_lab_triton(_rgb_to_lab(batch), **kwargs)).to(image.dtype)
    else:
        cpu_batch = batch.detach().cpu()
        if cpu_batch.is_floating_point():
            cpu_batch = cpu_batch.round()
        denoised = [_nlm_opencv(single, **kwargs) for single in cpu_batch.to(torch.uint8).numpy()]
        dst = torch.from_numpy(np.stack(denoised)).to(device=image.device, dtype=image.dtype)
    return dst if image.ndim == 4 else dst.squeeze(0)
