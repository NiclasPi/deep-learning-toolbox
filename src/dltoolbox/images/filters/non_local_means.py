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
- CUDA tensors use a Triton port of OpenCV's CPU ``fastNlMeansDenoisingColored`` when Triton is
  installed. Triton comes with PyTorch's CUDA builds on Linux. The OpenCV packages on PyPI are built
  without CUDA, so the port is what lets GPU tensors be denoised on the GPU, batch included. Triton
  compiles the kernel once per window-size combination, which takes about a second.
- Everything else uses OpenCV's CPU function ``cv2.fastNlMeansDenoisingColored``: numpy arrays,
  CPU tensors, CUDA tensors without Triton, and images too small for the port's mirror padding
  (height or width at most ``search_window_size // 2 + template_window_size // 2``). Tensors are
  copied to the CPU, denoised one image at a time, and copied back. numpy arrays must be a single
  image.

Both give the same result, so it does not depend on where an image is denoised. The section on how
the Triton port matches OpenCV explains how.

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
a and b so that all three channels fit into uint8. Float32 input is rounded to whole numbers first,
because OpenCV converts only 8-bit integers.

How the Triton port matches OpenCV
----------------------------------
OpenCV's CPU version computes everything after reading the image in integer arithmetic, and the
Triton port reproduces each step:

- The Lab conversions are ports of OpenCV's 8-bit ``COLOR_LBGR2Lab`` and ``COLOR_Lab2LBGR``, in
  ``dltoolbox.images._conversions``. ``COLOR_LBGR2Lab`` means linear BGR to Lab in OpenCV's names.
- Each patch distance is a sum of squared differences in whole numbers. It is averaged by shifting it
  right by the next power of two of the patch area, not by dividing by the area.
- Weights come from OpenCV's table of rounded, fixed-point values of ``exp(-distance / (h^2 * cn))``,
  where ``cn`` is 1 for L and 2 for a and b. Weights below 0.001 of the largest weight are 0.
- The weighted sums are divided by the sum of the weights, rounding half up.

The port follows OpenCV's CPU version, not its CUDA version, because the CPU version is what runs
for every other input. OpenCV's CUDA version applies the sRGB gamma curve before converting to Lab
(``COLOR_BGR2Lab``) and computes its weights in floating point, so its results differ from the CPU
version's: by up to 85 levels per channel on the 0 to 255 RGB scale from the gamma curve alone.

``tests/image/test_conversions.py`` and ``tests/image/test_non_local_means.py`` compare the port with
OpenCV.

References
----------
- Algorithm (Buades, Coll and Morel): https://doi.org/10.5201/ipol.2011.bcm_nlm
- OpenCV denoising API: https://docs.opencv.org/4.13.0/d1/d79/group__photo__denoise.html
- OpenCV CPU version, which the Triton port reproduces:
  https://github.com/opencv/opencv/blob/5.x/modules/photo/src/denoising.cpp and
  https://github.com/opencv/opencv/blob/5.x/modules/photo/src/fast_nlmeans_denoising_invoker.hpp
- OpenCV CUDA version: https://github.com/opencv/opencv/blob/5.x/modules/photo/src/denoising.cuda.cpp
  and https://github.com/opencv/opencv/blob/5.x/modules/photo/src/cuda/nlm.cu
- OpenCV fixed-point Lab conversions (``RGB2Lab_b``, ``Lab2RGBinteger``):
  https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/color_lab.cpp
"""

import functools
import math

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from dltoolbox.images._conversions import lab_to_rgb, rgb_to_lab

try:
    import triton
    import triton.language as tl
except ImportError:  # no Triton, e.g. on Windows, macOS or CPU-only PyTorch; tensors then go through OpenCV
    triton = None


def _average_shift(template_window_size: int) -> int:
    """OpenCV averages a patch distance by shifting it right by this, the next power of two of the patch area."""
    return (template_window_size * template_window_size - 1).bit_length()


@functools.lru_cache(maxsize=16)
def _opencv_weight_table(h: float, channels: int, template_window_size: int, search_window_size: int) -> torch.Tensor:
    """OpenCV's ``almost_dist2weight`` table of its CPU ``fastNlMeansDenoising``, as int32 on the CPU.

    OpenCV looks each weight up by the patch distance shifted right by ``_average_shift``. Entry ``i``
    is ``round(fpm * exp(-i * 2^shift / patch_area / (h^2 * channels)))``, or 0 below ``0.001 * fpm``.
    The fixed-point multiplier ``fpm`` keeps the weighted sums of a search window within int32.
    """
    multiplier = (1 << _average_shift(template_window_size)) / (template_window_size * template_window_size)
    fixed_point_mult = (2**31 - 1) // (search_window_size * search_window_size * 255)
    # OpenCV stores h as float, so h^2 * channels is computed in float32
    h2 = float(np.float32(h) * np.float32(h) * np.float32(channels))
    size = int(255 * 255 * channels / multiplier + 1)
    weights = [round(fixed_point_mult * math.exp(-(i * multiplier) / h2)) for i in range(size)]
    return torch.tensor([w if w >= 0.001 * fixed_point_mult else 0 for w in weights], dtype=torch.int32)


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
        weights_l_ptr,
        weights_ab_ptr,
        SEARCH_RADIUS: tl.constexpr,
        BLOCK_RADIUS: tl.constexpr,
        AVERAGE_SHIFT: tl.constexpr,
        TILE_H: tl.constexpr,
        TILE_W: tl.constexpr,
    ):
        """Fused Triton kernel for the non-local means core on CUDA tensors.

        Each GPU thread denoises one pixel: it loops over all search-window offsets and keeps the
        running sums in registers, instead of writing full-image buffers per offset. The Lab channels
        are whole numbers in [0, 255], so they are packed into one int32 per pixel (L in bits 0-7, a in
        8-15, b in 16-23). One load then fetches all three channels. Everything after that is integer
        arithmetic like OpenCV's CPU version: weights come from ``_opencv_weight_table``, and the
        weighted sums are divided rounding half up.
        """
        batch = tl.program_id(2).to(tl.int64)
        ys = tl.program_id(1) * TILE_H + tl.arange(0, TILE_H)[:, None]
        xs = tl.program_id(0) * TILE_W + tl.arange(0, TILE_W)[None, :]
        mask = (ys < height) & (xs < width)

        border: tl.constexpr = SEARCH_RADIUS + BLOCK_RADIUS
        packed = packed_ptr + batch * padded_plane_size
        # position of each output pixel in the padded image
        center = (ys + border) * padded_width + (xs + border)

        value_l = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
        value_a = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
        value_b = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
        weight_l = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)
        weight_ab = tl.zeros((TILE_H, TILE_W), dtype=tl.int32)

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
                w_l = tl.load(weights_l_ptr + (dist_l >> AVERAGE_SHIFT))
                w_ab = tl.load(weights_ab_ptr + (dist_ab >> AVERAGE_SHIFT))
                weight_l += w_l
                weight_ab += w_ab
                value_l += w_l * (neighbor_value & 255)
                value_a += w_ab * ((neighbor_value >> 8) & 255)
                value_b += w_ab * (neighbor_value >> 16)

        plane_size = height * width
        out = out_ptr + batch * 3 * plane_size + ys * width + xs
        # the weighted mean of values in [0, 255] stays in [0, 255]; int64 avoids overflow when rounding
        tl.store(out, ((value_l.to(tl.int64) + weight_l // 2) // weight_l).to(tl.float32), mask=mask)
        tl.store(out + plane_size, ((value_a.to(tl.int64) + weight_ab // 2) // weight_ab).to(tl.float32), mask=mask)
        tl.store(out + 2 * plane_size, ((value_b.to(tl.int64) + weight_ab // 2) // weight_ab).to(tl.float32), mask=mask)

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
        # L is one channel, a and b are denoised together as two
        weights_l = _opencv_weight_table(h_lightness, 1, template_window_size, search_window_size).to(lab.device)
        weights_ab = _opencv_weight_table(h_color, 2, template_window_size, search_window_size).to(lab.device)

        grid = (triton.cdiv(width, _TILE_W), triton.cdiv(height, _TILE_H), n)
        _nlm_lab_kernel[grid](
            packed,
            out,
            height,
            width,
            packed.shape[-1],
            packed.shape[-2] * packed.shape[-1],
            weights_l,
            weights_ab,
            SEARCH_RADIUS=search_radius,
            BLOCK_RADIUS=block_radius,
            AVERAGE_SHIFT=_average_shift(template_window_size),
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
    OpenCV on the CPU. Both give the same result. The module docstring explains when each runs, the
    algorithm, the color handling and how the port matches OpenCV.

    Args:
        image: RGB image of shape (3, H, W), either uint8 or float32 with values in [0, 255]. Tensors
            may also be a batch of shape (B, 3, H, W); numpy arrays must be a single image. Float32
            input is rounded to whole numbers first, so its result is whole numbers as float32.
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
        dst = lab_to_rgb(nlm_lab_triton(rgb_to_lab(batch), **kwargs)).to(image.dtype)
    else:
        cpu_batch = batch.detach().cpu()
        if cpu_batch.is_floating_point():
            cpu_batch = cpu_batch.round()
        denoised = [_nlm_opencv(single, **kwargs) for single in cpu_batch.to(torch.uint8).numpy()]
        dst = torch.from_numpy(np.stack(denoised)).to(device=image.device, dtype=image.dtype)
    return dst if image.ndim == 4 else dst.squeeze(0)
