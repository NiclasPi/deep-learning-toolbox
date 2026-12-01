"""Linear RGB to and from 8-bit Lab in PyTorch, bit-exactly like OpenCV's ``cvtColor``.

Lab is the CIE 1976 L*a*b* color space (CIELAB): ``L`` is lightness from 0 (black) to 100 (white),
``a`` runs from green (negative) to red (positive), and ``b`` from blue (negative) to yellow (positive).

OpenCV converts 8-bit images to and from Lab with integer arithmetic and lookup tables
(``RGB2Lab_b`` and ``Lab2RGBinteger`` in
https://github.com/opencv/opencv/blob/5.x/modules/imgproc/src/color_lab.cpp). The functions here port
that arithmetic, so their results equal ``cv2.cvtColor`` for every 8-bit input, on CPU and CUDA. The
lookup tables are built in float32, like OpenCV's software floats.
"""

import numpy as np
import torch

from dltoolbox.images.conversions._utils import check_8bit, check_rgb_shape

# RGB (D65) <-> XYZ constants as used by OpenCV's cvtColor
_RGB_TO_XYZ = ((0.412453, 0.357580, 0.180423), (0.212671, 0.715160, 0.072169), (0.019334, 0.119193, 0.950227))
_XYZ_TO_RGB = ((3.240479, -1.53715, -0.498535), (-0.969256, 1.875991, 0.041556), (0.055648, -0.204043, 1.057311))
_WHITE_D65 = (0.950456, 1.0, 1.088754)

# fixed-point shifts of OpenCV's 8-bit Lab conversions
_LAB_SHIFT = 12
_GAMMA_SHIFT = 3
_LAB_SHIFT2 = _LAB_SHIFT + _GAMMA_SHIFT
_BASE_SHIFT = 14
_INV_GAMMA_SHIFT = 12
_MIN_AB_VALUE = -8145

# the conversion matrices with the white point folded in, in fixed point; Python's round() rounds half
# to even like OpenCV's cvRound
_RGB_TO_XYZ_FIXED = tuple(
    tuple(round((1 << _LAB_SHIFT) * c / w) for c in row) for row, w in zip(_RGB_TO_XYZ, _WHITE_D65)
)
_XYZ_TO_RGB_FIXED = tuple(
    tuple(round((1 << _LAB_SHIFT) * c * w) for c, w in zip(row, _WHITE_D65)) for row in _XYZ_TO_RGB
)


def _build_cbrt_table() -> torch.Tensor:
    """OpenCV's ``LabCbrtTab_b``: the Lab ``f(t)`` scaled by ``2^lab_shift2``, computed in float32."""
    t = np.arange(256 * 3 // 2 * (1 << _GAMMA_SHIFT), dtype=np.float32) * np.float32(1 / (255 * (1 << _GAMMA_SHIFT)))
    # correctly rounded float32 cube root, independent of the platform's cbrtf
    cbrt = np.cbrt(t.astype(np.float64)).astype(np.float32)
    f = np.where(t < np.float32(216 / 24389), t * np.float32(841 / 108) + np.float32(16 / 116), cbrt)
    table = np.rint(np.float32(1 << _LAB_SHIFT2) * f.astype(np.float32)).astype(np.int32)
    # OpenCV's software-float cbrt rounds this near-tie (exact value 17745.4992) down, unlike correct rounding
    table[324] = 17745
    return torch.from_numpy(table)


def _build_l_to_y_table() -> torch.Tensor:
    """OpenCV's ``LabToYF_b``: Y and ``f(Y)`` scaled by ``2^base_shift`` for each 8-bit L, computed in float32."""
    base = 1 << _BASE_SHIFT
    table = np.empty((256, 2), dtype=np.int32)
    for i in range(256):
        if i <= 20:
            y = np.float32(i * base * 20 * 9) / np.float32(17 * 29 * 29 * 29)
            fy = np.float32(base) * (np.float32(16) / np.float32(116) + np.float32(i * 5) / np.float32(3 * 17 * 29))
        else:
            fy = np.float32(i * 100 * base) / np.float32(255 * 116) + np.float32(16 * base) / np.float32(116)
            y = fy * fy * fy / np.float32(base * base)
        table[i] = np.rint(y), np.rint(fy)
    return torch.from_numpy(table)


def _build_ab_to_xz_table() -> torch.Tensor:
    """OpenCV's ``abToXZ_b``: the inverse Lab ``f`` in ``2^base_shift`` fixed point, offset by ``minABvalue``."""
    base = 1 << _BASE_SHIFT
    f = np.arange(_MIN_AB_VALUE, base * 9 // 4 + _MIN_AB_VALUE, dtype=np.int64)
    # C integer division truncates toward zero
    linear = np.fix(f * 108 / 841).astype(np.int64) - base * 16 // 116 * 108 // 841
    cubic = f * f // base * f // base
    return torch.from_numpy(np.where(f <= 3390, linear, cubic).astype(np.int32))


_CBRT_TABLE = _build_cbrt_table()
_L_TO_Y_TABLE = _build_l_to_y_table()
_AB_TO_XZ_TABLE = _build_ab_to_xz_table()


def _descale(x: torch.Tensor, shift: int) -> torch.Tensor:
    """OpenCV's ``CV_DESCALE``: divide by ``2^shift``, rounding half up."""
    return (x + (1 << (shift - 1))) >> shift


def _check_input(x: torch.Tensor) -> None:
    """Check that ``x`` is an 8-bit tensor of shape (3, H, W) or (B, 3, H, W)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"Expected a torch tensor, got {type(x).__name__}")
    check_rgb_shape(x, channel_dim=-3, num_dims={3, 4})
    check_8bit(x)


def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    """Convert RGB to 8-bit Lab like OpenCV's ``COLOR_LRGB2Lab``.

    The result equals OpenCV's for uint8 input. The RGB values are treated as linear, without sRGB
    gamma. Float input is rounded to whole numbers first, as OpenCV's 8-bit conversion takes integers.

    Args:
        rgb: RGB of shape (3, H, W) or (B, 3, H, W), either uint8 or float32 with values in [0, 255].

    Returns:
        Lab of the same shape and device in OpenCV's 8-bit encoding (L * 255 / 100, a + 128 and
        b + 128), as integer-valued float32 in [0, 255].

    Raises:
        TypeError: If ``rgb`` is not a torch tensor, or its dtype is neither uint8 nor float32.
        ValueError: If ``rgb`` is not of shape (3, H, W) or (B, 3, H, W), or a float32 ``rgb`` has
            values outside [0, 255], including NaN.
    """
    _check_input(rgb)
    if rgb.is_floating_point():
        rgb = rgb.round()

    cbrt_table = _CBRT_TABLE.to(rgb.device)
    r, g, b = (rgb.to(torch.int32) << _GAMMA_SHIFT).unbind(dim=-3)
    fx, fy, fz = (cbrt_table[_descale(c0 * r + c1 * g + c2 * b, _LAB_SHIFT)] for c0, c1, c2 in _RGB_TO_XYZ_FIXED)
    del r, g, b

    l_scale = (116 * 255 + 50) // 100
    l_shift = -((16 * 255 * (1 << _LAB_SHIFT2) + 50) // 100)
    ab_shift = 128 * (1 << _LAB_SHIFT2)
    # channel by channel into the output to keep memory low
    lab = torch.empty(rgb.shape, dtype=torch.float32, device=rgb.device)
    lab[..., 0, :, :] = _descale(l_scale * fy + l_shift, _LAB_SHIFT2)
    lab[..., 1, :, :] = _descale(500 * (fx - fy) + ab_shift, _LAB_SHIFT2)
    lab[..., 2, :, :] = _descale(200 * (fy - fz) + ab_shift, _LAB_SHIFT2)
    return lab.clamp_(0, 255)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    """Convert 8-bit Lab to uint8 RGB like OpenCV's ``COLOR_Lab2LRGB``.

    The result equals OpenCV's for uint8 input. The RGB values are linear, without sRGB gamma. Float
    input is rounded to whole numbers first, as OpenCV's 8-bit conversion takes integers.

    Args:
        lab: Lab of shape (3, H, W) or (B, 3, H, W) in OpenCV's 8-bit encoding (L * 255 / 100, a + 128
            and b + 128), either uint8 or float32 with values in [0, 255].

    Returns:
        RGB of the same shape and device as uint8.

    Raises:
        TypeError: If ``lab`` is not a torch tensor, or its dtype is neither uint8 nor float32.
        ValueError: If ``lab`` is not of shape (3, H, W) or (B, 3, H, W), or a float32 ``lab`` has
            values outside [0, 255], including NaN.
    """
    _check_input(lab)
    if lab.is_floating_point():
        lab = lab.round()

    l_to_y_table = _L_TO_Y_TABLE.to(lab.device)
    ab_to_xz_table = _AB_TO_XZ_TABLE.to(lab.device)
    base = 1 << _BASE_SHIFT

    l, a, b = lab.to(torch.int32).unbind(dim=-3)  # noqa: E741
    y, fy = l_to_y_table[l].unbind(dim=-1)
    # OpenCV's integer approximations of a * BASE / 500 and b * BASE / 200, without the +128 offsets
    a_div = ((5 * a * 53687 + (1 << 7)) >> 13) - 128 * base // 500
    b_div = ((b * 41943 + (1 << 4)) >> 9) - 128 * base // 200 + 1
    del l, a, b
    x = ab_to_xz_table[fy + a_div - _MIN_AB_VALUE]
    z = ab_to_xz_table[fy - b_div - _MIN_AB_VALUE]
    del a_div, b_div

    shift = _LAB_SHIFT + _BASE_SHIFT - _INV_GAMMA_SHIFT
    max_rgb = (1 << _INV_GAMMA_SHIFT) - 1
    # channel by channel into the output to keep memory low
    rgb = torch.empty(lab.shape, dtype=torch.uint8, device=lab.device)
    for i, (c0, c1, c2) in enumerate(_XYZ_TO_RGB_FIXED):
        channel = _descale(c0 * x + c1 * y + c2 * z, shift).clamp_(0, max_rgb)
        rgb[..., i, :, :] = (channel * 255) >> _INV_GAMMA_SHIFT
    return rgb
