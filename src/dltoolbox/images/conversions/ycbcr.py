"""YCbCr color conversions in NumPy and PyTorch."""

from typing import overload

import numpy as np
import torch

from dltoolbox.images.conversions._utils import check_rgb_shape
from dltoolbox.utils import _get_backend

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
"""BT.601 luma weights of R, G and B."""
_CB_SCALE = 0.5 / (1.0 - 0.114)
_CR_SCALE = 0.5 / (1.0 - 0.299)
"""BT.601 scales of `B - Y` and `R - Y` to Cb and Cr."""


def _luma_np(x: np.ndarray) -> np.ndarray:
    return (x @ _LUMA_WEIGHTS).astype(np.float32)


def _luma_pt(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32) @ torch.from_numpy(_LUMA_WEIGHTS).to(x.device)


@overload
def luma(x: np.ndarray) -> np.ndarray: ...


@overload
def luma(x: torch.Tensor) -> torch.Tensor: ...


def luma(x: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Compute the BT.601 luma ``0.299 R + 0.587 G + 0.114 B`` of an RGB image.

    Args:
        x: The RGB input of shape (..., 3), in any value range. The result is in the same range.

    Returns:
        The float32 luma of shape (...), as the same type as ``x``.

    Raises:
        TypeError: If ``x`` is neither a numpy array nor a torch tensor.
        ValueError: If the last dimension of ``x`` is not 3.
    """
    backend = _get_backend(x)
    check_rgb_shape(x, channel_dim=-1)
    return _luma_pt(x) if backend == "torch" else _luma_np(x)


def _rgb_to_ycbcr_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _luma_np(x)  # float32 regardless of input dtype
    cb = ((x[..., 2] - y) * _CB_SCALE).astype(np.float32)
    cr = ((x[..., 0] - y) * _CR_SCALE).astype(np.float32)
    return y, cb, cr


def _ycbcr_to_rgb_np(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    r = y + cr / _CR_SCALE
    b = y + cb / _CB_SCALE
    g = (y - _LUMA_WEIGHTS[0] * r - _LUMA_WEIGHTS[2] * b) / _LUMA_WEIGHTS[1]
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def _rgb_to_ycbcr_pt(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.to(torch.float32)
    y = _luma_pt(x)
    cb = (x[..., 2] - y) * _CB_SCALE
    cr = (x[..., 0] - y) * _CR_SCALE
    return y, cb, cr


def _ycbcr_to_rgb_pt(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor:
    y, cb, cr = y.to(torch.float32), cb.to(torch.float32), cr.to(torch.float32)
    w_r, w_g, w_b = _LUMA_WEIGHTS.tolist()
    r = y + cr / _CR_SCALE
    b = y + cb / _CB_SCALE
    g = (y - w_r * r - w_b * b) / w_g
    return torch.stack([r, g, b], dim=-1)


@overload
def rgb_to_ycbcr(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


@overload
def rgb_to_ycbcr(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def rgb_to_ycbcr(
    x: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    backend = _get_backend(x)
    check_rgb_shape(x, channel_dim=-1)
    return _rgb_to_ycbcr_pt(x) if backend == "torch" else _rgb_to_ycbcr_np(x)


@overload
def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray: ...


@overload
def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor: ...


def ycbcr_to_rgb(
    y: np.ndarray | torch.Tensor, cb: np.ndarray | torch.Tensor, cr: np.ndarray | torch.Tensor
) -> np.ndarray | torch.Tensor:
    backend = _get_backend(y, cb, cr)
    return _ycbcr_to_rgb_pt(y, cb, cr) if backend == "torch" else _ycbcr_to_rgb_np(y, cb, cr)
