"""YCbCr color conversions in NumPy and PyTorch."""

from typing import overload

import numpy as np
import torch

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
"""BT.601 luma weights of R, G and B."""
_CB_SCALE = 0.5 / (1.0 - 0.114)
_CR_SCALE = 0.5 / (1.0 - 0.299)
"""BT.601 scales of `B - Y` and `R - Y` to Cb and Cr."""


def _luma_np(x: np.ndarray) -> np.ndarray:
    return (x @ _LUMA_WEIGHTS).astype(np.float32)


def _rgb_to_ycbcr_np(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = _luma_np(x)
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
    y = x @ torch.from_numpy(_LUMA_WEIGHTS).to(x.device)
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
    if isinstance(x, torch.Tensor):
        return _rgb_to_ycbcr_pt(x)
    if isinstance(x, np.ndarray):
        return _rgb_to_ycbcr_np(x)
    raise TypeError(f"x must be a numpy array or a torch tensor, got {type(x).__name__}")


@overload
def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray: ...


@overload
def ycbcr_to_rgb(y: torch.Tensor, cb: torch.Tensor, cr: torch.Tensor) -> torch.Tensor: ...


def ycbcr_to_rgb(
    y: np.ndarray | torch.Tensor, cb: np.ndarray | torch.Tensor, cr: np.ndarray | torch.Tensor
) -> np.ndarray | torch.Tensor:
    if isinstance(y, torch.Tensor) and isinstance(cb, torch.Tensor) and isinstance(cr, torch.Tensor):
        return _ycbcr_to_rgb_pt(y, cb, cr)
    if isinstance(y, np.ndarray) and isinstance(cb, np.ndarray) and isinstance(cr, np.ndarray):
        return _ycbcr_to_rgb_np(y, cb, cr)
    raise TypeError(
        "y, cb and cr must be all numpy arrays or all torch tensors, "
        f"got {type(y).__name__}, {type(cb).__name__} and {type(cr).__name__}"
    )
