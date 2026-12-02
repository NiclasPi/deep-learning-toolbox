"""BT.601 luma in NumPy and PyTorch."""

from typing import overload

import numpy as np
import torch

from dltoolbox.images.conversions._utils import check_rgb_shape
from dltoolbox.utils import _get_backend

_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114], dtype=np.float32)
"""BT.601 luma weights of R, G and B."""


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
