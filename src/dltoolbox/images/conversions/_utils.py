"""Input validation shared by the color conversions."""

from collections.abc import Collection

import numpy as np
import torch

from dltoolbox.utils import _get_backend


def check_rgb_shape(x: np.ndarray | torch.Tensor, channel_dim: int, num_dims: Collection[int] | None = None) -> None:
    """Check that ``x`` has 3 channels at ``channel_dim`` and a number of dimensions in ``num_dims``.

    Args:
        x: The RGB input.
        channel_dim: The channel dimension, negative to count from the end so it fits every allowed
            number of dimensions, e.g. -3 for (3, H, W) and (B, 3, H, W), or -1 for (..., 3).
        num_dims: The allowed numbers of dimensions. Each must be at least ``abs(channel_dim)``. None
            allows any number of dimensions that has ``channel_dim``.

    Raises:
        ValueError: If ``x`` has a number of dimensions not in ``num_dims`` or not 3 channels.
    """
    min_dims = -channel_dim if channel_dim < 0 else channel_dim + 1
    is_valid_num_dims = x.ndim >= min_dims if num_dims is None else x.ndim in num_dims
    if not is_valid_num_dims or x.shape[channel_dim] != 3:
        expected_dims = f"at least {min_dims}" if num_dims is None else str(sorted(num_dims))
        raise ValueError(
            f"Expected {expected_dims} dimensions with 3 channels at dim {channel_dim}, got shape {tuple(x.shape)}"
        )


def check_8bit(x: np.ndarray | torch.Tensor) -> None:
    """Check that ``x`` is uint8, or float32 with values in [0, 255].

    Raises:
        TypeError: If ``x`` is neither a numpy array nor a torch tensor, or its dtype is neither uint8
            nor float32.
        ValueError: If a float32 ``x`` has values outside [0, 255], including NaN.
    """
    if _get_backend(x) == "numpy":
        uint8, float32 = np.uint8, np.float32
    else:
        uint8, float32 = torch.uint8, torch.float32

    if x.dtype == uint8:
        return
    if x.dtype != float32:
        raise TypeError(f"Expected dtype uint8 or float32, got {x.dtype}")
    # comparisons with NaN are False, so NaN fails this check too
    if not ((x >= 0) & (x <= 255)).all():
        raise ValueError(f"Expected float32 values in [0, 255], got values in [{x.min().item()}, {x.max().item()}]")
