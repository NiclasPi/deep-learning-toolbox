from typing import overload

import numpy as np
import torch

from dltoolbox.utils import _get_backend


@overload
def psnr(estimate: np.ndarray, clean: np.ndarray) -> float: ...


@overload
def psnr(estimate: torch.Tensor, clean: torch.Tensor) -> float: ...


def psnr(estimate: np.ndarray | torch.Tensor, clean: np.ndarray | torch.Tensor) -> float:
    """
    Compute the peak signal-to-noise ratio (PSNR) of ``estimate`` against ``clean``.

    PSNR compares the peak power of the signal, ``255 ** 2``, with the power of the error between the two images,
    measured as the mean squared error (MSE). The result is ``10 * log10(255 ** 2 / MSE)`` in decibels.

    Higher is better: for a fixed peak, the PSNR increases as the MSE decreases. Identical inputs have an MSE
    of 0 and return ``inf``.

    Args:
        estimate: RGB image of shape (3, H, W), with values in [0, 255].
        clean: RGB image of shape (3, H, W), values in [0, 255].

    Returns:
        The PSNR between the two inputs measured in decibels (dB)
    """
    backend = _get_backend(estimate, clean)
    if backend == "torch":
        mse = torch.mean((estimate.double() - clean.double()) ** 2)
        return float(10 * torch.log10(255**2 / mse))
    else:
        mse = np.mean((estimate.astype(np.float64) - clean.astype(np.float64)) ** 2)
        return float(10 * np.log10(255**2 / mse))
