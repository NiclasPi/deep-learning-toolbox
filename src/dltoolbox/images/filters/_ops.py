"""Custom torch ops for image filters, with optional CUDA kernels (see :mod:`dltoolbox._custom_ops`).

``placeholder_scale`` is a stand-in that exercises this plumbing until the first real filter op
replaces it.
"""

import torch

from dltoolbox._custom_ops import custom_op


@custom_op("placeholder_scale")
def placeholder_scale(x: torch.Tensor, factor: float) -> torch.Tensor:
    """Multiply a tensor by a scalar, through the ``dltoolbox::placeholder_scale`` op.

    Args:
        x: Tensor to scale. The CUDA kernel accepts float32 only; the reference accepts any dtype.
        factor: Scalar to multiply by.

    Returns:
        A contiguous tensor ``x * factor`` with the shape, dtype and device of ``x``.
    """
    return (x * factor).contiguous()  # contiguous like the CUDA kernel's output


@placeholder_scale.register_fake
def _(x: torch.Tensor, factor: float) -> torch.Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)
