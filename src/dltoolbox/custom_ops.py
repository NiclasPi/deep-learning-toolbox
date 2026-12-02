"""Shared setup for dltoolbox's custom torch ops and the optional CUDA kernels behind them.

Define an op by decorating its pure-PyTorch reference implementation with :func:`custom_op`. The
reference runs on every device. When ``dltoolbox-kernels`` is installed (``kernels`` extra), importing
this module loads it through :func:`load_kernels`, which registers CUDA implementations for ops in the
``dltoolbox`` namespace, and the dispatcher then runs those for CUDA tensors instead of the reference.

Example::

    @custom_op("my_filter")
    def my_filter(x: torch.Tensor, strength: float) -> torch.Tensor:
        return ...  # reference implementation

    @my_filter.register_fake  # output metadata for torch.compile
    def _(x: torch.Tensor, strength: float) -> torch.Tensor:
        return torch.empty_like(x)
"""

import functools
import os
from typing import Callable

import torch

_NAMESPACE = "dltoolbox"


@functools.cache
def load_kernels() -> bool:
    """Load the CUDA kernels from ``dltoolbox-kernels`` if it is installed, and return whether they are loaded.

    Importing this module calls it, and later calls return that first result: once loaded, the kernels
    stay registered for the rest of the process. Setting the environment variable
    ``DLTOOLBOX_DISABLE_KERNELS=1`` before the first call skips them, so CUDA tensors run the reference
    implementations, e.g. to compare results.

    Returns:
        Whether the kernels are loaded.

    Raises:
        OSError: If ``dltoolbox-kernels`` is installed but can't be loaded, e.g. with a CPU-only torch.
    """
    if os.environ.get("DLTOOLBOX_DISABLE_KERNELS") == "1":
        return False
    # only a missing package is tolerated; a broken install (e.g. OSError from loading the op
    # library against an incompatible torch) should fail loudly
    try:
        import dltoolbox_kernels  # noqa: F401  registers the CUDA implementations
    except ImportError:
        return False
    return True


load_kernels()


class _ReferenceOnlyOp:
    """Stand-in for ``torch.library.CustomOpDef`` on torch < 2.4, which lacks ``torch.library.custom_op``.

    Calls the reference directly. No kernels exist for such torch versions, and plain PyTorch code
    needs neither a fake implementation nor an autograd formula, so registering those does nothing.
    """

    def __init__(self, fn: Callable) -> None:
        self.reference = fn
        functools.update_wrapper(self, fn)

    def __call__(self, *args, **kwargs):
        return self.reference(*args, **kwargs)

    def register_fake(self, fn: Callable) -> Callable:
        return fn

    def register_autograd(self, backward: Callable, /, *, setup_context: Callable | None = None) -> None:
        pass


def custom_op(name: str) -> Callable[[Callable], Callable]:
    """Decorate a reference implementation to define the functional op ``dltoolbox::<name>``.

    The op's schema is inferred from the type hints of the decorated function, which therefore must
    annotate every argument and the return type. The function must not mutate its inputs or
    return one of them.

    Args:
        name: Op name within the ``dltoolbox`` namespace. Must match the name the CUDA kernel
            registers in ``STABLE_TORCH_LIBRARY_IMPL(dltoolbox, CUDA, m)``, if there is one.

    Returns:
        A decorator returning the op, which is called like the decorated function and supports
        ``register_fake`` and ``register_autograd`` as ``torch.library.CustomOpDef`` does.
        Calling the op on CUDA tensors runs the CUDA kernel if one is loaded. Calling
        ``op.reference`` instead always runs the decorated PyTorch function, e.g. to compare the two.
    """

    def decorator(fn: Callable) -> Callable:
        if not hasattr(torch.library, "custom_op"):
            return _ReferenceOnlyOp(fn)
        op = torch.library.custom_op(f"{_NAMESPACE}::{name}", fn, mutates_args=())
        op.reference = fn
        return op

    return decorator
