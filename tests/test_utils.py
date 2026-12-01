import numpy as np
import pytest
import torch

from dltoolbox.utils import _get_backend


@pytest.mark.parametrize("count", [1, 3])
def test_get_backend_numpy(count: int) -> None:
    assert _get_backend(*(np.zeros(2) for _ in range(count))) == "numpy"


@pytest.mark.parametrize("count", [1, 3])
def test_get_backend_torch(count: int) -> None:
    assert _get_backend(*(torch.zeros(2) for _ in range(count))) == "torch"


@pytest.mark.parametrize(
    "arrays",
    [
        pytest.param((np.zeros(2), torch.zeros(2)), id="numpy-torch"),
        pytest.param((torch.zeros(2), torch.zeros(2), np.zeros(2)), id="torch-torch-numpy"),
        pytest.param(([0.0, 0.0],), id="list"),
        pytest.param((np.zeros(2), [0.0, 0.0]), id="numpy-list"),
    ],
)
def test_get_backend_mixed_or_unsupported_raises(arrays: tuple) -> None:
    with pytest.raises(TypeError, match="all numpy arrays or all torch tensors"):
        _get_backend(*arrays)


def test_get_backend_no_arrays_raises() -> None:
    with pytest.raises(ValueError, match="at least one array"):
        _get_backend()
