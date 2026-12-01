import numpy as np
import pytest
import torch

from dltoolbox.images.conversions._utils import check_8bit, check_rgb_shape


def as_backend(array: np.ndarray, backend: str) -> np.ndarray | torch.Tensor:
    return array if backend == "numpy" else torch.from_numpy(array)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("shape", "channel_dim", "num_dims"),
    [
        pytest.param((3, 4, 5), -3, {3, 4}, id="channels-first"),
        pytest.param((2, 3, 4, 5), -3, {3, 4}, id="channels-first-batch"),
        pytest.param((4, 5, 3), -1, {3}, id="channels-last"),
        pytest.param((2, 4, 5, 3), -1, {3, 4}, id="channels-last-batch"),
        pytest.param((3,), -1, None, id="any-dims-1d"),
        pytest.param((2, 2, 4, 5, 3), -1, None, id="any-dims-5d"),
    ],
)
def test_check_rgb_shape_valid(
    shape: tuple[int, ...], channel_dim: int, num_dims: set[int] | None, backend: str
) -> None:
    check_rgb_shape(as_backend(np.zeros(shape), backend), channel_dim, num_dims)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("shape", "channel_dim", "num_dims"),
    [
        pytest.param((4, 4, 5), -3, {3, 4}, id="4-channels"),
        pytest.param((4, 5, 3), -3, {3, 4}, id="channels-last-as-first"),
        pytest.param((4, 5), -3, {3, 4}, id="too-few-dims"),
        pytest.param((1, 2, 3, 4, 5), -3, {3, 4}, id="too-many-dims"),
        pytest.param((4, 5, 4), -1, None, id="any-dims-4-channels"),
        pytest.param((), -1, None, id="any-dims-0d"),
    ],
)
def test_check_rgb_shape_invalid_raises(
    shape: tuple[int, ...], channel_dim: int, num_dims: set[int] | None, backend: str
) -> None:
    with pytest.raises(ValueError, match="3 channels"):
        check_rgb_shape(as_backend(np.zeros(shape), backend), channel_dim, num_dims)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("values", "dtype"),
    [pytest.param([0, 128, 255], "uint8", id="uint8"), pytest.param([0.0, 127.5, 255.0], "float32", id="float32")],
)
def test_check_8bit_valid(values: list[float], dtype: str, backend: str) -> None:
    check_8bit(as_backend(np.array(values, dtype=dtype), backend))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("dtype", ["float16", "float64", "int32"])
def test_check_8bit_invalid_dtype_raises(dtype: str, backend: str) -> None:
    with pytest.raises(TypeError, match="uint8 or float32"):
        check_8bit(as_backend(np.zeros(3, dtype=dtype), backend))


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("value", [-1.0, 255.5, np.nan], ids=["below", "above", "nan"])
def test_check_8bit_float32_out_of_range_raises(value: float, backend: str) -> None:
    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        check_8bit(as_backend(np.array([0.0, value], dtype=np.float32), backend))


def test_check_8bit_unsupported_type_raises() -> None:
    with pytest.raises(TypeError, match="all numpy arrays or all torch tensors"):
        check_8bit([0, 255])
