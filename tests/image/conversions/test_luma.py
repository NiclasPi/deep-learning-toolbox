import numpy as np
import pytest
import torch

from dltoolbox.images.conversions.luma import luma


def as_backend(array: np.ndarray, backend: str) -> np.ndarray | torch.Tensor:
    return array if backend == "numpy" else torch.from_numpy(array)


# expected values from the BT.601 weights 0.299, 0.587, 0.114
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("rgb", "expected"),
    [
        pytest.param((0.0, 0.0, 0.0), 0.0, id="black"),
        pytest.param((1.0, 1.0, 1.0), 1.0, id="white"),
        pytest.param((1.0, 0.0, 0.0), 0.299, id="red"),
        pytest.param((0.0, 1.0, 0.0), 0.587, id="green"),
        pytest.param((0.0, 0.0, 1.0), 0.114, id="blue"),
    ],
)
def test_luma_known_values(rgb: tuple[float, float, float], expected: float, backend: str) -> None:
    x = as_backend(np.array([rgb], dtype=np.float32), backend)

    result = luma(x)

    np.testing.assert_allclose(result, [expected], atol=1e-6, rtol=0)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_luma_drops_channel_dim_and_keeps_type(backend: str) -> None:
    x = as_backend(np.random.default_rng(0).random((4, 8, 8, 3), dtype=np.float32), backend)

    result = luma(x)

    assert type(result) is type(x)
    assert result.shape == (4, 8, 8)
    assert result.dtype == (np.float32 if backend == "numpy" else torch.float32)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_luma_converts_uint8_to_float32(backend: str) -> None:
    x = as_backend(np.array([[255, 0, 0]], dtype=np.uint8), backend)

    result = luma(x)

    assert result.dtype == (np.float32 if backend == "numpy" else torch.float32)
    np.testing.assert_allclose(result, [255 * 0.299], atol=1e-4, rtol=0)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_luma_rejects_non_rgb_channel_count(backend: str) -> None:
    x = as_backend(np.zeros((8, 8, 4), dtype=np.float32), backend)

    with pytest.raises(ValueError, match="3 channels"):
        luma(x)


def test_luma_rejects_unsupported_type() -> None:
    with pytest.raises(TypeError):
        luma([[0.0, 0.0, 0.0]])  # type: ignore[call-overload]
