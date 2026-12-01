import numpy as np
import pytest
import torch

from dltoolbox.images.conversions.ycbcr import rgb_to_ycbcr, ycbcr_to_rgb


@pytest.fixture(scope="module")
def rgb_np() -> np.ndarray:
    """A batch of 4 random float32 RGB images in [0, 1) of shape (4, 32, 32, 3)."""
    return np.random.default_rng(0).random((4, 32, 32, 3), dtype=np.float32)


@pytest.fixture(scope="module")
def rgb_pt(rgb_np: np.ndarray) -> torch.Tensor:
    """The same images as ``rgb_np`` as a tensor."""
    return torch.from_numpy(rgb_np)


def as_backend(values: tuple[float, ...], backend: str) -> np.ndarray | torch.Tensor:
    """A float32 array or tensor of shape (1, len(values))."""
    array = np.array([values], dtype=np.float32)
    return array if backend == "numpy" else torch.from_numpy(array)


# expected values from the BT.601 (JFIF) equations
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("rgb", "ycbcr"),
    [
        pytest.param((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), id="black"),
        pytest.param((1.0, 1.0, 1.0), (1.0, 0.0, 0.0), id="white"),
        pytest.param((1.0, 0.0, 0.0), (0.299, -0.168736, 0.5), id="red"),
        pytest.param((0.0, 1.0, 0.0), (0.587, -0.331264, -0.418688), id="green"),
        pytest.param((0.0, 0.0, 1.0), (0.114, 0.5, -0.081312), id="blue"),
    ],
)
def test_rgb_to_ycbcr_known_values(
    rgb: tuple[float, float, float], ycbcr: tuple[float, float, float], backend: str
) -> None:
    y, cb, cr = rgb_to_ycbcr(as_backend(rgb, backend))

    np.testing.assert_allclose(np.concatenate([y, cb, cr]), ycbcr, atol=1e-6, rtol=0)


def test_rgb_to_ycbcr_torch_matches_numpy(rgb_np: np.ndarray, rgb_pt: torch.Tensor) -> None:
    expected = rgb_to_ycbcr(rgb_np)

    actual = rgb_to_ycbcr(rgb_pt)

    for channel_pt, channel_np in zip(actual, expected, strict=True):
        assert channel_pt.shape == rgb_pt.shape[:-1]
        assert channel_pt.dtype == torch.float32
        torch.testing.assert_close(channel_pt, torch.from_numpy(channel_np), atol=1e-6, rtol=0)


def test_ycbcr_to_rgb_torch_matches_numpy(rgb_np: np.ndarray) -> None:
    ycbcr_np = rgb_to_ycbcr(rgb_np)
    expected = ycbcr_to_rgb(*ycbcr_np)

    actual = ycbcr_to_rgb(*(torch.from_numpy(channel) for channel in ycbcr_np))

    assert actual.shape == rgb_np.shape
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, torch.from_numpy(expected), atol=1e-6, rtol=0)


@pytest.mark.parametrize("fixture_name", ["rgb_np", "rgb_pt"])
def test_round_trip(fixture_name: str, request: pytest.FixtureRequest) -> None:
    rgb = request.getfixturevalue(fixture_name)

    restored = ycbcr_to_rgb(*rgb_to_ycbcr(rgb))

    assert type(restored) is type(rgb)
    assert restored.shape == rgb.shape
    np.testing.assert_allclose(restored, rgb, atol=1e-6, rtol=0)
