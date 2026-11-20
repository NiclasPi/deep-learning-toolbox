import cv2
import numpy as np
import pytest
import torch

from dltoolbox.images._conversions import lab_to_rgb, rgb_to_lab


@pytest.fixture(scope="module")
def image() -> torch.Tensor:
    """A random uint8 RGB image of shape (3, 256, 256)."""
    generator = torch.Generator().manual_seed(0)
    return torch.randint(0, 256, size=(3, 256, 256), dtype=torch.uint8, generator=generator)


@pytest.fixture(scope="module")
def images() -> torch.Tensor:
    """A batch of 8 random uint8 RGB images of shape (8, 3, 256, 256)."""
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, 256, size=(8, 3, 256, 256), dtype=torch.uint8, generator=generator)


@pytest.fixture(scope="module")
def rgb_grid() -> torch.Tensor:
    """Every 5th value per channel from 0 to 255, as one uint8 RGB image of shape (3, 52 * 52, 52)."""
    values = torch.arange(0, 256, 5, dtype=torch.uint8)
    r, g, b = torch.meshgrid(values, values, values, indexing="ij")
    return torch.stack([r, g, b]).reshape(3, len(values) ** 2, len(values))


def as_batch(data: torch.Tensor) -> torch.Tensor:
    """Add a batch dimension to a single image of shape (3, H, W)."""
    return data if data.ndim == 4 else data[None]


def opencv_convert(batch: torch.Tensor, code: int) -> torch.Tensor:
    """Convert a uint8 batch of shape (B, 3, H, W) image by image with ``cv2.cvtColor``."""
    converted = [cv2.cvtColor(np.ascontiguousarray(image.permute(1, 2, 0).numpy()), code) for image in batch]
    return torch.from_numpy(np.stack(converted)).permute(0, 3, 1, 2)


@pytest.mark.parametrize("fixture_name", ["image", "images"])
def test_rgb_to_lab(fixture_name: str, request: pytest.FixtureRequest) -> None:
    rgb = as_batch(request.getfixturevalue(fixture_name))
    expected = opencv_convert(rgb, cv2.COLOR_LRGB2Lab).float()

    lab = rgb_to_lab(rgb)

    assert lab.shape == rgb.shape
    assert lab.dtype == torch.float32
    torch.testing.assert_close(lab, expected, atol=0, rtol=0)


@pytest.mark.parametrize("fixture_name", ["image", "images"])
def test_lab_to_rgb(fixture_name: str, request: pytest.FixtureRequest) -> None:
    lab = opencv_convert(as_batch(request.getfixturevalue(fixture_name)), cv2.COLOR_LRGB2Lab)
    expected = opencv_convert(lab, cv2.COLOR_Lab2LRGB)

    rgb = lab_to_rgb(lab.float())

    assert rgb.shape == lab.shape
    assert rgb.dtype == torch.uint8
    torch.testing.assert_close(rgb, expected, atol=0, rtol=0)
