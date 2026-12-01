from collections.abc import Callable

import cv2
import numpy as np
import pytest
import torch

from dltoolbox.images.conversions.lab import lab_to_rgb, rgb_to_lab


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


@pytest.mark.parametrize("convert", [rgb_to_lab, lab_to_rgb])
def test_unbatched_matches_batched(convert: Callable[[torch.Tensor], torch.Tensor], image: torch.Tensor) -> None:
    expected = convert(image[None])[0]

    actual = convert(image)

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("offset", [-0.4, 0.4])
def test_lab_to_rgb_rounds_floats(offset: float, image: torch.Tensor) -> None:
    lab = rgb_to_lab(image)
    expected = lab_to_rgb(lab)

    rgb = lab_to_rgb((lab + offset).clamp(0, 255))

    torch.testing.assert_close(rgb, expected, atol=0, rtol=0)


@pytest.mark.parametrize("convert", [rgb_to_lab, lab_to_rgb])
def test_numpy_input_raises(convert: Callable[[torch.Tensor], torch.Tensor]) -> None:
    with pytest.raises(TypeError, match="torch tensor"):
        convert(np.zeros((3, 8, 8), dtype=np.uint8))


@pytest.mark.parametrize("convert", [rgb_to_lab, lab_to_rgb])
@pytest.mark.parametrize("shape", [(4, 8, 8), (8, 8, 3), (8, 8), (1, 1, 3, 8, 8)])
def test_invalid_shape_raises(shape: tuple[int, ...], convert: Callable[[torch.Tensor], torch.Tensor]) -> None:
    with pytest.raises(ValueError, match="3 channels"):
        convert(torch.zeros(shape, dtype=torch.uint8))


@pytest.mark.parametrize("convert", [rgb_to_lab, lab_to_rgb])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float64, torch.int32])
def test_invalid_dtype_raises(dtype: torch.dtype, convert: Callable[[torch.Tensor], torch.Tensor]) -> None:
    with pytest.raises(TypeError, match="uint8 or float32"):
        convert(torch.zeros((3, 8, 8), dtype=dtype))


@pytest.mark.parametrize("convert", [rgb_to_lab, lab_to_rgb])
@pytest.mark.parametrize("value", [-1.0, 256.0, float("nan")], ids=["below", "above", "nan"])
def test_float32_out_of_range_raises(value: float, convert: Callable[[torch.Tensor], torch.Tensor]) -> None:
    data = torch.zeros((3, 8, 8), dtype=torch.float32)
    data[0, 0, 0] = value

    with pytest.raises(ValueError, match=r"\[0, 255\]"):
        convert(data)
