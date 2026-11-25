import numpy as np
import pytest
import torch

from dltoolbox.images.filters.bm3d import _denoise, bm3d

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
BORDERS = ["clip", "symmetric"]


def clean_image(height: int, width: int) -> np.ndarray:
    """Synthetic RGB image of shape (3, H, W) as float64 in [0, 255]: a sinusoid, a gradient and a checkerboard."""
    yy, xx = np.mgrid[0:height, 0:width]
    return np.stack(
        [
            128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0),
            xx * 255 / width,
            np.where((xx // 32 + yy // 32) % 2 == 0, 200, 50),
        ]
    ).astype(np.float64)


def noisy_image(clean: np.ndarray, sigma: float, *, seed: int = 0) -> torch.Tensor:
    """Gaussian noise added and clipped to [0, 255], as a float32 tensor."""
    noisy = clean + np.random.default_rng(seed).normal(0, sigma, clean.shape)
    return torch.from_numpy(np.clip(noisy, 0, 255).astype(np.float32))


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    return x.round().to(torch.uint8)


def psnr(estimate: torch.Tensor, clean: np.ndarray) -> float:
    return float(10 * np.log10(255**2 / np.mean((estimate.cpu().double().numpy() - clean) ** 2)))


@pytest.mark.parametrize("border", BORDERS)
def test_both_steps_reduce_noise(border: str) -> None:
    clean = clean_image(96, 128)
    noisy = noisy_image(clean, 25.0)

    basic, final = _denoise(noisy, 25.0, border, True)

    assert psnr(basic[0], clean) >= psnr(noisy, clean) + 5
    assert psnr(final[0], clean) >= psnr(basic[0], clean)


@requires_cuda
@pytest.mark.parametrize("border", BORDERS)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_cpu_and_cuda_are_bit_identical(dtype: torch.dtype, border: str) -> None:
    noisy = noisy_image(clean_image(37, 53), 20.0)
    image = to_uint8(noisy) if dtype == torch.uint8 else noisy

    on_cpu = bm3d(image, 20.0, border=border, deterministic=True)
    on_cuda = bm3d(image.cuda(), 20.0, border=border, deterministic=True).cpu()

    torch.testing.assert_close(on_cuda, on_cpu, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_batch_matches_single_images(device: str) -> None:
    images = torch.stack([noisy_image(clean_image(40, 48), 15.0, seed=seed) for seed in range(3)]).to(device)

    batched = bm3d(images, (15.0, 10.0, 20.0), deterministic=True)

    for image, expected in zip(images, batched):
        torch.testing.assert_close(bm3d(image, (15.0, 10.0, 20.0), deterministic=True), expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("shape", [(3, 37, 53), (2, 3, 37, 53)], ids=str)
def test_result_keeps_shape_dtype_and_device(shape: tuple[int, ...], dtype: torch.dtype, device: str) -> None:
    image = torch.randint(0, 256, shape, generator=torch.Generator().manual_seed(0)).to(dtype=dtype, device=device)

    denoised = bm3d(image, 10.0)

    assert denoised.shape == image.shape
    assert denoised.dtype == dtype
    assert denoised.device == image.device


def test_uint8_result_is_rounded_float32_result() -> None:
    image = to_uint8(noisy_image(clean_image(37, 53), 20.0))

    as_uint8 = bm3d(image, 20.0)
    as_float32 = bm3d(image.to(torch.float32), 20.0)

    torch.testing.assert_close(as_uint8, as_float32.round().clamp(0, 255).to(torch.uint8), atol=0, rtol=0)


@pytest.mark.parametrize(
    ("image", "kwargs", "error", "match"),
    [
        (np.zeros((3, 16, 16), dtype=np.uint8), {}, TypeError, "not supported"),
        (torch.zeros((3, 16, 16), dtype=torch.float64), {}, TypeError, "dtype"),
        (torch.zeros((1, 16, 16), dtype=torch.uint8), {}, ValueError, "shape"),
        (torch.zeros((3, 7, 16), dtype=torch.uint8), {}, ValueError, "at least 8"),
        (torch.full((3, 16, 16), 256.0), {}, ValueError, r"\[0, 255\]"),
        (torch.full((3, 16, 16), float("nan")), {}, ValueError, r"\[0, 255\]"),
        (torch.zeros((3, 16, 16), dtype=torch.uint8), {"sigma": 0.0}, ValueError, "Sigma"),
        (torch.zeros((3, 16, 16), dtype=torch.uint8), {"sigma": (1.0, 2.0)}, ValueError, "Sigma"),
        (torch.zeros((3, 16, 16), dtype=torch.uint8), {"border": "reflect"}, ValueError, "Border"),
    ],
    ids=["numpy", "float64", "channels", "small", "above-255", "nan", "sigma-zero", "sigma-two", "border"],
)
def test_invalid_input_raises(image, kwargs: dict, error: type[Exception], match: str) -> None:
    kwargs = {"sigma": 10.0} | kwargs

    with pytest.raises(error, match=match):
        bm3d(image, **kwargs)
