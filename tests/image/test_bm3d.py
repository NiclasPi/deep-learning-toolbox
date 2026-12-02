from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytest
import torch

import dltoolbox.images.filters.bm3d as bm3d_module
from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters import _bm3d_ops
from dltoolbox.images.filters.bm3d import _denoise, bm3d
from dltoolbox.images.metrics import psnr

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_kernels = pytest.mark.skipif(
    not torch.cuda.is_available() or not load_kernels(), reason="CUDA with dltoolbox-kernels not available"
)

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]
BORDERS: list[Literal["clip", "symmetric"]] = ["clip", "symmetric"]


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


@pytest.mark.parametrize("border", BORDERS)
def test_both_steps_reduce_noise(border: str) -> None:
    clean = clean_image(96, 128)
    noisy = noisy_image(clean, 25.0)

    basic, final = _denoise(noisy, 25.0, border, True)

    clean_t = torch.from_numpy(clean)
    assert psnr(basic[0], clean_t) >= psnr(noisy, clean_t) + 5
    assert psnr(final[0], clean_t) >= psnr(basic[0], clean_t)


@dataclass(frozen=True)
class DeviceCase:
    height: int
    width: int
    dtype: torch.dtype
    border: Literal["clip", "symmetric"]
    sigma: float | tuple[float, float, float]
    batch: int = 1


DEVICE_CASES = [
    DeviceCase(37, 53, torch.uint8, "clip", 20.0),
    DeviceCase(37, 53, torch.float32, "symmetric", 20.0),
    DeviceCase(37, 53, torch.uint8, "symmetric", (15.0, 10.0, 20.0), batch=3),
    DeviceCase(96, 128, torch.float32, "clip", 20.0, batch=3),
    DeviceCase(96, 128, torch.uint8, "symmetric", (25.0, 20.0, 30.0)),
    DeviceCase(96, 128, torch.float32, "clip", (5.0, 10.0, 15.0)),
]


def device_image(case: DeviceCase) -> torch.Tensor:
    """Noisy CPU image of the case, of shape (3, H, W), or (B, 3, H, W) for a batch."""
    sigma = case.sigma if isinstance(case.sigma, float) else max(case.sigma)
    clean = clean_image(case.height, case.width)
    noisy = torch.stack([noisy_image(clean, sigma, seed=seed) for seed in range(case.batch)])
    image = to_uint8(noisy) if case.dtype == torch.uint8 else noisy
    return image if case.batch > 1 else image[0]


def assert_cpu_and_cuda_bit_identical(case: DeviceCase) -> None:
    image = device_image(case)

    on_cpu = bm3d(image, case.sigma, border=case.border, deterministic=True)
    on_cuda = bm3d(image.cuda(), case.sigma, border=case.border, deterministic=True).cpu()

    torch.testing.assert_close(on_cuda, on_cpu, atol=0, rtol=0)


@pytest.fixture
def reference_ops(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make bm3d() run the PyTorch references on every device, also with the kernels loaded."""
    for name in ("bm3d_block_match", "bm3d_hard_threshold", "bm3d_wiener"):
        monkeypatch.setattr(bm3d_module, name, getattr(_bm3d_ops, name).reference)


@requires_cuda
@pytest.mark.usefixtures("reference_ops")
@pytest.mark.parametrize("case", DEVICE_CASES, ids=str)
def test_cpu_and_cuda_reference_are_bit_identical(case: DeviceCase) -> None:
    """The PyTorch reference gives the same bits on the CPU and on CUDA."""
    assert_cpu_and_cuda_bit_identical(case)


@requires_kernels
@pytest.mark.parametrize("case", DEVICE_CASES, ids=str)
def test_cpu_and_cuda_kernels_are_bit_identical(case: DeviceCase) -> None:
    """The exact CUDA kernels give the same bits as the PyTorch reference on the CPU."""
    assert_cpu_and_cuda_bit_identical(case)


@requires_kernels
@pytest.mark.parametrize("border", BORDERS)
def test_fast_is_close_to_exact(border: Literal["clip", "symmetric"]) -> None:
    clean = clean_image(128, 128)
    noisy = torch.stack([noisy_image(clean, 25.0, seed=seed) for seed in range(2)]).cuda()

    exact = bm3d(noisy, 25.0, border=border, deterministic=True)
    fast = bm3d(noisy, 25.0, border=border)

    clean_cuda = torch.from_numpy(clean).cuda()
    # one (fast, exact) pair per noise seed, both denoised from the same noisy copy of clean
    for f, e in zip(fast, exact):
        # fast is close to exact
        assert psnr(f, e) >= 45
        # fast denoises as well as exact
        assert abs(psnr(f, clean_cuda) - psnr(e, clean_cuda)) <= 0.02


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
