from dataclasses import dataclass

import cv2
import numpy as np
import pytest
import torch

import dltoolbox.images.filters.non_local_means as nlm_module
from dltoolbox.images.filters.non_local_means import non_local_means

# Tolerances of the Triton port against OpenCV's CPU version, calibrated over sizes, noise
# levels, filter strengths, window sizes, seeds and bright images: the worst observed absolute
# difference was 9 (needing rtol >= 0.022 at atol 5) and the worst mean absolute difference 0.59.
ATOL = 1e-5
RTOL = 1.3e-6
MEAN_ABS_DIFF_BOUND = 1.0

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
requires_triton = pytest.mark.skipif(
    not torch.cuda.is_available() or nlm_module.nlm_lab_triton is None, reason="CUDA with Triton not available"
)

DEVICES = ["cpu", pytest.param("cuda", marks=requires_cuda)]


@dataclass(frozen=True)
class Case:
    height: int
    width: int
    sigma: float
    h_lightness: float
    h_color: float
    template_window_size: int
    search_window_size: int
    bright: bool = False


CASES = [
    Case(64, 80, sigma=5, h_lightness=3.0, h_color=3.0, template_window_size=7, search_window_size=21),
    Case(96, 128, sigma=10, h_lightness=10.0, h_color=10.0, template_window_size=7, search_window_size=21),
    Case(96, 128, sigma=20, h_lightness=15.0, h_color=10.0, template_window_size=7, search_window_size=21, bright=True),
    Case(64, 80, sigma=15, h_lightness=10.0, h_color=7.0, template_window_size=5, search_window_size=11),
    Case(80, 64, sigma=25, h_lightness=20.0, h_color=20.0, template_window_size=3, search_window_size=9, bright=True),
    Case(128, 96, sigma=15, h_lightness=7.0, h_color=15.0, template_window_size=9, search_window_size=15),
]


def clean_image(height: int, width: int, *, bright: bool = False) -> np.ndarray:
    """Synthetic RGB image of shape (3, H, W) as float64: a sinusoid, a gradient and a checkerboard."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = np.stack(
        [
            128 + 100 * np.sin(xx / 17.0) * np.cos(yy / 23.0),
            xx * 255 / width,
            np.where((xx // 32 + yy // 32) % 2 == 0, 200, 50),
        ]
    ).astype(np.float64)
    # bright images stress linear Lab, which amplifies Lab rounding the most near white
    return 200 + image * (55 / 255) if bright else image


def add_noise(image: np.ndarray, sigma: float, *, seed: int = 0) -> np.ndarray:
    """Add Gaussian noise and quantize to uint8."""
    noisy = image + np.random.default_rng(seed).normal(0, sigma, image.shape)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", CASES, ids=str)
def test_tensor_matches_opencv(case: Case, device: str) -> None:
    image = add_noise(clean_image(case.height, case.width, bright=case.bright), case.sigma)
    kwargs = dict(
        h=(case.h_lightness, case.h_color),
        template_window_size=case.template_window_size,
        search_window_size=case.search_window_size,
    )

    expected = torch.from_numpy(non_local_means(image, **kwargs)).double()
    actual = non_local_means(torch.from_numpy(image).to(device), **kwargs).cpu().double()

    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    assert (actual - expected).abs().mean() <= MEAN_ABS_DIFF_BOUND


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_reduces_noise(device: str) -> None:
    clean = clean_image(96, 128)
    noisy = add_noise(clean, sigma=20)

    denoised = non_local_means(torch.from_numpy(noisy).to(device), h=15.0).cpu().numpy()

    noisy_error = np.abs(noisy - clean).mean()
    denoised_error = np.abs(denoised - clean).mean()
    assert denoised_error < 0.5 * noisy_error


@pytest.mark.parametrize("device", DEVICES)
def test_batch_matches_single_images(device: str) -> None:
    images = torch.stack(
        [
            torch.from_numpy(add_noise(clean_image(64, 80), sigma=10, seed=0)),
            torch.from_numpy(add_noise(clean_image(64, 80, bright=True), sigma=20, seed=1)),
        ]
    ).to(device)

    batched = non_local_means(images, h=10.0)
    singles = torch.stack([non_local_means(image, h=10.0) for image in images])

    torch.testing.assert_close(batched, singles, atol=0, rtol=0)


def test_numpy_h_tuple_is_lightness_then_color() -> None:
    image = add_noise(clean_image(64, 80), sigma=15)
    # the tensor path is compared against this path, so this pins the tuple order for both
    expected = cv2.fastNlMeansDenoisingColored(
        np.ascontiguousarray(image[::-1].transpose(1, 2, 0)), h=15.0, hColor=3.0
    )[:, :, ::-1].transpose(2, 0, 1)

    denoised = non_local_means(image, h=(15.0, 3.0))

    np.testing.assert_array_equal(denoised, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_float_h_equals_tuple(device: str) -> None:
    image = add_noise(clean_image(64, 80), sigma=15)

    for converted in (image, torch.from_numpy(image).to(device)):
        single = non_local_means(converted, h=10.0)
        pair = non_local_means(converted, h=(10.0, 10.0))

        assert (single == pair).all()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
@pytest.mark.parametrize("shape", [(3, 32, 40), (2, 3, 32, 40)])
def test_tensor_output_keeps_shape_dtype_device(shape: tuple[int, ...], dtype: torch.dtype, device: str) -> None:
    image = torch.randint(0, 256, shape, device=device).to(dtype)

    denoised = non_local_means(image)

    assert isinstance(denoised, torch.Tensor)
    assert denoised.shape == image.shape
    assert denoised.dtype == dtype
    assert denoised.device == image.device


@pytest.mark.parametrize("device", DEVICES)
def test_float32_tensor_with_whole_numbers_equals_uint8(device: str) -> None:
    image = torch.from_numpy(add_noise(clean_image(64, 80), sigma=15)).to(device)

    from_float = non_local_means(image.float(), h=10.0)
    from_uint8 = non_local_means(image, h=10.0)

    torch.testing.assert_close(from_float, from_uint8.float(), atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_float32_tensor_with_fractions_gives_whole_numbers(device: str) -> None:
    # 0 and 255 are valid bounds
    image = torch.rand((3, 64, 80), generator=torch.Generator().manual_seed(0)).mul_(255).to(device)
    image[:, 0, 0] = 0.0
    image[:, 0, 1] = 255.0

    denoised = non_local_means(image, h=10.0)

    assert (denoised == denoised.round()).all()
    assert ((denoised >= 0) & (denoised <= 255)).all()


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy], ids=["numpy", "tensor"])
@pytest.mark.parametrize("value", [-1.0, -0.001, 255.5, 256.0, float("nan"), float("inf"), float("-inf")])
def test_float32_out_of_bounds_raises(value: float, to_input) -> None:
    image = np.full((3, 32, 32), 128.0, dtype=np.float32)
    image[1, 5, 7] = value

    with pytest.raises(ValueError, match=r"must be in \[0, 255\]"):
        non_local_means(to_input(image))


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_numpy_output_keeps_shape_dtype(dtype: type) -> None:
    image = np.random.default_rng(0).integers(0, 256, (3, 32, 40)).astype(dtype)

    denoised = non_local_means(image)

    assert isinstance(denoised, np.ndarray)
    assert denoised.shape == image.shape
    assert denoised.dtype == dtype


def test_numpy_float32_with_whole_numbers_equals_uint8() -> None:
    image = add_noise(clean_image(64, 80), sigma=15)

    from_float = non_local_means(image.astype(np.float32), h=10.0)
    from_uint8 = non_local_means(image, h=10.0)

    np.testing.assert_array_equal(from_float, from_uint8.astype(np.float32))


def test_numpy_float32_is_rounded_for_opencv() -> None:
    image = add_noise(clean_image(64, 80), sigma=15)
    # +0.3 rounds back to the original whole numbers
    fractional = np.minimum(image.astype(np.float32) + 0.3, 255)

    denoised = non_local_means(fractional, h=10.0)

    np.testing.assert_array_equal(denoised, non_local_means(image, h=10.0).astype(np.float32))


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((3, 32, 32), dtype=np.float64),
        np.zeros((3, 32, 32), dtype=np.int32),
        torch.zeros((3, 32, 32), dtype=torch.float64),
        torch.zeros((3, 32, 32), dtype=torch.float16),
        torch.zeros((3, 32, 32), dtype=torch.int32),
    ],
    ids=["numpy-float64", "numpy-int32", "tensor-float64", "tensor-float16", "tensor-int32"],
)
def test_unsupported_dtype_raises(image: np.ndarray | torch.Tensor) -> None:
    with pytest.raises(TypeError, match="dtype must be uint8"):
        non_local_means(image)


def test_unsupported_type_raises() -> None:
    with pytest.raises(TypeError, match="not supported"):
        non_local_means([[[0]]])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((32, 32, 3), dtype=np.uint8),
        np.zeros((2, 3, 32, 32), dtype=np.uint8),
        torch.zeros((1, 32, 32), dtype=torch.uint8),
        torch.zeros((2, 4, 32, 32), dtype=torch.uint8),
    ],
    ids=["numpy-hwc", "numpy-batched", "tensor-one-channel", "tensor-batched-four-channels"],
)
def test_invalid_shape_raises(image: np.ndarray | torch.Tensor) -> None:
    with pytest.raises(ValueError, match="must be of shape"):
        non_local_means(image)


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy], ids=["numpy", "tensor"])
@pytest.mark.parametrize("integer_h, float_h", [(10, 10.0), ((10, 5), (10.0, 5.0))], ids=["single", "tuple"])
def test_integer_h_equals_float(
    integer_h: int | tuple[int, int], float_h: float | tuple[float, float], to_input
) -> None:
    image = to_input(add_noise(clean_image(64, 80), sigma=15))

    assert (non_local_means(image, h=integer_h) == non_local_means(image, h=float_h)).all()


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy], ids=["numpy", "tensor"])
@pytest.mark.parametrize("h", [0, 0.0, -1.0, (3.0, 0.0), (0, 3)])
def test_non_positive_h_raises(h: float | tuple[float, float], to_input) -> None:
    image = to_input(np.zeros((3, 32, 32), dtype=np.uint8))

    with pytest.raises(ValueError, match="h must be positive"):
        non_local_means(image, h=h)


@pytest.mark.parametrize("to_input", [np.asarray, torch.from_numpy], ids=["numpy", "tensor"])
@pytest.mark.parametrize("name", ["template_window_size", "search_window_size"])
@pytest.mark.parametrize("size", [0, -3, 6])
def test_invalid_window_size_raises(name: str, size: int, to_input) -> None:
    image = to_input(np.zeros((3, 32, 32), dtype=np.uint8))

    with pytest.raises(ValueError, match=f"{name} must be odd and positive"):
        non_local_means(image, **{name: size})


def spy_on(monkeypatch: pytest.MonkeyPatch, name: str) -> list[str]:
    """Replace a module function with a wrapper that records its calls."""
    calls = []
    original = getattr(nlm_module, name)

    def spy(*args, **kwargs):
        calls.append(name)
        return original(*args, **kwargs)

    monkeypatch.setattr(nlm_module, name, spy)
    return calls


def noisy_batch(device: str) -> torch.Tensor:
    """Two different noisy uint8 images of shape (2, 3, 64, 80)."""
    return torch.stack(
        [
            torch.from_numpy(add_noise(clean_image(64, 80), sigma=10, seed=0)),
            torch.from_numpy(add_noise(clean_image(64, 80, bright=True), sigma=20, seed=1)),
        ]
    ).to(device)


def opencv_per_image(images: torch.Tensor) -> torch.Tensor:
    """Denoise each image of a uint8 batch through the numpy path, which calls OpenCV."""
    return torch.stack([torch.from_numpy(non_local_means(image.cpu().numpy(), h=10.0)) for image in images])


@requires_triton
def test_cuda_tensor_uses_triton_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    triton_calls = spy_on(monkeypatch, "nlm_lab_triton")
    opencv_calls = spy_on(monkeypatch, "_nlm_opencv")

    non_local_means(torch.zeros((3, 32, 32), dtype=torch.uint8, device="cuda"))

    assert triton_calls and not opencv_calls


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_cuda_tensor_without_triton_uses_opencv(dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(nlm_module, "nlm_lab_triton", None)
    images = noisy_batch("cuda")

    denoised = non_local_means(images.to(dtype), h=10.0)

    assert denoised.device.type == "cuda"
    assert denoised.dtype == dtype
    torch.testing.assert_close(denoised.cpu(), opencv_per_image(images).to(dtype), atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_cpu_tensor_uses_opencv(dtype: torch.dtype) -> None:
    images = noisy_batch("cpu")

    denoised = non_local_means(images.to(dtype), h=10.0)

    assert denoised.dtype == dtype
    torch.testing.assert_close(denoised, opencv_per_image(images).to(dtype), atol=0, rtol=0)


def test_cpu_float32_tensor_is_rounded_for_opencv() -> None:
    images = noisy_batch("cpu")
    # +0.3 rounds back to the original whole numbers
    fractional = images.float().add_(0.3).clamp_(max=255)

    denoised = non_local_means(fractional, h=10.0)

    torch.testing.assert_close(denoised, opencv_per_image(images).float(), atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_smaller_than_border_uses_opencv(device: str) -> None:
    # the default Triton mirror padding is 21 // 2 + 7 // 2 = 13 pixels, so 13 rows are too few for it
    image = torch.from_numpy(add_noise(clean_image(13, 40), sigma=10)).to(device)

    denoised = non_local_means(image, h=10.0)

    assert denoised.device == image.device
    torch.testing.assert_close(denoised.cpu(), opencv_per_image(image[None].cpu())[0], atol=0, rtol=0)
