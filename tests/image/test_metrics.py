import numpy as np
import pytest
import torch

from dltoolbox.images.metrics import psnr

BACKENDS = ["numpy", "torch"]


def _to_backend(array: np.ndarray, backend: str) -> np.ndarray | torch.Tensor:
    return array if backend == "numpy" else torch.from_numpy(array)


@pytest.mark.parametrize("backend", BACKENDS)
def test_known_value_matches_formula(backend):
    estimate = np.zeros((3, 4, 4), dtype=np.uint8)
    clean = np.full((3, 4, 4), 10, dtype=np.uint8)

    result = psnr(_to_backend(estimate, backend), _to_backend(clean, backend))

    assert result == pytest.approx(10 * np.log10(255**2 / 100))


@pytest.mark.parametrize("backend", BACKENDS)
def test_uint8_difference_does_not_wrap_around(backend):
    # An error of 20 squares to 400, which overflows uint8 if computed without a float cast.
    low = np.zeros((3, 4, 4), dtype=np.uint8)
    high = np.full((3, 4, 4), 20, dtype=np.uint8)
    expected = 10 * np.log10(255**2 / 400)

    assert psnr(_to_backend(low, backend), _to_backend(high, backend)) == pytest.approx(expected)
    assert psnr(_to_backend(high, backend), _to_backend(low, backend)) == pytest.approx(expected)


def test_numpy_and_torch_agree():
    clean = np.arange(48, dtype=np.float32).reshape(3, 4, 4)
    estimate = clean + 3.0

    numpy_result = psnr(estimate, clean)
    torch_result = psnr(torch.from_numpy(estimate), torch.from_numpy(clean))

    assert numpy_result == pytest.approx(torch_result)


@pytest.mark.parametrize("backend", BACKENDS)
def test_larger_error_gives_lower_psnr(backend):
    clean = np.full((3, 4, 4), 100, dtype=np.uint8)
    small_error = np.full((3, 4, 4), 105, dtype=np.uint8)
    large_error = np.full((3, 4, 4), 120, dtype=np.uint8)

    small = psnr(_to_backend(small_error, backend), _to_backend(clean, backend))
    large = psnr(_to_backend(large_error, backend), _to_backend(clean, backend))

    assert small > large


@pytest.mark.parametrize("backend", BACKENDS)
def test_identical_inputs_return_inf(backend):
    image = np.arange(48, dtype=np.uint8).reshape(3, 4, 4)

    with np.errstate(divide="ignore"):
        result = psnr(_to_backend(image, backend), _to_backend(image.copy(), backend))

    assert result == float("inf")


@pytest.mark.parametrize("backend", BACKENDS)
def test_swapping_arguments_gives_same_value(backend):
    estimate = np.arange(48, dtype=np.uint8).reshape(3, 4, 4)
    clean = (estimate // 2).astype(np.uint8)

    forward = psnr(_to_backend(estimate, backend), _to_backend(clean, backend))
    backward = psnr(_to_backend(clean, backend), _to_backend(estimate, backend))

    assert forward == pytest.approx(backward)


def test_mixed_backends_raise_type_error():
    numpy_image = np.zeros((3, 4, 4), dtype=np.uint8)
    torch_image = torch.zeros((3, 4, 4), dtype=torch.uint8)

    with pytest.raises(TypeError):
        psnr(numpy_image, torch_image)  # type: ignore
