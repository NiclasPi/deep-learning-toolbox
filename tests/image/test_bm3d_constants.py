import numpy as np
import pytest
import torch

from dltoolbox.images.filters._bm3d_constants import (
    OPPONENT_INVERSE,
    OPPONENT_MATRIX,
    bior15_analysis_matrix,
    bior15_matrices,
    bior15_synthesis_matrix,
    channel_sigmas,
    dct_matrix,
    fold_sum,
    haar_forward,
    haar_inverse,
    kaiser_window,
    pad_symmetric,
    reference_positions,
    sequential_sum,
    ssd_rows_then_total,
    to_float32_tensor,
    transform_2d,
)

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")

HAAR_SIZES = [1, 2, 4, 8, 16, 32]

# [IPOL] section 4.4, top-left quarter of the 8x8 Kaiser window with beta = 2
LEBRUN_KAISER_QUARTER = np.array(
    [
        [0.1924, 0.2989, 0.3846, 0.4325],
        [0.2989, 0.4642, 0.5974, 0.6717],
        [0.3846, 0.5974, 0.7688, 0.8644],
        [0.4325, 0.6717, 0.8644, 0.9718],
    ]
)


def random_patches(shape: tuple[int, ...], *, seed: int = 0) -> torch.Tensor:
    """Float32 values in [0, 255) on the CPU."""
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed)) * 255


def test_dct_matrix_is_orthonormal() -> None:
    m = dct_matrix(8)

    np.testing.assert_allclose(m @ m.T, np.eye(8), atol=1e-12)


def test_bior15_inverse_reconstructs() -> None:
    forward, inverse = bior15_matrices(8)

    np.testing.assert_allclose(forward @ inverse, np.eye(8), atol=1e-12)


def test_bior15_first_basis_vector_is_constant() -> None:
    forward, _ = bior15_matrices(8)

    np.testing.assert_allclose(forward[0], np.full(8, forward[0, 0]), atol=1e-12)


def test_bior15_forward_is_analysis_with_unit_norm_rows() -> None:
    forward, _ = bior15_matrices(8)
    analysis = bior15_analysis_matrix(8)

    np.testing.assert_allclose(np.linalg.norm(forward, axis=1), np.ones(8), atol=1e-12)
    np.testing.assert_allclose(forward * np.linalg.norm(analysis, axis=1, keepdims=True), analysis, atol=1e-12)


def test_bior15_synthesis_filters_match_inverse() -> None:
    inverse = np.linalg.inv(bior15_analysis_matrix(8))

    np.testing.assert_allclose(bior15_synthesis_matrix(8), inverse, atol=1e-12)


@pytest.mark.parametrize("size", [3, 6, 0])
def test_bior15_rejects_non_power_of_two(size: int) -> None:
    with pytest.raises(ValueError, match="power of two"):
        bior15_matrices(size)


def test_kaiser_window_matches_lebrun_table() -> None:
    window = kaiser_window(8, 2.0)
    expected = np.block(
        [
            [LEBRUN_KAISER_QUARTER, LEBRUN_KAISER_QUARTER[:, ::-1]],
            [LEBRUN_KAISER_QUARTER[::-1], LEBRUN_KAISER_QUARTER[::-1, ::-1]],
        ]
    )

    np.testing.assert_allclose(window, expected, atol=5e-5)


def test_opponent_inverse_inverts() -> None:
    np.testing.assert_allclose(OPPONENT_MATRIX @ OPPONENT_INVERSE, np.eye(3), atol=1e-12)


def test_channel_sigmas_for_equal_rgb_noise() -> None:
    np.testing.assert_allclose(channel_sigmas((25.0, 25.0, 25.0)), [25 / np.sqrt(3)] * 3, rtol=1e-12)


@pytest.mark.parametrize("margin", [0, 19])
@pytest.mark.parametrize("size", range(8, 41))
def test_reference_positions_cover_image(size: int, margin: int) -> None:
    positions = reference_positions(size, margin, patch_size=8, step=3)

    covered = np.zeros(size, dtype=bool)
    for position in positions:
        covered[position - margin : position - margin + 8] = True
    assert covered.all()
    assert positions[-1] == margin + size - 8
    assert all(a < b for a, b in zip(positions, positions[1:]))


def test_reference_positions_rejects_small_size() -> None:
    with pytest.raises(ValueError, match="smaller than the patch size"):
        reference_positions(7, 0, patch_size=8, step=3)


@pytest.mark.parametrize("margin", [0, 3, 5, 6, 13, 19])
def test_pad_symmetric_matches_numpy(margin: int) -> None:
    x = random_patches((2, 5, 6))

    padded = pad_symmetric(x, margin)

    expected = np.pad(x.numpy(), ((0, 0), (margin, margin), (margin, margin)), mode="symmetric")
    np.testing.assert_array_equal(padded.numpy(), expected)


@pytest.mark.parametrize("name", ["dct", "bior1.5"])
def test_transform_2d_matches_matmul(name: str) -> None:
    forward = dct_matrix(8) if name == "dct" else bior15_matrices(8)[0]
    patches = random_patches((50, 8, 8))

    actual = transform_2d(patches, to_float32_tensor(forward, "cpu"))

    expected = forward @ patches.double().numpy() @ forward.T
    np.testing.assert_allclose(actual.double().numpy(), expected, atol=1e-4 * 255 * 8)


@pytest.mark.parametrize("size", HAAR_SIZES)
def test_haar_reconstructs(size: int) -> None:
    x = random_patches((10, size, 3))

    reconstructed = haar_inverse(haar_forward(x, dim=1), dim=1)

    torch.testing.assert_close(reconstructed, x, atol=1e-4 * 255, rtol=0)


@pytest.mark.parametrize("size", HAAR_SIZES)
def test_haar_preserves_energy(size: int) -> None:
    x = random_patches((10, size))

    coefficients = haar_forward(x, dim=1)

    torch.testing.assert_close((coefficients.double() ** 2).sum(1), (x.double() ** 2).sum(1), rtol=1e-4, atol=0)


def test_haar_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError, match="power of two"):
        haar_forward(torch.zeros(3), dim=0)


def test_ssd_rows_then_total_matches_float64() -> None:
    a, b = random_patches((50, 8, 8), seed=1), random_patches((50, 8, 8), seed=2)

    actual = ssd_rows_then_total(a, b)

    expected = ((a.double() - b.double()) ** 2).sum((-2, -1))
    torch.testing.assert_close(actual.double(), expected, rtol=1e-4, atol=0)


def test_sequential_sum_matches_float64() -> None:
    x = random_patches((64, 30))

    torch.testing.assert_close(sequential_sum(x, dim=0).double(), x.double().sum(0), rtol=1e-4, atol=0)


@pytest.mark.parametrize("size", HAAR_SIZES)
def test_fold_sum_matches_float64(size: int) -> None:
    x = random_patches((size, 30))

    torch.testing.assert_close(fold_sum(x, dim=0).double(), x.double().sum(0), rtol=1e-4, atol=0)


def test_fold_sum_rejects_non_power_of_two() -> None:
    with pytest.raises(ValueError, match="power of two"):
        fold_sum(torch.zeros(3), dim=0)


# Tests: the exact-order primitives give the same bits on CPU and CUDA.
# Can't test: other GPUs or CPU instruction sets than the local ones.
# Covered by: the kernel tests compare the reference on the CPU with the CUDA kernels.
@requires_cuda
@pytest.mark.parametrize(
    "primitive",
    [
        lambda x, m: transform_2d(x, m),
        lambda x, m: haar_forward(x, dim=0),
        lambda x, m: haar_inverse(x, dim=0),
        lambda x, m: ssd_rows_then_total(x, x.flip(0)),
        lambda x, m: sequential_sum(x, dim=0),
        lambda x, m: fold_sum(x, dim=0),
    ],
    ids=["transform_2d", "haar_forward", "haar_inverse", "ssd_rows_then_total", "sequential_sum", "fold_sum"],
)
def test_primitives_are_bit_identical_on_cpu_and_cuda(primitive) -> None:
    x = random_patches((16, 8, 8))
    matrix = bior15_matrices(8)[0]

    on_cpu = primitive(x, to_float32_tensor(matrix, "cpu"))
    on_cuda = primitive(x.cuda(), to_float32_tensor(matrix, "cuda")).cpu()

    torch.testing.assert_close(on_cuda, on_cpu, atol=0, rtol=0)
