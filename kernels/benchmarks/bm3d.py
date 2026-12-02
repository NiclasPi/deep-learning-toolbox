"""Benchmark of C-BM3D on CUDA: ``bm3d()`` end to end and each op, for the fast and exact kernels.

Run from the repository root with the kernels installed (``uv sync --extra cu128 --extra kernels``)::

    .venv/bin/python kernels/benchmarks/bm3d.py --input-shapes "(512, 512)" "(16, 256, 256)"

Prints a table of per-sample times in milliseconds as mean ± std, and the end-to-end throughput in
megapixels per second from the mean. Shapes are ``(H, W)`` or ``(B, H, W)`` with 3 color channels implied,
default ``(512, 512)``. The PyTorch reference on CUDA is measured for the first shape only, unless ``--skip-reference``.

For each shape, ``--num-samples`` N inputs are created upfront on the GPU: one synthetic image (sinusoid,
gradient and checkerboard) with Gaussian noise of standard deviation 25, seeded 0 to N - 1. Each measured
call (end to end and each op) runs one unmeasured warmup pass over the N samples, then ``--measured-rounds``
R passes, each over the samples in a new shuffled order. Mean and std are over the R * N single-call times.
"""

import argparse
import ast
import contextlib
import random
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TypeVar

import torch

from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters import bm3d as bm3d_module
from dltoolbox.images.filters._bm3d_constants import NORMAL_PROFILE, OPPONENT_MATRIX, channel_sigmas, to_float32_tensor
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match, bm3d_hard_threshold, bm3d_wiener
from dltoolbox.utils import print_table

SIGMA = 25.0
DEFAULT_SHAPE = "(512, 512)"
OPS = (bm3d_block_match, bm3d_hard_threshold, bm3d_wiener)

T = TypeVar("T")


def parse_shape(text: str) -> tuple[int, int, int]:
    """Parse ``"(H, W)"`` or ``"(B, H, W)"`` into ``(B, H, W)``; the batch size defaults to 1."""
    try:
        shape = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        shape = None
    if not (isinstance(shape, tuple) and len(shape) in (2, 3) and all(isinstance(d, int) and d > 0 for d in shape)):
        raise argparse.ArgumentTypeError(f'invalid shape {text!r}, expected "(H, W)" or "(B, H, W)"')
    return shape if len(shape) == 3 else (1, *shape)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def noisy_images(count: int, batch: int, height: int, width: int) -> list[torch.Tensor]:
    """``count`` float32 RGB batches (B, 3, H, W) in [0, 255] on CUDA: one clean image, noise seeded 0 to ``count - 1``."""
    yy, xx = torch.meshgrid(
        torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij"
    )
    clean = torch.stack(
        [
            128 + 100 * torch.sin(xx / 17) * torch.cos(yy / 23),
            xx * 255 / width,
            torch.where((xx // 32 + yy // 32) % 2 == 0, 200.0, 50.0),
        ]
    )
    return [
        (clean + torch.randn((batch, 3, height, width), generator=torch.Generator().manual_seed(seed)) * SIGMA)
        .clamp(0, 255)
        .cuda()
        for seed in range(count)
    ]


@contextlib.contextmanager
def reference_ops() -> Iterator[None]:
    """Make ``bm3d()`` call the PyTorch references even though the kernels are registered."""
    originals = {op._name: getattr(bm3d_module, op._name) for op in OPS}
    try:
        for op in OPS:
            setattr(bm3d_module, op._name, op._init_fn)
        yield
    finally:
        for name, original in originals.items():
            setattr(bm3d_module, name, original)


def sample_times_ms(fn: Callable[[T], object], samples: Sequence[T], rounds: int) -> torch.Tensor:
    """Single-call times of ``fn`` in milliseconds, ``rounds * len(samples)`` of them.

    One unmeasured warmup pass over ``samples``, then ``rounds`` passes, each in a new shuffled order (seeded).
    Each call is bracketed by CUDA synchronizations.
    """
    for sample in samples:
        fn(sample)
    order = list(range(len(samples)))
    shuffler = random.Random(0)
    times = []
    for _ in range(rounds):
        shuffler.shuffle(order)
        for index in order:
            torch.cuda.synchronize()
            start = time.perf_counter()
            fn(samples[index])
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1e3)
    return torch.tensor(times, dtype=torch.float64)


def mean_std(times: torch.Tensor) -> str:
    return f"{times.mean().item():.2f} ± {times.std().item():.2f}"


@dataclass
class StageInputs:
    """Inputs of the four op calls of ``bm3d()`` with border "clip", for one sample."""

    yuv: torch.Tensor
    luma: torch.Tensor
    indices_hard: torch.Tensor
    basic: torch.Tensor
    basic_luma: torch.Tensor
    indices_wiener: torch.Tensor


def stage_timings(images: Sequence[torch.Tensor], exact: bool, rounds: int) -> dict[str, torch.Tensor]:
    """Single-call times of the four op calls of ``bm3d()`` with border "clip", each on the inputs it gets there."""
    m = bm3d_module
    profile = NORMAL_PROFILE
    sigmas = channel_sigmas((SIGMA,) * 3)
    hard_args = (*m._transforms(profile.hard), *[profile.lambda_3d * s for s in sigmas], exact)
    wiener_args = (*m._transforms(profile.wiener), *[s * s for s in sigmas], exact)

    def stage_inputs(image: torch.Tensor) -> StageInputs:
        yuv = m._mix_channels(image, to_float32_tensor(OPPONENT_MATRIX, image.device)).contiguous()
        luma = yuv[:, 0].contiguous()
        indices_hard = m._match(luma, profile.hard, 0, exact)
        basic = m.bm3d_hard_threshold(yuv, indices_hard, *hard_args)
        basic_luma = basic[:, 0].contiguous()
        indices_wiener = m._match(basic_luma, profile.wiener, 0, exact)
        return StageInputs(yuv, luma, indices_hard, basic, basic_luma, indices_wiener)

    inputs = [stage_inputs(image) for image in images]
    return {
        "match 1": sample_times_ms(lambda s: m._match(s.luma, profile.hard, 0, exact), inputs, rounds),
        "hard": sample_times_ms(lambda s: m.bm3d_hard_threshold(s.yuv, s.indices_hard, *hard_args), inputs, rounds),
        "match 2": sample_times_ms(lambda s: m._match(s.basic_luma, profile.wiener, 0, exact), inputs, rounds),
        "wiener": sample_times_ms(
            lambda s: m.bm3d_wiener(s.yuv, s.basic, s.indices_wiener, *wiener_args), inputs, rounds
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--input-shapes",
        nargs="+",
        type=parse_shape,
        default=[parse_shape(DEFAULT_SHAPE)],
        metavar="SHAPE",
        help='RGB input shapes "(H, W)" or "(B, H, W)", the channel dimension is always 3 (default: %(default)s)',
    )
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        default=8,
        metavar="N",
        help="noisy inputs created upfront per shape, each with its own noise seed (default: %(default)s)",
    )
    parser.add_argument(
        "--measured-rounds",
        type=positive_int,
        default=10,
        metavar="R",
        help="measured passes over the shuffled samples, after one warmup pass (default: %(default)s)",
    )
    parser.add_argument(
        "--skip-reference",
        action="store_true",
        default=False,
        help="skip the PyTorch reference on CUDA, otherwise measured for the first shape",
    )
    args = parser.parse_args()
    if not torch.cuda.is_available() or not load_kernels():
        raise SystemExit("Needs CUDA and the dltoolbox-kernels package")

    print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    print(f"{args.num_samples} samples x {args.measured_rounds} rounds, times in ms as mean ± std per sample")
    columns = ["input", "variant", "end to end (ms)", "Mpx/s", "match 1", "hard", "match 2", "wiener"]
    rows = []
    for index, (batch, height, width) in enumerate(args.input_shapes):
        name = f"{height}x{width}" if batch == 1 else f"{batch} x {height}x{width}"
        images = noisy_images(args.num_samples, batch, height, width)
        megapixels = batch * height * width / 1e6
        variants = [("fast", False), ("exact", True)]
        if index == 0 and not args.skip_reference:
            variants.append(("reference", True))
        for variant, exact in variants:
            with reference_ops() if variant == "reference" else contextlib.nullcontext():
                total = sample_times_ms(
                    lambda image, exact=exact: bm3d_module.bm3d(image, SIGMA, deterministic=exact),
                    images,
                    args.measured_rounds,
                )
                stages = stage_timings(images, exact, args.measured_rounds)
            row = [name, variant, mean_std(total), f"{megapixels / total.mean().item() * 1e3:.1f}"]
            row += [mean_std(stages[stage]) for stage in columns[4:]]
            rows.append(row)
        del images
        torch.cuda.empty_cache()
    print(print_table(columns, rows))


if __name__ == "__main__":
    main()
