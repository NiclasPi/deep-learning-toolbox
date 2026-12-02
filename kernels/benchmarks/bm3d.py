"""Benchmark of C-BM3D on CUDA: ``bm3d()`` end to end and each op, for the fast and exact kernels.

Run from the repository root with the kernels installed (``uv sync --extra cu128 --extra kernels``)::

    .venv/bin/python kernels/benchmarks/bm3d.py --input-shapes "(512, 512)" "(16, 256, 256)"

Prints a table of median times in milliseconds and the end-to-end throughput in megapixels
per second. Shapes are ``(H, W)`` or ``(B, H, W)`` with 3 color channels implied, default ``(512, 512)``.
The PyTorch reference on CUDA is measured for the first shape only. Inputs are a
synthetic image (sinusoid, gradient and checkerboard) with Gaussian noise of standard deviation 25.
"""

import argparse
import ast
import contextlib
from collections.abc import Callable, Iterator

import torch
import torch.utils.benchmark as benchmark

from dltoolbox.custom_ops import load_kernels
from dltoolbox.images.filters import bm3d as bm3d_module
from dltoolbox.images.filters._bm3d_constants import NORMAL_PROFILE, OPPONENT_MATRIX, channel_sigmas, to_float32_tensor
from dltoolbox.images.filters._bm3d_ops import bm3d_block_match, bm3d_hard_threshold, bm3d_wiener
from dltoolbox.utils import print_table

SIGMA = 25.0
DEFAULT_SHAPE = "(512, 512)"
OPS = (bm3d_block_match, bm3d_hard_threshold, bm3d_wiener)


def parse_shape(text: str) -> tuple[int, int, int]:
    """Parse ``"(H, W)"`` or ``"(B, H, W)"`` into ``(B, H, W)``; the batch size defaults to 1."""
    try:
        shape = ast.literal_eval(text)
    except (ValueError, SyntaxError):
        shape = None
    if not (isinstance(shape, tuple) and len(shape) in (2, 3) and all(isinstance(d, int) and d > 0 for d in shape)):
        raise argparse.ArgumentTypeError(f'invalid shape {text!r}, expected "(H, W)" or "(B, H, W)"')
    return shape if len(shape) == 3 else (1, *shape)


def noisy_image(batch: int, height: int, width: int) -> torch.Tensor:
    """Float32 RGB batch (B, 3, H, W) in [0, 255] on CUDA."""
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
    noise = torch.randn((batch, 3, height, width), generator=torch.Generator().manual_seed(0)) * SIGMA
    return (clean + noise).clamp(0, 255).cuda()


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


def median_ms(fn: Callable[[], object]) -> float:
    return benchmark.Timer("fn()", globals={"fn": fn}).blocked_autorange(min_run_time=1.0).median * 1e3


def stage_timings(image: torch.Tensor, exact: bool) -> dict[str, float]:
    """Median times of the four op calls of ``bm3d()`` with border "clip", each on the inputs it gets there."""
    m = bm3d_module
    profile = NORMAL_PROFILE
    sigmas = channel_sigmas((SIGMA,) * 3)
    yuv = m._mix_channels(image, to_float32_tensor(OPPONENT_MATRIX, image.device)).contiguous()
    luma = yuv[:, 0].contiguous()
    hard_args = (*m._transforms(profile.hard), *[profile.lambda_3d * s for s in sigmas], exact)
    wiener_args = (*m._transforms(profile.wiener), *[s * s for s in sigmas], exact)

    indices_hard = m._match(luma, profile.hard, 0, exact)
    basic = m.bm3d_hard_threshold(yuv, indices_hard, *hard_args)
    basic_luma = basic[:, 0].contiguous()
    indices_wiener = m._match(basic_luma, profile.wiener, 0, exact)
    return {
        "match 1": median_ms(lambda: m._match(luma, profile.hard, 0, exact)),
        "hard": median_ms(lambda: m.bm3d_hard_threshold(yuv, indices_hard, *hard_args)),
        "match 2": median_ms(lambda: m._match(basic_luma, profile.wiener, 0, exact)),
        "wiener": median_ms(lambda: m.bm3d_wiener(yuv, basic, indices_wiener, *wiener_args)),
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
    args = parser.parse_args()
    if not torch.cuda.is_available() or not load_kernels():
        raise SystemExit("Needs CUDA and the dltoolbox-kernels package")

    print(f"GPU: {torch.cuda.get_device_name()}, torch {torch.__version__}, CUDA {torch.version.cuda}")
    columns = ["input", "variant", "end to end (ms)", "Mpx/s", "match 1", "hard", "match 2", "wiener"]
    rows = []
    for index, (batch, height, width) in enumerate(args.input_shapes):
        name = f"{height}x{width}" if batch == 1 else f"{batch} x {height}x{width}"
        image = noisy_image(batch, height, width)
        megapixels = batch * height * width / 1e6
        variants = [("fast", False), ("exact", True)] + ([("reference", True)] if index == 0 else [])
        for variant, exact in variants:
            with reference_ops() if variant == "reference" else contextlib.nullcontext():
                total = median_ms(lambda image=image, exact=exact: bm3d_module.bm3d(image, SIGMA, deterministic=exact))
                stages = stage_timings(image, exact)
            row = [name, variant, f"{total:.2f}", f"{megapixels / total * 1e3:.1f}"]
            row += [f"{stages[stage]:.2f}" for stage in columns[4:]]
            rows.append(row)
        del image
        torch.cuda.empty_cache()
    print(print_table(columns, rows))


if __name__ == "__main__":
    main()
