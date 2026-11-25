"""CUDA kernels for dltoolbox, registered with the PyTorch dispatcher on import.

Import dltoolbox rather than this package: dltoolbox defines the op schemas and imports this
package when it is installed, which adds the CUDA implementations to those ops.
"""

from pathlib import Path

import torch

torch.ops.load_library(Path(__file__).with_name("libdltoolbox_kernels_ops.so"))
