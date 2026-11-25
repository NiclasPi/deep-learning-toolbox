import sys
import types
from typing import Iterator

import pytest

from dltoolbox.custom_ops import load_kernels

# Tests: whether load_kernels() imports the kernels.
# Can't test: CUDA falling back to the reference, since loaded kernels stay registered for the process.
# Covered by: running the op tests with DLTOOLBOX_DISABLE_KERNELS=1.


@pytest.fixture
def uncached_load_kernels() -> Iterator[None]:
    """Clear the cached result of load_kernels() before and after the test."""
    load_kernels.cache_clear()
    yield
    load_kernels.cache_clear()


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_honors_disable_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLTOOLBOX_DISABLE_KERNELS", "1")

    assert load_kernels() is False


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_tolerates_missing_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DLTOOLBOX_DISABLE_KERNELS", raising=False)
    monkeypatch.setitem(sys.modules, "dltoolbox_kernels", None)  # makes `import dltoolbox_kernels` raise ImportError

    assert load_kernels() is False


@pytest.mark.usefixtures("uncached_load_kernels")
def test_load_kernels_keeps_first_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DLTOOLBOX_DISABLE_KERNELS", "1")
    load_kernels()
    monkeypatch.delenv("DLTOOLBOX_DISABLE_KERNELS")
    # stand-in package, so that an uncached call would succeed whether or not the kernels are installed
    monkeypatch.setitem(sys.modules, "dltoolbox_kernels", types.ModuleType("dltoolbox_kernels"))

    assert load_kernels() is False
