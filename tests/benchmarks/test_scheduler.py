"""Measure scheduling when many independent nodes can run at once."""

import logging
from itertools import count

import pytest

from tests.perf import fan_out


@pytest.mark.parametrize("width", [100, 1_000])
def test_recompute_fan_out(benchmark, caplog, width):
    """Time a wide batch, excluding input invalidation as in the chain benchmark."""
    caplog.set_level(logging.INFO, logger="loman.computeengine")
    comp = fan_out(width)
    comp.compute_all()
    inputs = count(2)

    def invalidate():
        """Make all leaves runnable again."""
        comp.insert("x", next(inputs))

    benchmark.pedantic(comp.compute_all, setup=invalidate, rounds=10)
    expected = comp.value("x") + 1
    assert all(comp.value(f"n{i}") == expected for i in range(width))
