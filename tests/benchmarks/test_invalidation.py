"""Recalculate a whole chain, where every completed node invalidates all that follow it."""

import logging
from itertools import count

import pytest

from tests.perf import chain


@pytest.mark.parametrize("length", [100, 500, 1_000])
def test_recompute_chain(benchmark, caplog, length):
    """Time the run only; the input change that makes the chain stale is in setup."""
    # pytest.ini captures DEBUG, and the engine logs the set of computed nodes at
    # every step. Formatting it is quadratic and would swamp what is measured.
    caplog.set_level(logging.INFO, logger="loman.computeengine")
    comp = chain(length)
    comp.compute_all()
    inputs = count(1)

    def invalidate():
        """Change the input before every timed call."""
        comp.insert("x0", next(inputs))

    benchmark.pedantic(comp.compute_all, setup=invalidate, rounds=10)
    assert comp.value(f"x{length - 1}") == comp.value("x0") + length - 1
