"""Request many targets at once when they all depend on the same pending chain."""

from itertools import count

import pytest

from tests.perf import chain

DEPTH = 100


@pytest.mark.parametrize("width", [10, 100, 1_000])
def test_targeted_multiple(benchmark, width):
    """Recompute every leaf of a shared chain, with invalidation outside the timed call."""
    comp = chain(DEPTH)
    for i in range(width):
        comp.add_node(f"n{i}", lambda p: p + 1, kwds={"p": f"x{DEPTH - 1}"})
    targets = [f"n{i}" for i in range(width)]
    inputs = count(2)

    def invalidate():
        """Make the whole chain pending again before every timed or profiled call."""
        comp.insert("x0", next(inputs))

    benchmark.pedantic(comp.compute, args=(targets,), setup=invalidate, rounds=10)
    assert comp.value(targets) == [comp.value("x0") + DEPTH] * width
