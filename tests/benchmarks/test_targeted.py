"""Hold the dependency path constant while the number of unrelated leaves grows."""

from itertools import count

import pytest

from loman.nodekey import to_nodekey
from tests.perf import fan_out

pytestmark = pytest.mark.parametrize("width", [100, 1_000, 10_000])


def test_targeted_plan(benchmark, width):
    """Plan one pending leaf without executing it."""
    comp = fan_out(width)
    plan = benchmark.pedantic(comp.plan, args=("n0",), rounds=10)
    assert plan.is_feasible
    assert plan.execution_order == (to_nodekey("n0"),)


def test_targeted_current(benchmark, width):
    """Request a leaf whose value is already current."""
    comp = fan_out(width)
    comp.compute("n0")
    benchmark.pedantic(comp.compute, args=("n0",), rounds=10)
    assert comp.value("n0") == 2


def test_targeted_recompute(benchmark, width):
    """Time computation separately from input changes and invalidation."""
    comp = fan_out(width)
    comp.compute("n0")
    inputs = count(2)

    def invalidate():
        """Change the input before every timed or profiled call."""
        comp.insert("x", next(inputs))

    benchmark.pedantic(comp.compute, args=("n0",), setup=invalidate, rounds=10)
    assert comp.value("n0") == comp.value("x") + 1


def test_targeted_plan_last(benchmark, width):
    """Include the worst insertion position when preserving graph order."""
    comp = fan_out(width)
    target = f"n{width - 1}"
    plan = benchmark.pedantic(comp.plan, args=(target,), rounds=10)
    assert plan.is_feasible
    assert plan.execution_order == (to_nodekey(target),)
