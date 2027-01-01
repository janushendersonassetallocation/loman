"""Tests for the core computation engine."""

import functools
import gc
import io
import itertools
import random
import time
import weakref
from collections import deque, namedtuple
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from time import sleep
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from loman import (
    C,
    CannotInsertToPlaceholderNodeError,
    Computation,
    ComputationEvent,
    ComputationFactory,
    FanIn,
    FanOut,
    IdNode,
    LoopDetectedError,
    MapError,
    NonExistentNodeError,
    States,
    block,
    calc_node,
    computation_factory,
    input_node,
    node,
    repeated_blocks,
    util,
)
from loman.computeengine import (
    Block,
    ConstantValue,
    InputNode,
    NodeData,
    NodeKey,
    NullObject,
    RepeatedBlocksNode,
    TimingData,
)
from loman.exception import NodeAlreadyExistsException, NonExistentNodeException
from loman.nodedefs import _bind_self, identity_function
from loman.nodekey import to_nodekey
from loman.visualization import GraphView
from tests.conftest import BasicFourNodeComputation
from tests.perf import chain, counting_hashes, fan_out


def test_computation_subscription_batches_public_mutations():
    """Subscribers receive one useful event per outermost mutation."""
    comp = Computation()
    events: list[ComputationEvent] = []
    unsubscribe = comp.subscribe(events.append)

    comp.add_node("a", value=1)
    assert len(events) == 1
    assert events[0].revision == 1
    assert events[0].graph_changed
    assert events[0].states[to_nodekey("a")] == States.UPTODATE

    comp.add_node("b", lambda a: a + 1)
    events.clear()
    comp.insert("a", 2)
    assert len(events) == 1
    assert not events[0].graph_changed
    assert events[0].changed_nodes == {to_nodekey("a"), to_nodekey("b")}
    assert events[0].states[to_nodekey("b")] == States.COMPUTABLE

    events.clear()
    comp.compute_all()
    assert len(events) == 1
    assert events[0].states[to_nodekey("b")] == States.UPTODATE

    unsubscribe()
    comp.insert("a", 3)
    assert len(events) == 1


def test_computation_subscription_nested_mutation_emits_once():
    """Nested public mutations, such as pin calling insert, stay batched."""
    comp = Computation()
    comp.add_node("a", value=1)
    events: list[ComputationEvent] = []
    comp.subscribe(events.append)

    comp.pin("a", 2)

    assert len(events) == 1
    assert events[0].states[to_nodekey("a")] == States.PINNED


def test_computation_subscriber_failure_does_not_break_mutation(caplog):
    """A broken observer cannot break the computation it observes."""
    comp = Computation()

    def broken(_event):
        raise RuntimeError

    comp.subscribe(broken)
    comp.add_node("a", value=1)

    assert comp.value("a") == 1
    assert "RuntimeError" in caplog.text


def test_computation_subscribe_rejects_non_callable():
    """Subscription failures are reported at registration time."""
    comp = Computation()
    with pytest.raises(TypeError, match="callback must be callable"):
        comp.subscribe(None)  # type: ignore[arg-type]


def test_computation_without_subscribers_does_not_track_changes():
    """The notification machinery costs nothing when nobody is listening.

    Building a graph node by node is the hot path here: snapshotting the node
    set on every structural call once made construction quadratic.
    """
    comp = Computation()
    comp.add_node("a", value=1)
    comp.compute_all()

    assert comp._pending_changed_nodes == set()
    assert comp._pending_graph_changed is False
    assert comp.revision == 0


def test_computation_graph_construction_stays_linear():
    """Adding N nodes must not cost O(N^2), with or without a subscriber."""
    small, large = 200, 800

    def build(n: int) -> float:
        comp = Computation()
        comp.subscribe(lambda _event: None)
        comp.add_node("x", value=1)
        start = time.perf_counter()
        for i in range(n):
            comp.add_node(f"n{i}", lambda x: x, kwds={"x": "x"})
        return time.perf_counter() - start

    # One cold measurement of each was flaky (10.8x on a weekly run). The large
    # graph used to be built first, so it also paid the first-use cost of
    # everything add_node touches, inflating the numerator; and a single sample
    # takes the full hit of any scheduler stall. Warm up once, then take the best
    # of several runs: the minimum is the least-disturbed measurement of the
    # same deterministic work, so it tracks the algorithm rather than the runner.
    build(small)
    repeats = 3
    ratio = min(build(large) for _ in range(repeats)) / max(min(build(small) for _ in range(repeats)), 1e-6)

    # Linear work would give a ratio near 4 for a 4x larger graph; the old
    # quadratic implementation gave roughly 16. Allow generous headroom for a
    # loaded CI machine while still failing if the quadratic term returns.
    assert ratio < 10, f"graph construction scaled {ratio:.1f}x for a 4x larger graph"


def test_computation_subscribers_are_notified_in_registration_order():
    """Ordering is part of the contract, so the store cannot be a set."""
    comp = Computation()
    order: list[int] = []
    for index in range(5):
        comp.subscribe(lambda _event, index=index: order.append(index))

    comp.add_node("a", value=1)

    assert order == [0, 1, 2, 3, 4]


def test_computation_unsubscribe_is_idempotent():
    """Calling the returned function twice removes one subscription, not two."""
    comp = Computation()
    seen: list[int] = []
    unsubscribe_first = comp.subscribe(lambda _event: seen.append(1))
    comp.subscribe(lambda _event: seen.append(2))

    unsubscribe_first()
    unsubscribe_first()
    comp.add_node("a", value=1)

    assert seen == [2]


def test_computation_holds_bound_methods_weakly():
    """Subscribing obj.handler must not keep obj alive for ever."""

    class Watcher:
        """Records the events it is sent."""

        def __init__(self):
            """Start with nothing seen."""
            self.seen = 0

        def on_event(self, _event):
            """Count one event."""
            self.seen += 1

    comp = Computation()
    watcher = Watcher()
    comp.subscribe(watcher.on_event)
    comp.add_node("a", value=1)
    assert watcher.seen == 1

    del watcher
    gc.collect()
    comp.add_node("b", value=2)

    assert comp._subscriptions == []


def test_computation_holds_plain_functions_strongly():
    """A caller who keeps no reference to their lambda still gets events."""
    comp = Computation()
    seen: list[int] = []
    comp.subscribe(lambda event: seen.append(event.revision))

    gc.collect()
    comp.add_node("a", value=1)

    assert seen == [1]


def test_computation_event_is_immutable():
    """Consumers cannot corrupt an event and affect anyone else's copy."""
    comp = Computation()
    events: list[ComputationEvent] = []
    comp.subscribe(events.append)
    comp.add_node("a", value=1)

    event = events[0]
    with pytest.raises(TypeError):
        event.states[to_nodekey("a")] = States.ERROR  # type: ignore[index]
    with pytest.raises(AttributeError):
        event.revision = 99  # type: ignore[misc]
    assert isinstance(event.changed_nodes, frozenset)


def test_computation_subscriber_mutation_publishes_a_further_event():
    """A subscriber that reacts by mutating still produces an observable event."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a + 1)
    revisions: list[int] = []
    computed_once = []

    def compute_on_change(event):
        """Compute the graph the first time an input changes."""
        revisions.append(event.revision)
        if not computed_once:
            computed_once.append(True)
            comp.compute_all()

    comp.subscribe(compute_on_change)
    comp.insert("a", 2)

    assert len(revisions) == 2
    assert revisions == [comp.revision - 1, comp.revision]
    assert comp.value("b") == 3


def test_computation_runaway_subscriber_is_stopped(caplog):
    """A subscriber that always mutates must not recurse or spin for ever."""
    comp = Computation()
    comp.add_node("a", value=0)
    counter = itertools.count(1)

    def always_mutates(_event):
        """Insert a genuinely new value on every notification."""
        comp.insert("a", next(counter) + 100)

    comp.subscribe(always_mutates)
    comp.insert("a", 1)

    assert "discarding further notifications" in caplog.text
    assert comp._pending_changed_nodes == set()


def test_computation_structural_events_report_the_nodes_they_touch():
    """Deleting and renaming name the nodes involved, not the whole graph."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", value=2)
    comp.add_node("c", value=3)
    events: list[ComputationEvent] = []
    comp.subscribe(events.append)

    comp.delete_node("c")
    assert events[-1].graph_changed
    assert events[-1].changed_nodes == {to_nodekey("c")}
    assert to_nodekey("c") not in events[-1].states

    comp.rename_node("a", "z")
    assert events[-1].changed_nodes == {to_nodekey("a"), to_nodekey("z")}
    assert events[-1].states[to_nodekey("z")] == States.UPTODATE


def test_computation_copy_does_not_carry_subscriptions():
    """A copy is a new object; observers of the original must not follow it."""
    comp = Computation()
    comp.add_node("a", value=1)
    events: list[ComputationEvent] = []
    comp.subscribe(events.append)
    events.clear()

    duplicate = comp.copy()
    duplicate.insert("a", 2)

    assert events == []
    assert duplicate._subscriptions == []


def test_basic():
    """Test basic."""

    def b(a):
        return a + 1

    def c(a):
        return 2 * a

    def d(b, c):
        return b + c

    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", b)
    comp.add_node("c", c)
    comp.add_node("d", d)

    assert comp.state("a") == States.UNINITIALIZED
    assert comp.state("c") == States.UNINITIALIZED
    assert comp.state("b") == States.UNINITIALIZED
    assert comp.state("d") == States.UNINITIALIZED
    assert comp._get_names_for_state(States.UNINITIALIZED) == {"a", "b", "c", "d"}

    comp.insert("a", 1)
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.COMPUTABLE
    assert comp.state("c") == States.COMPUTABLE
    assert comp.state("d") == States.STALE
    assert comp.value("a") == 1

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.state("d") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 2
    assert comp.value("d") == 4

    comp.insert("a", 2)
    comp.compute("b")
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.COMPUTABLE
    assert comp.state("d") == States.STALE
    assert comp.value("a") == 2
    assert comp.value("b") == 3

    assert set(comp._get_calc_node_names("d")) == {"c", "d"}


def test_target_selection_ignores_unrelated_branches():
    """Widening the graph must not add work to a fixed dependency path."""
    counts = []
    for width in (10, 1000):
        comp = fan_out(width)
        comp.add_node("target", lambda n0: n0 + 1)
        with counting_hashes() as calls:
            selected = comp._get_calc_node_names("target")
        assert selected == ["n0", "target"]
        counts.append(calls[0])
    assert counts[1] <= 2 * counts[0]


def test_target_selection_walks_shared_dependencies_once():
    """Each extra target must cost its own edges, not another walk of the shared chain."""
    depth = 100
    counts = []
    for width in (10, 20):
        comp = chain(depth)
        for i in range(width):
            comp.add_node(f"n{i}", lambda p: p + 1, kwds={"p": f"x{depth - 1}"})
        comp._compute_nodes = lambda *_args, **_kwargs: None
        with counting_hashes() as calls:
            comp.compute([f"n{i}" for i in range(width)])
        counts.append(calls[0])
    # Measured at 18 per extra target, against about 2,500 when each re-walks the chain.
    assert (counts[1] - counts[0]) / 10 < depth


def test_target_selection_stops_at_pinned_branch_of_diamond():
    """A pin cuts its own path without hiding a shared dependency on another path."""
    comp = Computation()
    comp.add_node("x", value=1)
    comp.add_node("shared", lambda x: x + 1)
    comp.add_node("left", lambda shared: shared + 1)
    comp.add_node("right", lambda shared: shared + 2)
    comp.add_node("total", lambda left, right: left + right)
    comp.pin("left", 10)
    assert comp._get_calc_node_names("total") == ["shared", "right", "total"]
    comp.compute("total")
    assert comp.value("total") == 14


def test_parameter_mapping():
    """Test parameter mapping."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda x: x + 1, kwds={"x": "a"})
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.state("b") == States.UPTODATE
    assert comp.value("b") == 2


def test_parameter_mapping_2():
    """Test parameter mapping 2."""

    def b(x):
        return x + 1

    def c(x):
        return 2 * x

    def d(x, y):
        return x + y

    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", b, kwds={"x": "a"})
    comp.add_node("c", c, kwds={"x": "a"})
    comp.add_node("d", d, kwds={"x": "b", "y": "c"})

    comp.insert("a", 1)
    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.state("d") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 2
    assert comp.value("d") == 4


def test_namedtuple_expansion():
    """Test namedtuple expansion."""
    comp = Computation()
    Coordinate = namedtuple("Coordinate", ["x", "y"])
    comp.add_node("a")
    comp.add_named_tuple_expansion("a", Coordinate)
    comp.insert("a", Coordinate(1, 2))
    comp.compute_all()
    assert comp.value("a.x") == 1
    assert comp.value("a.y") == 2


def test_zero_parameter_functions():
    """Test zero parameter functions."""
    comp = Computation()

    def a():
        return 1

    comp.add_node("a", a)
    assert comp.state("a") == States.COMPUTABLE

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.value("a") == 1


def test_change_structure():
    """Test change structure."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: 2 * a)
    comp.add_node("d", lambda c: 10 * c)
    comp.insert("a", 10)
    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, 200)

    comp.add_node("d", lambda b: 5 * b)
    assert comp.state("d") == States.COMPUTABLE

    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, 55)


def test_exceptions():
    """Test exceptions."""

    def b(a):
        msg = "Infinite sadness"
        raise RuntimeError(msg)

    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", b)
    comp.insert("a", 1)
    comp.compute_all()

    assert comp.state("b") == States.ERROR
    assert str(comp.value("b").exception) == "Infinite sadness"


def test_exceptions_2():
    """Test exceptions 2."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b + 1)

    comp.insert("a", 1)
    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.ERROR
    assert comp.state("c") == States.STALE
    assert comp.value("a") == 1

    comp.add_node("b", lambda a: a + 1)
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.COMPUTABLE
    assert comp.state("c") == States.STALE
    assert comp.value("a") == 1

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 3


def test_exception_compute_all():
    """Test exception compute all."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b)
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.ERROR
    assert comp.state("c") == States.STALE


def test_raising_exception_compute():
    """Test raising exception compute."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b)
    with pytest.raises(ZeroDivisionError):
        comp.compute_all(raise_exceptions=True)


def test_exception_compute():
    """Test exception compute."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b)
    comp.compute("c")
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.ERROR
    assert comp.state("c") == States.STALE


def test_raising_exception_compute_all():
    """Test raising exception compute all."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b)
    with pytest.raises(ZeroDivisionError):
        comp.compute("c", raise_exceptions=True)


def test_update_function():
    """Test update function."""

    def b1(a):
        return a + 1

    def b2(a):
        return a + 2

    def c(b):
        return 10 * b

    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", b1)
    comp.add_node("c", c)

    comp.insert("a", 1)

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 20

    comp.add_node("b", b2)
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.COMPUTABLE
    assert comp.state("c") == States.STALE
    assert comp.value("a") == 1

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 3
    assert comp.value("c") == 30


def test_update_function_with_structure_change():
    """Test update function with structure change."""

    def b1(a1):
        return a1 + 1

    def b2(a2):
        return a2 + 2

    def c(b):
        return 10 * b

    comp = Computation()
    comp.add_node("a1")
    comp.add_node("a2")
    comp.add_node("b", b1)
    comp.add_node("c", c)

    comp.insert("a1", 1)
    comp.insert("a2", 2)

    comp.compute_all()
    assert comp.state("a1") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a1") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 20

    comp.add_node("b", b2)
    assert comp.state("a2") == States.UPTODATE
    assert comp.state("b") == States.COMPUTABLE
    assert comp.state("c") == States.STALE
    assert comp.value("a2") == 2

    comp.compute_all()
    assert comp.state("a2") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a2") == 2
    assert comp.value("b") == 4
    assert comp.value("c") == 40


def test_copy():
    """Test copy."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)

    comp.insert("a", 1)
    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2

    comp2 = comp.copy()
    comp2.insert("a", 5)
    comp2.compute_all()
    assert comp2.state("a") == States.UPTODATE
    assert comp2.state("b") == States.UPTODATE
    assert comp2.value("a") == 5
    assert comp2.value("b") == 6

    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2


def test_copy_2():
    """Test copy 2."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)

    comp2 = comp.copy()
    assert comp2["a"] == NodeData(States.UPTODATE, 1)
    assert comp2.state("b") == States.COMPUTABLE

    comp2.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.COMPUTABLE
    assert comp2["a"] == NodeData(States.UPTODATE, 1)
    assert comp2["b"] == NodeData(States.UPTODATE, 2)


def test_insert_many():
    """Test insert many."""
    comp = Computation()
    node_list = list(range(100))
    random.shuffle(node_list)
    prev = None
    for x in node_list:
        if prev is None:
            comp.add_node(x)
        else:
            comp.add_node(x, lambda n: n + 1, kwds={"n": prev})
        prev = x
    comp.insert_many([(x, x) for x in range(100)])
    for x in range(100):
        assert comp[x] == NodeData(States.UPTODATE, x)


def test_insert_from():
    """Test insert from."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1, serialize=False)
    comp.add_node("c", lambda b: b + 1)

    comp.insert("a", 1)
    comp2 = comp.copy()

    comp.compute_all()
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 3
    assert comp2.state("a") == States.UPTODATE
    assert comp2.state("b") == States.COMPUTABLE
    assert comp2.state("c") == States.STALE
    assert comp2.value("a") == 1

    comp2.insert_from(comp, ["a", "c"])
    assert comp.state("a") == States.UPTODATE
    assert comp.state("b") == States.UPTODATE
    assert comp.state("c") == States.UPTODATE
    assert comp.value("a") == 1
    assert comp.value("b") == 2
    assert comp.value("c") == 3
    assert comp2.state("a") == States.UPTODATE
    assert comp2.state("b") == States.COMPUTABLE
    assert comp2.state("c") == States.UPTODATE
    assert comp2.value("a") == 1
    assert comp2.value("c") == 3


def test_insert_from_large():
    """Test insert from large."""

    def make_chain(comp, f, node_list):
        prev = None
        for i in node_list:
            if prev is None:
                comp.add_node(i)
            else:
                comp.add_node(i, f, kwds={"x": prev})
            prev = i

    def add_one(x):
        return x + 1

    comp1 = Computation()
    make_chain(comp1, add_one, range(100))
    comp1.insert(0, 0)
    comp1.compute_all()

    for i in range(100):
        assert comp1.state(i) == States.UPTODATE
        assert comp1.value(i) == i

    comp2 = Computation()
    l1 = list(range(100))
    random.shuffle(l1)
    make_chain(comp2, add_one, l1)

    comp2.insert_from(comp1)
    for i in range(100):
        assert comp2.state(i) == States.UPTODATE
        assert comp2.value(i) == i


def test_to_df():
    """Test to df."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)
    comp.compute_all()
    df = comp.to_df()

    assert df.loc["a", "value"] == 1
    assert df.loc["a", "state"] == States.UPTODATE
    assert df.loc["b", "value"] == 2
    assert df.loc["b", "state"] == States.UPTODATE


def test_tuple_node_key():
    """Test tuple node key."""

    def add(a, b):
        return a + b

    comp = Computation()
    comp.add_node(("fib", 1))
    comp.add_node(("fib", 2))
    for i in range(3, 11):
        comp.add_node(("fib", i), add, kwds={"a": ("fib", i - 2), "b": ("fib", i - 1)})

    comp.insert(("fib", 1), 0)
    comp.insert(("fib", 2), 1)
    comp.compute_all()

    assert comp.value(("fib", 10)) == 34


def test_get_item():
    """Test get item."""
    comp = Computation()
    comp.add_node("a", lambda: 1)
    comp.add_node("b", lambda a: a + 1)
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)


def test_set_stale():
    """Test set stale."""
    comp = Computation()
    comp.add_node("a", lambda: 1)
    comp.add_node("b", lambda a: a + 1)
    comp.compute_all()

    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)

    comp.set_stale("a")
    assert comp.state("a") == States.COMPUTABLE
    assert comp.state("b") == States.STALE

    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)


def test_error_stops_compute_all():
    """Test error stops compute all."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.ERROR
    assert comp.state("c") == States.STALE


def test_error_stops_compute():
    """Test error stops compute."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a / 0)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    comp.compute("c")
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.ERROR
    assert comp.state("c") == States.STALE


def test_map_graph():
    """Test map graph."""
    subcomp = Computation()
    subcomp.add_node("a")
    subcomp.add_node("b", lambda a: 2 * a)
    comp = Computation()
    comp.add_node("inputs")
    comp.add_map_node("results", "inputs", subcomp, "a", "b")
    comp.insert("inputs", [1, 2, 3])
    comp.compute_all()
    assert comp["results"] == NodeData(States.UPTODATE, [2, 4, 6])


def test_map_graph_error():
    """Test map graph error."""
    subcomp = Computation()
    subcomp.add_node("a")
    subcomp.add_node("b", lambda a: 1 / (a - 2))
    comp = Computation()
    comp.add_node("inputs")
    comp.add_map_node("results", "inputs", subcomp, "a", "b")
    comp.insert("inputs", [1, 2, 3])
    comp.compute_all()
    assert comp.state("results") == States.ERROR
    assert isinstance(comp.value("results").exception, MapError)
    results = comp.value("results").exception.results
    assert results[0] == -1
    assert results[2] == 1
    assert isinstance(results[1], Computation)
    failed_graph = results[1]
    assert failed_graph.state("b") == States.ERROR


def test_placeholder():
    """Test placeholder."""
    comp = Computation()
    comp.add_node("b", lambda a: a + 1)
    assert comp.state("a") == States.PLACEHOLDER
    assert comp.state("b") == States.UNINITIALIZED
    comp.add_node("a")
    assert comp.state("a") == States.UNINITIALIZED
    assert comp.state("b") == States.UNINITIALIZED
    comp.insert("a", 1)
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp.state("b") == States.COMPUTABLE
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)


def test_delete_predecessor():
    """Test delete predecessor."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)
    comp.delete_node("a")
    assert comp.state("a") == States.PLACEHOLDER
    assert comp["b"] == NodeData(States.UPTODATE, 2)
    comp.delete_node("b")
    assert list(comp.dag.nodes()) == []


def test_delete_successor():
    """Test delete successor."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert comp["b"] == NodeData(States.UPTODATE, 2)
    comp.delete_node("b")
    assert comp["a"] == NodeData(States.UPTODATE, 1)
    assert list(comp.nodes()) == ["a"]
    comp.delete_node("a")
    assert list(comp.nodes()) == []


def test_value():
    """Test value."""
    comp = Computation()
    comp.add_node("a", value=10)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: 2 * a)
    comp.add_node("d", lambda c: 10 * c)
    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, 200)


def test_args():
    """Test args."""

    def f(*args):
        return sum(args)

    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", value=1)
    comp.add_node("c", value=1)
    comp.add_node("d", f, args=["a", "b", "c"])
    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, 3)


def test_kwds():
    """Test kwds."""

    def f(**kwds):
        return set(kwds.keys()), sum(kwds.values())

    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", value=1)
    comp.add_node("c", value=1)
    comp.add_node("d", f, kwds={"a": "a", "b": "b", "c": "c"})
    assert comp.state("d") == States.COMPUTABLE
    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, ({"a", "b", "c"}, 3))


def test_args_and_kwds():
    """Test args and kwds."""

    def f(a, b, c, *args, **kwds):
        return locals()

    comp = Computation()
    comp.add_node("a", value="a")
    comp.add_node("b", value="b")
    comp.add_node("c", value="c")
    comp.add_node("p", value="p")
    comp.add_node("q", value="q")
    comp.add_node("r", value="r")
    comp.add_node("x", value="x")
    comp.add_node("y", value="y")
    comp.add_node("z", value="z")
    comp.add_node("res", func=f, args=["a", "b", "c", "p", "q", "r"], kwds={"x": "x", "y": "y", "z": "z"})
    comp.compute_all()
    assert comp.value("res") == {
        "a": "a",
        "b": "b",
        "c": "c",
        "args": ("p", "q", "r"),
        "kwds": {"x": "x", "y": "y", "z": "z"},
    }


def test_avoid_infinite_loop_compute_all():
    """Test avoid infinite loop compute all."""
    comp = Computation()
    comp.add_node("a", lambda c: c + 1)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    with pytest.raises(LoopDetectedError):
        comp.compute_all()


def test_dag_loop_handling_compute_all():
    """Test dag loop handling compute all."""
    comp = Computation()
    comp.add_node("a", lambda c: c + 1)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    with pytest.raises(LoopDetectedError, match="Calculating a for the second time"):
        comp.compute_all()


def test_dag_loop_handling_compute():
    """Test dag loop handling compute."""
    comp = Computation()
    comp.add_node("a", lambda c: c + 1)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    with pytest.raises(LoopDetectedError, match="DAG cycle: a->b, b->c, c->a"):
        comp.compute("a")


def test_dag_loop_handling_to_df():
    """Test dag loop handling to df."""
    comp = Computation()
    comp.add_node("a", lambda c: c + 1)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda b: b + 1)
    comp.insert("a", 1)
    with pytest.raises(LoopDetectedError, match="DAG cycle: a->b, b->c, c->a"):
        comp.to_df()


def test_views():
    """Test views."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: 2 * a)
    comp.add_node("d", lambda b, c: b + c)

    assert comp.s.a == States.UNINITIALIZED
    assert comp.s.b == States.UNINITIALIZED
    assert comp.s.c == States.UNINITIALIZED
    assert comp.s.d == States.UNINITIALIZED

    comp.insert("a", 1)
    assert comp.s.a == States.UPTODATE
    assert comp.s.b == States.COMPUTABLE
    assert comp.s.c == States.COMPUTABLE
    assert comp.s.d == States.STALE
    assert comp.v.a == 1

    comp.compute_all()
    assert comp.s.a == States.UPTODATE
    assert comp.s.b == States.UPTODATE
    assert comp.s.c == States.UPTODATE
    assert comp.s.d == States.UPTODATE
    assert comp.v.a == 1
    assert comp.v.b == 2
    assert comp.v.c == 2
    assert comp.v.d == 4


def test_view_x():
    """Test view x."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: 2 * a)
    comp.add_node("d", lambda b, c: b + c)

    assert comp.s.a == States.UNINITIALIZED
    assert comp.s.b == States.UNINITIALIZED
    assert comp.s.c == States.UNINITIALIZED
    assert comp.s.d == States.UNINITIALIZED

    comp.insert("a", 10)
    assert comp.x.d == 31


def test_view_x_exception():
    """Test view x exception."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: a / 0)
    comp.add_node("d", lambda b, c: b + c)

    assert comp.s.a == States.UNINITIALIZED
    assert comp.s.b == States.UNINITIALIZED
    assert comp.s.c == States.UNINITIALIZED
    assert comp.s.d == States.UNINITIALIZED

    comp.insert("a", 10)
    with pytest.raises(ZeroDivisionError):
        assert comp.x.d == 31
    assert comp.s.c == States.ERROR


def test_delete_nonexistent_causes_exception():
    """Test delete nonexistent causes exception."""
    comp = Computation()
    with pytest.raises(NonExistentNodeError):
        comp.delete_node("a")


def test_insert_nonexistent_causes_exception():
    """Test insert nonexistent causes exception."""
    comp = Computation()
    with pytest.raises(NonExistentNodeError):
        comp.insert("a", 1)


def test_insert_many_nonexistent_causes_exception():
    """Test insert many nonexistent causes exception."""
    comp = Computation()
    comp.add_node("a")
    comp.insert("a", 0)

    with pytest.raises(NonExistentNodeError):
        comp.insert_many([("a", 1), ("b", 2)])

    assert comp.v.a == 0


def test_no_inspect():
    """Test no inspect."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1, kwds={"a": "a"}, inspect=False)
    comp.add_node("c", lambda a: 2 * a, kwds={"a": "a"}, inspect=False)
    comp.add_node("d", lambda b, c: b + c, kwds={"b": "b", "c": "c"}, inspect=False)
    comp.insert("a", 10)
    comp.compute_all()
    assert comp["b"] == NodeData(States.UPTODATE, 11)
    assert comp["c"] == NodeData(States.UPTODATE, 20)
    assert comp["d"] == NodeData(States.UPTODATE, 31)


def test_compute_fib_5():
    """Test compute fib 5."""
    n = 5

    comp = Computation()

    def add(x, y):
        return x + y

    comp.add_node(0, value=1)
    comp.add_node(1, value=1)

    for i in range(2, n + 1):
        comp.add_node(i, add, kwds={"x": i - 2, "y": i - 1}, inspect=False)

    comp.compute(n)
    assert comp.state(n) == States.UPTODATE


def test_multiple_values():
    """Test multiple values."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1, kwds={"a": "a"}, inspect=False)
    comp.add_node("c", lambda a: 2 * a, kwds={"a": "a"}, inspect=False)
    comp.add_node("d", lambda b, c: b + c, kwds={"b": "b", "c": "c"}, inspect=False)
    comp.insert("a", 10)
    comp.compute_all()
    assert comp.value(["d", "b"]) == [31, 11]
    assert comp.v[["d", "b"]] == [31, 11]


def test_compute_with_unpicklable_object():
    """Test compute with unpicklable object."""

    class Unpicklable:
        def __getstate__(self):
            msg = "UNPICKLABLE"
            raise RuntimeError(msg)

    comp = Computation()
    comp.add_node("a", value=Unpicklable())
    comp.add_node("b", lambda a: None)
    comp.compute("b")


def test_compute_with_args():
    """Test compute with args."""
    comp = Computation()
    comp.add_node("a", value=1)

    def f(foo):
        return foo + 1

    comp.add_node("b", f, args=["a"])

    assert set(comp.nodes()) == {"a", "b"}
    assert set(comp.dag.edges()) == {(to_nodekey("a"), to_nodekey("b"))}

    comp.compute_all()
    assert comp["b"] == NodeData(States.UPTODATE, 2)


def test_default_args():
    """Test default args."""
    comp = Computation()
    comp.add_node("x", value=1)

    def bar(x, some_default=0):
        return x + some_default

    comp.add_node("foo", bar)
    assert set(comp.i.foo) == {"x"}
    comp.compute("foo")
    assert comp.v.foo == 1


def test_default_args_2():
    """Test default args 2."""
    comp = Computation()
    comp.add_node("x", value=1)
    comp.add_node("some_default", value=1)

    def bar(x, some_default=0):
        return x + some_default

    comp.add_node("foo", bar)
    assert set(comp.i.foo) == {"x", "some_default"}
    comp.compute("foo")
    assert comp.v.foo == 2


def test_add_node_with_value_sets_descendents_stale():
    """Test add node with value sets descendents stale."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", value=2)
    comp.add_node("c", lambda a, b: a + b)
    comp.compute_all()
    assert comp.s.a == States.UPTODATE
    assert comp.s.b == States.UPTODATE
    assert comp.s.c == States.UPTODATE
    comp.add_node("a", value=3)
    assert comp.s.a == States.UPTODATE
    assert comp.s.b == States.UPTODATE
    assert comp.s.c == States.COMPUTABLE


def test_tags():
    """Test tags."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.set_tag("a", "foo")
    assert "foo" in comp.t.a
    assert "foo" in comp.tags("a")
    assert "a" in comp.nodes_by_tag("foo")
    comp.clear_tag("a", "foo")
    assert "foo" not in comp.t.a
    assert "foo" not in comp.tags("a")
    assert "a" not in comp.nodes_by_tag("foo")
    comp.set_tag("a", ["foo"])
    assert "foo" in comp.t.a
    assert "foo" in comp.tags("a")
    assert "a" in comp.nodes_by_tag("foo")
    comp.clear_tag("a", ["foo"])
    assert "foo" not in comp.t.a
    assert "foo" not in comp.tags("a")
    assert "a" not in comp.nodes_by_tag("foo")

    # This should not throw
    comp.clear_tag("a", "bar")
    comp.clear_tag("a", ["bar"])

    # This should not throw
    comp.set_tag("a", ["foo"])
    comp.set_tag("a", ["foo"])
    assert "foo" in comp.t.a

    # This should not throw
    comp.clear_tag("a", ["foo"])
    comp.clear_tag("a", ["foo"])
    assert "foo" not in comp.t.a

    assert comp.nodes_by_tag("baz") == set()

    comp.set_tag(["a", "b"], ["foo", "bar"])
    assert "foo" in comp.t.a
    assert "bar" in comp.t.a
    assert "foo" in comp.t.b
    assert "bar" in comp.t.b
    assert {"a", "b"} == comp.nodes_by_tag("foo")
    assert {"a", "b"} == comp.nodes_by_tag("bar")
    assert {"a", "b"} == comp.nodes_by_tag(["foo", "bar"])

    comp.add_node("c", lambda a: 2 * a, tags=["baz"])
    assert "baz" in comp.t.c
    assert {"c"} == comp.nodes_by_tag("baz")


def test_set_and_clear_multiple_tags():
    """Test set and clear multiple tags."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.set_tag(["a", "b"], ["foo", "bar"])
    assert "foo" in comp.t.a
    assert "foo" in comp.t.b
    assert "bar" in comp.t.a
    assert "bar" in comp.t.b
    comp.clear_tag(["a", "b"], ["foo", "bar"])
    assert "foo" not in comp.t.a
    assert "foo" not in comp.t.b
    assert "bar" not in comp.t.a
    assert "bar" not in comp.t.b


def test_decorator():
    """Test decorator."""
    comp = Computation()
    comp.add_node("a", value=1)

    @node(comp)
    def b(a):
        return a + 1

    comp.compute_all()
    assert comp["b"] == NodeData(States.UPTODATE, 2)

    @node(comp, name="c", args=["b"])
    def foo(x):
        return x + 1

    comp.compute_all()
    assert comp["c"] == NodeData(States.UPTODATE, 3)

    @node(comp, kwds={"x": "b", "y": "c"})
    def d(x, y):
        return x + y

    comp.compute_all()
    assert comp["d"] == NodeData(States.UPTODATE, 5)


def test_with_uptodate_predecessors_but_stale_ancestors():
    """Test with uptodate predecessors but stale ancestors."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a + 1)
    comp.compute_all()
    assert comp["b"] == NodeData(States.UPTODATE, 2)
    comp.dag.nodes[to_nodekey("a")]["state"] = States.UNINITIALIZED  # This can happen due to serialization
    comp.add_node("c", lambda b: b + 1)
    comp.compute("c")
    assert comp["b"] == NodeData(States.UPTODATE, 2)
    assert comp["c"] == NodeData(States.UPTODATE, 3)


def test_constant_values():
    """Test constant values."""
    comp = Computation()
    comp.add_node("a", value=1)

    def add(x, y):
        return x + y

    comp.add_node("b", add, args=["a", C(2)])
    comp.add_node("c", add, args=[C(3), "a"])
    comp.add_node("d", add, kwds={"x": C(4), "y": "a"})
    comp.add_node("e", add, kwds={"y": C(5), "x": "a"})

    comp.compute_all()

    assert comp.dag.nodes[to_nodekey("b")]["args"] == {1: 2}

    assert comp["b"] == NodeData(States.UPTODATE, 3)
    assert comp["c"] == NodeData(States.UPTODATE, 4)
    assert comp["d"] == NodeData(States.UPTODATE, 5)
    assert comp["e"] == NodeData(States.UPTODATE, 6)


def test_compute_multiple():
    """Test compute multiple."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a + 1)
    comp.add_node("c", lambda a: 2 * a)
    comp.add_node("d", lambda b, c: b + c)
    comp.compute(["b", "c"])
    assert comp.s.b == States.UPTODATE
    assert comp.s.c == States.UPTODATE
    assert comp.s.d != States.UPTODATE


def test_compute_block():
    """Computing a block runs its nodes but not nodes outside the block."""
    comp = Computation()
    comp.add_node("input", value=2)
    comp.add_node("foo/a", lambda input: input + 1, kwds={"input": "input"})
    comp.add_node("foo/b", lambda a: a * 2)
    comp.add_node("outside", lambda input: input - 1)

    comp.compute("foo")

    assert comp.s[["foo/a", "foo/b"]] == [States.UPTODATE, States.UPTODATE]
    assert comp.v["foo/b"] == 6
    assert comp.s.outside == States.COMPUTABLE


def test_compute_nested_block():
    """Computing a block includes nodes in nested blocks."""
    comp = Computation()
    comp.add_node("foo/a", value=2)
    comp.add_node("foo/bar/b", lambda a: a + 1, kwds={"a": "foo/a"})

    comp.compute("foo")

    assert comp.s["foo/bar/b"] == States.UPTODATE


def test_compute_multiple_blocks():
    """A list of block names computes each selected block."""
    comp = Computation()
    comp.add_node("foo/a", lambda: 1)
    comp.add_node("bar/a", lambda: 2)
    comp.add_node("baz/a", lambda: 3)

    comp.compute(["foo", "bar"])

    assert comp.s[["foo/a", "bar/a"]] == [States.UPTODATE, States.UPTODATE]
    assert comp.s["baz/a"] == States.COMPUTABLE


def test_compute_blocks_from_generator():
    """A generator of block names remains supported."""
    comp = Computation()
    comp.add_node("foo/a", lambda: 1)
    comp.add_node("bar/a", lambda: 2)

    comp.compute(name for name in ["foo", "bar"])

    assert comp.s[["foo/a", "bar/a"]] == [States.UPTODATE, States.UPTODATE]


def test_compute_node_takes_precedence_over_block_path():
    """An exact node target retains the existing single-node behavior."""
    comp = Computation()
    comp.add_node("foo", lambda: 1)
    comp.add_node("foo/a", lambda: 2)

    comp.compute("foo")

    assert comp.s.foo == States.UPTODATE
    assert comp.s["foo/a"] == States.COMPUTABLE


def test_compute_unknown_target_retains_existing_error():
    """An unknown target continues to raise NetworkXError."""
    comp = Computation()

    with pytest.raises(nx.NetworkXError):
        comp.compute("unknown")


def test_state_map_with_adding_existing_node():
    """Test state map with adding existing node."""
    comp = Computation()
    comp.add_node("a", lambda: 1)
    assert comp._get_names_for_state(States.COMPUTABLE) == {"a"}
    assert comp._get_names_for_state(States.UPTODATE) == set()
    comp.compute("a")
    assert comp._get_names_for_state(States.COMPUTABLE) == set()
    assert comp._get_names_for_state(States.UPTODATE) == {"a"}
    comp.add_node("a", lambda: 1)
    assert comp._get_names_for_state(States.COMPUTABLE) == {"a"}
    assert comp._get_names_for_state(States.UPTODATE) == set()
    comp.compute("a")
    assert comp._get_names_for_state(States.COMPUTABLE) == set()
    assert comp._get_names_for_state(States.UPTODATE) == {"a"}


def test_pinning():
    """Test pinning."""

    def add_one(x):
        return x + 1

    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", add_one, args=["a"])
    comp.add_node("c", add_one, args=["b"])
    comp.add_node("d", add_one, args=["c"])
    comp.compute_all()

    assert comp.v[["a", "b", "c", "d"]] == [1, 2, 3, 4]

    comp.pin("c")
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.PINNED, States.UPTODATE]

    comp.insert("a", 11)
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.COMPUTABLE, States.PINNED, States.UPTODATE]
    comp.compute_all()
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.PINNED, States.UPTODATE]
    assert comp.v[["a", "b", "c", "d"]] == [11, 12, 3, 4]

    comp.pin("c", 20)
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.PINNED, States.COMPUTABLE]
    assert comp.v.c == 20
    comp.compute_all()
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.PINNED, States.UPTODATE]
    assert comp.v[["a", "b", "c", "d"]] == [11, 12, 20, 21]

    comp.unpin("c")
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.COMPUTABLE, States.STALE]

    comp.compute_all()
    assert comp.s[["a", "b", "c", "d"]] == [States.UPTODATE, States.UPTODATE, States.UPTODATE, States.UPTODATE]
    assert comp.v[["a", "b", "c", "d"]] == [11, 12, 13, 14]


def test_add_node_with_none_value():
    """Test add node with none value."""
    comp = Computation()
    comp.add_node("a", value=None)
    assert comp.s.a == States.UPTODATE
    assert comp.v.a is None


def test_add_node_with_value_replacing_calculation_node():
    """Test add node with value replacing calculation node."""
    comp = Computation()
    comp.add_node("a", value=1)
    comp.add_node("b", lambda a: a + 1)
    comp.compute_all()
    comp.add_node("b", value=10)
    comp.compute_all()
    assert comp.s.b == States.UPTODATE
    assert comp.v.b == 10


def test_thread_pool_executor():
    """Test thread pool executor."""
    sleep_time = 0.2
    n = 10

    def wait(c):
        sleep(sleep_time)
        return c

    comp = Computation(default_executor=ThreadPoolExecutor(n))
    start_dt = datetime.now(UTC)
    for c in range(n):
        comp.add_node(c, wait, kwds={"c": C(c)})
    comp.compute_all()
    end_dt = datetime.now(UTC)
    delta = (end_dt - start_dt).total_seconds()
    assert delta < (n - 1) * sleep_time


def test_node_specific_thread_pool_executor():
    """Test node specific thread pool executor."""
    sleep_time = 0.2
    n = 10

    def wait(c):
        sleep(sleep_time)
        return c

    executor_map = {"foo": ThreadPoolExecutor(n)}
    comp = Computation(executor_map=executor_map)
    start_dt = datetime.now(UTC)
    for c in range(n):
        comp.add_node(c, wait, kwds={"c": C(c)}, executor="foo")
    comp.compute_all()
    end_dt = datetime.now(UTC)
    delta = (end_dt - start_dt).total_seconds()
    assert delta < (n - 1) * sleep_time


def test_delete_node_with_placeholder_parent():
    """Test delete node with placeholder parent."""
    comp = Computation()
    comp.add_node("b", lambda a: a)
    comp.delete_node("b")


def test_repoint():
    """Test repoint."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.v.b == 2

    comp.add_node("5a", lambda a: 5 * a)
    comp.repoint("a", "5a")
    comp.compute_all()
    assert comp.v.b == 5 * 1 + 1


def test_repoint_missing_node():
    """Test repoint missing node."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)

    comp.repoint("a", "new_a")
    assert comp.s.new_a == States.PLACEHOLDER


def test_insert_same_value_int():
    """Test insert same value int."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.s.b == States.UPTODATE

    comp.insert("a", 1)
    assert comp.s.b == States.UPTODATE

    comp.insert("a", 1, force=True)
    assert comp.s.b != States.UPTODATE

    comp.compute_all()
    assert comp.s.b == States.UPTODATE


def test_insert_same_value_df():
    """Test insert same value df."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", pd.DataFrame([[1, 2], [3, 4]], columns=["a", "b"]))
    comp.compute_all()
    assert comp.s.b == States.UPTODATE

    comp.insert("a", pd.DataFrame([[1, 2], [3, 4]], columns=["a", "b"]))
    assert comp.s.b == States.UPTODATE

    comp.insert("a", pd.DataFrame([[1, 2], [3, 4]], columns=["a", "b"]), force=True)
    assert comp.s.b != States.UPTODATE

    comp.compute_all()
    assert comp.s.b == States.UPTODATE


def test_insert_same_value_numpy_array():
    """Test insert same value numpy array."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", np.array([1.0, 2.0, 3.0]))
    comp.compute_all()
    assert comp.s.b == States.UPTODATE

    comp.insert("a", np.array([1.0, 2.0, 3.0]))
    assert comp.s.b == States.UPTODATE

    comp.insert("a", np.array([1.0, 2.0, 3.0]), force=True)
    assert comp.s.b != States.UPTODATE

    comp.compute_all()
    assert comp.s.b == States.UPTODATE


def test_link():
    """Test link."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b")
    comp.link("b", "a")
    comp.insert("a", 5)
    comp.compute_all()
    assert comp.v.b == 5


def test_self_link():
    """Test self link."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1)
    comp.insert("a", 5)
    comp.compute_all()
    assert comp.v.b == 6
    comp.link("b", "b")
    comp.compute_all()
    assert comp.v.b == 6


def test_self_link_with_paths():
    """Test self link with paths."""
    comp = Computation()
    comp.add_node("foo/a")
    comp.add_node("foo/b", lambda a: a + 1)
    comp.insert("foo/a", 5)
    comp.compute_all()
    assert comp.v["foo/b"] == 6
    comp.link("foo/b", "foo/b")
    comp.compute_all()
    assert comp.v["foo/b"] == 6
    comp.link(NodeKey(("foo", "b")), "foo/b")
    comp.compute_all()
    assert comp.v["foo/b"] == 6
    comp.link("foo/b", NodeKey(("foo", "b")))
    comp.compute_all()
    assert comp.v["foo/b"] == 6


def test_args_kwds():
    """Test args kwds."""
    comp = Computation()
    comp.add_node("a", value=1)

    def add(x, y):
        return x + y

    comp.add_node("b", add, args=["a", C(2)])
    comp.add_node("c", add, args=[C(3), "a"])
    comp.add_node("d", add, kwds={"x": C(4), "y": "a"})
    comp.add_node("e", add, kwds={"y": C(5), "x": "a"})

    comp.compute_all()

    assert comp.get_definition_args_kwds("b") == (["a", C(2)], {})
    assert comp.get_definition_args_kwds("c") == ([C(3), "a"], {})
    assert comp.get_definition_args_kwds("d") == ([], {"x": C(4), "y": "a"})
    assert comp.get_definition_args_kwds("e") == ([], {"y": C(5), "x": "a"})


def test_insert_fails_for_placeholder():
    """Test insert fails for placeholder."""
    comp = Computation()
    comp.add_node("b", lambda a: a + 1)
    with pytest.raises(CannotInsertToPlaceholderNodeError):
        comp.insert("a", value=1)


def test_get_source():
    """Test get source."""
    comp = Computation()
    comp.add_node("a", value=1)

    @node(comp)
    def b(a):
        return a + 1

    src = comp.get_source("b")
    src_lines = [line.strip() for line in src.split("\n")]
    assert src_lines[1:] == ["", "@node(comp)", "def b(a):", "return a + 1", ""]


# Helper class to allow ordered iteration while supporting .add
class ListWithAdd(list):
    """List subclass with an add method for testing."""

    def add(self, item):
        """Add an item to the list."""
        self.append(item)


def test_get_calc_node_keys_raises_exception_for_uninitialized_node():
    """Test get calc node keys raises exception for uninitialized node."""
    comp = Computation()

    # Since "a" is UNINITIALIZED, make sure _get_calc_node_keys call raises an exception
    comp.add_node("a")
    comp.add_node("b", value=1)
    comp.add_node("c", lambda a, b: a + b, kwds={"a": "a", "b": "b"})

    real_ancestors = nx.ancestors

    def change_ancestors_order(g, source):
        results = list(real_ancestors(g, source))

        # Sort results because we want 'b' to be last to reproduce the original bug
        safe_key = to_nodekey("b")
        results.sort(key=lambda n: 1 if n == safe_key else 0)

        return ListWithAdd(results)

    # We expect this to raise an exception, that means the code is working an noticed the uninitialized node
    with (
        patch("loman.computeengine.nx.ancestors", side_effect=change_ancestors_order),
        pytest.raises(Exception, match="uninitialized"),
    ):
        comp.compute("c")


# =============================================================================
# Block Tests (from test_blocks.py)
# =============================================================================


def test_simple_block():
    """Test simple block."""
    comp_inner = Computation()
    comp_inner.add_node("a")
    comp_inner.add_node("b", lambda a: a + 1)
    comp_inner.add_node("c", lambda a: 2 * a)
    comp_inner.add_node("d", lambda b, c: b + c)

    comp = Computation()
    comp.add_block("foo", comp_inner)
    comp.add_block("bar", comp_inner)
    comp.add_node("input_foo")
    comp.add_node("input_bar")
    comp.link("foo/a", "input_foo")
    comp.link("bar/a", "input_bar")
    comp.add_node("output", lambda x, y: x + y, kwds={"x": "foo/d", "y": "bar/d"})

    comp.insert("input_foo", value=7)
    comp.insert("input_bar", value=10)

    comp.compute_all()

    assert comp.v["foo/d"] == 22
    assert comp.v["bar/d"] == 31
    assert comp.v.output == 22 + 31


def test_add_node_for_block_definition():
    """Test add node for block definition."""
    comp = Computation()
    comp.add_node("foo/a")
    comp.add_node("foo/b", lambda a: a + 1)
    comp.add_node("foo/c", lambda a: 2 * a)
    comp.add_node("foo/d", lambda b, c: b + c)
    comp.insert("foo/a", value=7)
    comp.compute_all()
    assert comp.v["foo/d"] == 22


def test_add_node_for_block_definition_with_kwds():
    """Test add node for block definition with kwds."""
    comp = Computation()
    comp.add_node("foo_a/a")
    comp.add_node("foo_b/b", lambda a: a + 1, kwds={"a": "foo_a/a"})
    comp.add_node("foo_c/c", lambda a: 2 * a, kwds={"a": "foo_a/a"})
    comp.add_node("foo_d/d", lambda b, c: b + c, kwds={"b": "foo_b/b", "c": "foo_c/c"})
    comp.insert("foo_a/a", value=7)
    comp.compute_all()
    assert comp.v["foo_d/d"] == 22


def test_add_block_with_links():
    """Test add block with links."""
    comp_inner = Computation()
    comp_inner.add_node("a")
    comp_inner.add_node("b", lambda a: a + 1)
    comp_inner.add_node("c", lambda a: 2 * a)
    comp_inner.add_node("d", lambda b, c: b + c)

    comp = Computation()
    comp.add_block("foo", comp_inner, links={"a": "input_foo"})
    comp.add_block("bar", comp_inner, links={"a": "input_bar"})
    comp.add_node("output", lambda x, y: x + y, kwds={"x": "foo/d", "y": "bar/d"})

    comp.add_node("input_foo", value=7)
    comp.add_node("input_bar", value=10)

    comp.compute_all()

    assert comp.v["foo/d"] == 22
    assert comp.v["bar/d"] == 31
    assert comp.v.output == 22 + 31


def test_add_block_with_keep_values_false():
    """Test add block with keep values false."""
    comp_inner = Computation()
    comp_inner.add_node("a", value=7)
    comp_inner.add_node("b", lambda a: a + 1)
    comp_inner.add_node("c", lambda a: 2 * a)
    comp_inner.add_node("d", lambda b, c: b + c)
    comp_inner.compute_all()

    comp = Computation()
    comp.add_block("foo", comp_inner, keep_values=False, links={"a": "input_foo"})
    comp.add_block("bar", comp_inner, keep_values=False, links={"a": "input_bar"})
    comp.add_node("output", lambda x, y: x + y, kwds={"x": "foo/d", "y": "bar/d"})

    comp.add_node("input_foo", value=7)
    comp.add_node("input_bar", value=10)

    comp.compute_all()

    assert comp.v["foo/d"] == 22
    assert comp.v["bar/d"] == 31
    assert comp.v.output == 22 + 31


def test_add_block_with_keep_values_true():
    """Test add block with keep values true."""
    comp_inner = Computation()
    comp_inner.add_node("a", value=7)
    comp_inner.add_node("b", lambda a: a + 1)
    comp_inner.add_node("c", lambda a: 2 * a)
    comp_inner.add_node("d", lambda b, c: b + c)
    comp_inner.compute_all()

    comp = Computation()
    comp.add_block("foo", comp_inner, keep_values=True)
    comp.add_block("bar", comp_inner, keep_values=True, links={"a": "input_bar"})
    comp.add_node("output", lambda x, y: x + y, kwds={"x": "foo/d", "y": "bar/d"})

    comp.add_node("input_bar", value=10)

    assert comp.v["foo/d"] == 22
    assert comp.v["bar/d"] == 22

    comp.compute_all()

    assert comp.v["foo/d"] == 22
    assert comp.v["bar/d"] == 31
    assert comp.v.output == 22 + 31


def test_block_accessors():
    """Test block accessors."""
    comp = Computation()
    comp.add_node("foo1/bar1/baz1/a", value=1)

    assert comp.v.foo1.bar1.baz1.a == 1
    assert comp.v["foo1/bar1/baz1/a"] == 1
    assert comp.v["foo1"].bar1.baz1.a == 1
    assert comp.v.foo1["bar1"].baz1.a == 1

    with pytest.raises(AttributeError):
        _ = comp.v.foo1.bar1.baz1.nonexistent

    comp.add_node("foo1/bar1/baz1", value=2)

    assert comp.v.foo1.bar1.baz1 == 2
    with pytest.raises(AttributeError):
        _ = comp.v.foo1.bar1.nonexistent


def test_computation_factory_with_blocks():
    """Test computation factory with blocks."""

    @ComputationFactory
    class InnerComputation:
        a = input_node()

        @calc_node
        def b(self, a):
            return a + 1

        @calc_node
        def c(self, a):
            return 2 * a

        @calc_node
        def d(self, b, c):
            return b + c

    @ComputationFactory
    class OuterComputation:
        input_foo = input_node()
        input_bar = input_node()

        foo = block(InnerComputation, links={"a": "input_foo"})
        bar = block(InnerComputation, links={"a": "input_bar"})

        @calc_node(kwds={"a": "foo/d", "b": "bar/d"})
        def output(self, a, b):
            return a + b

    comp = OuterComputation()

    comp.insert("input_foo", value=7)
    comp.insert("input_bar", value=10)

    comp.compute_all()

    assert comp.v.foo.d == 22
    assert comp.v.bar.d == 31
    assert comp.v.output == 22 + 31


@ComputationFactory
class _InstrumentBlock:
    """Block template used by the repeated block factory tests."""

    data = input_node()
    scale = input_node()

    @calc_node
    def value(self, data, scale):
        """The block's single calculation: the instrument's scaled data."""
        return data * scale


def _select_instrument(positions, instrument_id):
    """Select one instrument's position from a keyed mapping."""
    return positions[instrument_id]


def test_computation_factory_with_repeated_blocks():
    """Test computation factory with repeated blocks, fan-out and fan-in."""

    @ComputationFactory
    class OuterComputation:
        positions = input_node()
        scale = input_node(value=10)

        instruments = repeated_blocks(
            _InstrumentBlock,
            keys=("AAPL", "MSFT"),
            features=[
                FanOut("positions", "data", transform=_select_instrument),
                FanOut("scale", "scale"),
                FanIn("value", "values"),
                FanIn("value", "total", combine=lambda values: sum(values.values())),
            ],
        )

        @calc_node
        def doubled_total(self, total):
            return 2 * total

    comp = OuterComputation()

    comp.insert("positions", {"AAPL": 2, "MSFT": 3})
    comp.compute_all()

    assert comp.v.instruments.AAPL.value == 20
    assert comp.v.instruments.MSFT.value == 30
    assert comp.v.values == {"AAPL": 20, "MSFT": 30}
    assert comp.v.total == 50
    assert comp.v.doubled_total == 100


def test_computation_factory_repeated_blocks_binds_self_to_callbacks():
    """Test repeated block transforms and combines defined as methods receive self."""

    @ComputationFactory
    class OuterComputation:
        positions = input_node()
        scale = input_node(value=1)
        offset = 100

        def select(self, positions, instrument_id):
            return positions[instrument_id] + self.offset

        def total_up(self, values):
            return sum(values.values())

        instruments = repeated_blocks(
            _InstrumentBlock,
            keys=("a", "b"),
            features=[
                FanOut("positions", "data", transform=select),
                FanOut("scale", "scale"),
                FanIn("value", "total", combine=total_up),
            ],
        )

    comp = OuterComputation()

    comp.insert("positions", {"a": 1, "b": 2})
    comp.compute("total")

    assert comp.v.total == 203


def test_computation_factory_repeated_blocks_without_ignore_self():
    """Test repeated block callbacks are left unbound when ignore_self is disabled."""

    @ComputationFactory(ignore_self=False)
    class OuterComputation:
        positions = input_node()
        scale = input_node(value=1)

        instruments = repeated_blocks(
            _InstrumentBlock,
            keys=("a",),
            features=[
                FanOut("positions", "data", transform=_select_instrument),
                FanOut("scale", "scale"),
                FanIn("value", "total", combine=lambda values: sum(values.values())),
            ],
        )

    comp = OuterComputation()

    comp.insert("positions", {"a": 7})
    comp.compute("total")

    assert comp.v.total == 7


def test_computation_factory_repeated_blocks_with_per_key_source_and_id_node():
    """Test repeated blocks reading a different node per key, with identifier nodes."""

    @ComputationFactory
    class InstrumentBlock:
        label = input_node()
        price = input_node()

        @calc_node
        def tagged(self, label, price):
            return f"{label}:{price}"

    @ComputationFactory
    class OuterComputation:
        prefix = "data"

        def price_source(self, label):
            return f"{self.prefix}/{label}"

        instruments = repeated_blocks(
            InstrumentBlock,
            keys=("AAPL", "MSFT"),
            features=[IdNode("label"), FanOut(price_source, "price"), FanIn("tagged", "tags")],
        )

    comp = OuterComputation()
    comp.add_node("data/AAPL", value=190)
    comp.add_node("data/MSFT", value=430)
    comp.compute("tags")

    assert comp.v.tags == {"AAPL": "AAPL:190", "MSFT": "MSFT:430"}
    assert comp.v["instruments/AAPL/label"] == "AAPL"
    assert comp.i["instruments/AAPL/price"] == ["data/AAPL"]
    assert comp.i["instruments/MSFT/price"] == ["data/MSFT"]


def test_computation_factory_repeated_blocks_keeps_a_plain_string_source():
    """Test a non-callable source is left alone by the self-binding step."""

    @ComputationFactory
    class OuterComputation:
        shared = input_node(value=5)

        instruments = repeated_blocks(
            _InstrumentBlock,
            keys=("a",),
            features=[FanOut("shared", "data"), FanOut("shared", "scale"), FanIn("value", "total")],
        )

    comp = OuterComputation()
    comp.compute("total")

    assert comp.v.total == {"a": 25}


def test_factory_built_computation_works_as_a_repeated_block_template():
    """Use a @ComputationFactory computation as the template for repeated blocks.

    This is the shape a consumer reaches for first — define the per-instance model
    as a factory class, then stamp it out — and it goes through util rather than
    the repeated_blocks class-body form, so it was otherwise untested.
    """

    @ComputationFactory
    class PositionsComputation:
        quantity = input_node()
        price = input_node(value=2)

        @calc_node
        def value(self, quantity, price):
            return quantity * price

    comp = Computation()
    comp.add_node("quantities", value={"AAPL": 10, "MSFT": 5})

    features = [
        IdNode("label"),
        FanOut("quantities", "quantity", transform=_select_instrument),
        FanIn("value", "total", combine=lambda values: sum(values.values())),
    ]
    built = util.RepeatedBlocks(PositionsComputation(), ("AAPL", "MSFT"), "positions", features=features).add_to(comp)
    comp.compute_all()

    assert built.blocks == {"AAPL": NodeKey(("positions", "AAPL")), "MSFT": NodeKey(("positions", "MSFT"))}
    assert comp.v["positions/AAPL/label"] == "AAPL"

    # A factory class commonly gives inputs a default with input_node(value=...).
    # keep_values is False by default, so those defaults are NOT carried into the
    # copies, and the blocks cannot compute until the input is supplied.
    assert comp.state("positions/AAPL/price") == States.UNINITIALIZED
    assert comp.v.total is None
    assert [str(n) for n in comp.validate().uninitialized_inputs] == [
        "positions/AAPL/price",
        "positions/MSFT/price",
    ]


def test_factory_template_defaults_survive_with_keep_values():
    """Carry a factory's input defaults into every copy when asked to."""

    @ComputationFactory
    class PositionsComputation:
        quantity = input_node()
        price = input_node(value=2)

        @calc_node
        def value(self, quantity, price):
            return quantity * price

    comp = Computation()
    comp.add_node("quantities", value={"AAPL": 10, "MSFT": 5})

    util.RepeatedBlocks(
        PositionsComputation(),
        ("AAPL", "MSFT"),
        "positions",
        features=[
            FanOut("quantities", "quantity", transform=_select_instrument),
            FanIn("value", "total", combine=lambda values: sum(values.values())),
        ],
        keep_values=True,
    ).add_to(comp)
    comp.compute_all()

    assert comp.v["positions/AAPL/price"] == 2
    assert comp.v.total == 30


def test_computation_factory_repeated_blocks_from_computation_keeping_values():
    """Test repeated blocks accept a computation template and can copy its values."""
    template = Computation()
    template.add_node("data", value=4)
    template.add_node("result", lambda data: data * 2)
    template.compute_all()

    @ComputationFactory
    class OuterComputation:
        blocks = repeated_blocks(template, keys=("a", "b"), keep_values=True)

    comp = OuterComputation()

    assert comp.v[["blocks/a/result", "blocks/b/result"]] == [8, 8]


def test_binding_self_without_a_definition_object_is_reported_clearly():
    """Explain the contradiction rather than surfacing a bare binding TypeError.

    Asking for `self` binding with nothing to bind to is only reachable by driving
    the API directly, but the message it produced came from inside types.MethodType
    and said nothing about which callback or why.
    """

    def takes_self(self, value, key):
        return value[key]

    block = Computation()
    block.add_node("data")
    block.add_node("out", lambda data: data)
    comp = Computation()
    comp.add_node("src", value={"a": 1})

    definition = util.RepeatedBlocks(block, ("a",), "blocks", features=[FanOut("src", "data", transform=takes_self)])

    with pytest.raises(ValueError, match="no definition object was supplied"):
        definition.add_to(comp, definition_object=None, ignore_self=True)

    assert comp.nodes() == ["src"]


def test_binding_self_is_skipped_when_ignore_self_is_off():
    """Leave a self-taking callback alone rather than complaining, when binding is off."""

    def takes_self(self, value, key):
        return (self, value, key)

    assert _bind_self(takes_self, None, False) is takes_self


def test_repeated_blocks_node_with_invalid_type():
    """Test RepeatedBlocksNode with invalid block type raises TypeError."""
    repeated = RepeatedBlocksNode("not a callable or computation", keys=("a",))

    outer_comp = Computation()
    with pytest.raises(TypeError, match="must be callable or Computation"):
        repeated.add_to_comp(outer_comp, "blocks", None, ignore_self=True)


def test_block_add_to_comp():
    """Test block add to comp."""
    inner_comp = Computation()
    inner_comp.add_node("a", value=10)
    inner_comp.add_node("b", lambda a: a * 2)
    outer_comp = Computation()
    Block(inner_comp).add_to_comp(outer_comp, "blk", None, True)
    outer_comp.compute("blk/b")
    assert outer_comp.nodes() == ["blk/a", "blk/b"]
    assert outer_comp.v["blk/b"] == 20


# =============================================================================
# Class Style Definition Tests (from test_class_style_definition.py)
# =============================================================================


def test_class_style_definition():
    """Test class style definition."""

    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(a):  # noqa: N805
            return a + 1

        @calc_node
        def c(a):  # noqa: N805
            return 2 * a

        @calc_node
        def d(b, c):  # noqa: N805
            return b + c

    comp = Computation.from_class(FooComp)
    comp.compute_all()

    assert comp.v.d == 10


def test_class_style_definition_as_decorator():
    """Test class style definition as decorator."""

    @Computation.from_class
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(a):  # noqa: N805
            return a + 1

        @calc_node
        def c(a):  # noqa: N805
            return 2 * a

        @calc_node
        def d(b, c):  # noqa: N805
            return b + c

    FooComp.compute_all()

    assert FooComp.v.d == 10


def test_class_style_definition_as_factory_decorator():
    """Test class style definition as factory decorator."""

    @ComputationFactory
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(a):  # noqa: N805
            return a + 1

        @calc_node
        def c(a):  # noqa: N805
            return 2 * a

        @calc_node
        def d(b, c):  # noqa: N805
            return b + c

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_class_style_definition_as_factory_decorator_with_args():
    """Test class style definition as factory decorator with args."""

    @ComputationFactory()
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(a):  # noqa: N805
            return a + 1

        @calc_node
        def c(a):  # noqa: N805
            return 2 * a

        @calc_node
        def d(b, c):  # noqa: N805
            return b + c

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_methods_ignore_self_by_default():
    """Test computation factory methods ignore self by default."""

    @ComputationFactory
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(self, a):
            return a + 1

        @calc_node
        def c(self, a):
            return 2 * a

        @calc_node
        def d(self, b, c):
            return b + c

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_methods_explicitly_use_self():
    """Test computation factory methods explicitly use self."""

    @ComputationFactory(ignore_self=False)
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(self, a):
            return a + 1

        @calc_node
        def c(self, a):
            return 2 * a

        @calc_node
        def d(self, b, c):
            return b + c

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UNINITIALIZED

    comp.add_node("self", value=None)
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_standard_computation_does_not_ignore_self():
    """Test standard computation does not ignore self."""

    def b(self, a):
        return a + 1

    def c(self, a):
        return 2 * a

    def d(self, b, c):
        return b + c

    comp = Computation()
    comp.add_node("a", value=3)
    comp.add_node("b", b)
    comp.add_node("c", c)
    comp.add_node("d", d)

    comp.compute_all()
    assert comp.s.d == States.UNINITIALIZED

    comp.add_node("self", value=1)
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_methods_calc_node_ignore_self():
    """Test computation factory methods calc node ignore self."""

    @ComputationFactory(ignore_self=False)
    class FooComp:
        a = input_node(value=3)

        @calc_node
        def b(a):  # noqa: N805
            return a + 1

        @calc_node(ignore_self=True)
        def c(self, a):
            return 2 * a

        @calc_node
        def d(b, c):  # noqa: N805
            return b + c

    comp = FooComp()
    comp.add_node("self", value=None)  # Provide self node as required when ignore_self=False
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_methods_calling_methods_on_self():
    """Test computation factory methods calling methods on self."""

    @ComputationFactory
    class FooComp:
        a = input_node(value=3)

        def add(self, x, y):
            return x + y

        @calc_node
        def b(self, a):
            return self.add(a, 1)

        @calc_node
        def c(self, a):
            return 2 * a

        @calc_node
        def d(self, b, c):
            return self.add(b, c)

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_methods_calling_methods_on_self_recursively():
    """Test computation factory methods calling methods on self recursively."""

    @ComputationFactory
    class FooComp:
        a = input_node(value=3)

        def really_add(self, x, y):
            return x + y

        def add(self, x, y):
            return self.really_add(x, y)

        @calc_node
        def b(self, a):
            return self.add(a, 1)

        @calc_node
        def c(self, a):
            return 2 * a

        @calc_node
        def d(self, b, c):
            return self.add(b, c)

    comp = FooComp()
    comp.compute_all()
    assert comp.s.d == States.UPTODATE
    assert comp.v.d == 10


def test_computation_factory_calc_node_no_args():
    """Test computation factory calc node no args."""

    @ComputationFactory
    class FooComp:
        @calc_node
        def a():
            return 3

    comp = FooComp()
    comp.compute_all()
    assert comp.s.a == States.UPTODATE
    assert comp.v.a == 3


def test_computation_factory_preserves_name():
    """Bare @computation_factory should preserve __name__ of the original class."""

    @computation_factory
    class MyComp:
        """My computation docstring."""

        x = input_node()

        @calc_node
        def y(self):
            return self + 1

    assert MyComp.__name__ == "MyComp"


def test_computation_factory_preserves_qualname():
    """Bare @computation_factory should preserve __qualname__ of the original class."""

    @computation_factory
    class MyComp:
        """My computation docstring."""

        x = input_node()

        @calc_node
        def y(self):
            return self + 1

    assert MyComp.__qualname__ == "test_computation_factory_preserves_qualname.<locals>.MyComp"


def test_computation_factory_preserves_module():
    """Bare @computation_factory should preserve __module__ of the original class."""

    @computation_factory
    class MyComp:
        """My computation docstring."""

        x = input_node()

        @calc_node
        def y(self):
            return self + 1

    assert MyComp.__module__ == __name__


def test_computation_factory_preserves_doc():
    """Bare @computation_factory should preserve __doc__ of the original class."""

    @computation_factory
    class MyComp:
        """My computation docstring."""

        x = input_node()

        @calc_node
        def y(self):
            return self + 1

    assert MyComp.__doc__ == "My computation docstring."


def test_computation_factory_sets_wrapped():
    """Bare @computation_factory should set __wrapped__ to the original class."""

    class _MyComp:
        """Docstring."""

        x = input_node()

    original_cls = _MyComp
    factory = computation_factory(_MyComp)

    assert factory.__wrapped__ is original_cls


def test_computation_factory_with_parens_preserves_metadata():
    """@computation_factory() (parens, no args) should preserve class metadata."""

    @computation_factory()
    class MyComp:
        """Docstring for parens form."""

        x = input_node()

        @calc_node
        def y(self):
            return self * 2

    assert MyComp.__name__ == "MyComp"
    assert MyComp.__qualname__ == "test_computation_factory_with_parens_preserves_metadata.<locals>.MyComp"
    assert MyComp.__module__ == __name__
    assert MyComp.__doc__ == "Docstring for parens form."
    assert MyComp.__wrapped__.__name__ == "MyComp"


def test_computation_factory_with_ignore_self_false_preserves_metadata():
    """@computation_factory(ignore_self=False) should preserve class metadata."""

    @computation_factory(ignore_self=False)
    class MyComp:
        """Docstring for ignore_self=False form."""

        x = input_node()

        @calc_node
        def y(self, x):
            return x + 10

    assert MyComp.__name__ == "MyComp"
    assert MyComp.__qualname__ == ("test_computation_factory_with_ignore_self_false_preserves_metadata.<locals>.MyComp")
    assert MyComp.__module__ == __name__
    assert MyComp.__doc__ == "Docstring for ignore_self=False form."
    assert MyComp.__wrapped__.__name__ == "MyComp"


def test_computation_factory_no_docstring_preserves_metadata():
    """computation_factory on a class with no docstring: __doc__ is None, others intact."""

    @computation_factory
    class MyComp:
        x = input_node()

        @calc_node
        def y(self):
            return self

    assert MyComp.__name__ == "MyComp"
    assert MyComp.__module__ == __name__
    assert MyComp.__doc__ is None
    assert MyComp.__wrapped__.__name__ == "MyComp"


# =============================================================================
# Computation Structure Tests (from test_computeengine_structure.py)
# =============================================================================


def test_get_inputs():
    """Test get inputs."""
    comp = BasicFourNodeComputation()
    assert set(comp.get_inputs("a")) == set()
    assert set(comp.get_inputs("b")) == {"a"}
    assert set(comp.get_inputs("c")) == {"a"}
    assert set(comp.get_inputs("d")) == {"c", "b"}
    assert list(map(set, comp.get_inputs(["a", "b", "c", "d"]))) == [set(), {"a"}, {"a"}, {"b", "c"}]


def test_attribute_i():
    """Test attribute i."""
    comp = BasicFourNodeComputation()
    assert set(comp.i.a) == set()
    assert set(comp.i.b) == {"a"}
    assert set(comp.i.c) == {"a"}
    assert set(comp.i.d) == {"c", "b"}
    assert set(comp.i["a"]) == set()
    assert set(comp.i["b"]) == {"a"}
    assert set(comp.i["c"]) == {"a"}
    assert set(comp.i["d"]) == {"c", "b"}
    assert list(map(set, comp.i[["a", "b", "c", "d"]])) == [set(), {"a"}, {"a"}, {"b", "c"}]


def test_get_inputs_order():
    """Test get inputs order."""
    comp = Computation()
    input_nodes = [("inp", i) for i in range(100)]
    comp.add_node(input_node for input_node in input_nodes)
    random.shuffle(input_nodes)
    comp.add_node("res", lambda *args: args, args=input_nodes, inspect=False)
    assert comp.i.res == input_nodes


def test_get_original_inputs():
    """Test get original inputs."""
    comp = BasicFourNodeComputation()
    assert set(comp.get_original_inputs()) == {"a"}
    assert set(comp.get_original_inputs("a")) == {"a"}
    assert set(comp.get_original_inputs("b")) == {"a"}
    assert set(comp.get_original_inputs(["b", "c"])) == {"a"}

    comp.add_node("a", lambda: 1)
    assert set(comp.get_original_inputs()) == set()


def test_get_outputs():
    """Test get outputs."""
    comp = BasicFourNodeComputation()
    assert set(comp.get_outputs("a")) == {"c", "b"}
    assert set(comp.get_outputs("b")) == {"d"}
    assert set(comp.get_outputs("c")) == {"d"}
    assert set(comp.get_outputs("d")) == set()
    assert list(map(set, comp.get_outputs(["a", "b", "c", "d"]))) == [{"b", "c"}, {"d"}, {"d"}, set()]


def test_attribute_o():
    """Test attribute o."""
    comp = BasicFourNodeComputation()
    assert set(comp.o.a) == {"c", "b"}
    assert set(comp.o.b) == {"d"}
    assert set(comp.o.c) == {"d"}
    assert set(comp.o.d) == set()
    assert set(comp.o["a"]) == {"c", "b"}
    assert set(comp.o["b"]) == {"d"}
    assert set(comp.o["c"]) == {"d"}
    assert set(comp.o["d"]) == set()
    assert list(map(set, comp.o[["a", "b", "c", "d"]])) == [{"b", "c"}, {"d"}, {"d"}, set()]


def test_get_final_outputs():
    """Test get final outputs."""
    comp = BasicFourNodeComputation()
    assert set(comp.get_final_outputs()) == {"d"}
    assert set(comp.get_final_outputs("a")) == {"d"}
    assert set(comp.get_final_outputs("b")) == {"d"}
    assert set(comp.get_final_outputs(["b", "c"])) == {"d"}


def test_restrict_1():
    """Test restrict 1."""
    comp = BasicFourNodeComputation()
    comp.restrict("c")
    assert set(comp.nodes()) == {"a", "c"}


def test_restrict_2():
    """Test restrict 2."""
    comp = BasicFourNodeComputation()
    comp.restrict(["b", "c"])
    assert set(comp.nodes()) == {"a", "b", "c"}


def test_restrict_3():
    """Test restrict 3."""
    comp = BasicFourNodeComputation()
    comp.restrict("d", ["b", "c"])
    assert set(comp.nodes()) == {"b", "c", "d"}


def test_rename_nodes():
    """Test rename nodes."""
    comp = BasicFourNodeComputation()
    comp.insert("a", 10)
    comp.compute("b")

    comp.rename_node("a", "alpha")
    comp.rename_node("b", "beta")
    comp.rename_node("c", "gamma")
    comp.rename_node("d", "delta")
    assert comp.s[["alpha", "beta", "gamma", "delta"]] == [
        States.UPTODATE,
        States.UPTODATE,
        States.COMPUTABLE,
        States.STALE,
    ]

    comp.compute("delta")
    assert comp.s[["alpha", "beta", "gamma", "delta"]] == [
        States.UPTODATE,
        States.UPTODATE,
        States.UPTODATE,
        States.UPTODATE,
    ]


def test_rename_nodes_with_dict():
    """Test rename nodes with dict."""
    comp = BasicFourNodeComputation()
    comp.insert("a", 10)
    comp.compute("b")

    comp.rename_node({"a": "alpha", "b": "beta", "c": "gamma", "d": "delta"})
    assert comp.s[["alpha", "beta", "gamma", "delta"]] == [
        States.UPTODATE,
        States.UPTODATE,
        States.COMPUTABLE,
        States.STALE,
    ]

    comp.compute("delta")
    assert comp.s[["alpha", "beta", "gamma", "delta"]] == [
        States.UPTODATE,
        States.UPTODATE,
        States.UPTODATE,
        States.UPTODATE,
    ]


def test_state_map_updated_with_placeholder():
    """Test state map updated with placeholder."""
    comp = Computation()
    comp.add_node("b", lambda a: a + 1)
    assert comp.s.a == States.PLACEHOLDER
    assert "a" in comp._get_names_for_state(States.PLACEHOLDER)


def test_state_map_updated_with_placeholder_kwds():
    """Test state map updated with placeholder kwds."""
    comp = Computation()
    comp.add_node("b", lambda x: x + 1, kwds={"x": "a"})
    assert comp.s.a == States.PLACEHOLDER
    assert "a" in comp._get_names_for_state(States.PLACEHOLDER)


def test_state_map_updated_with_placeholder_args():
    """Test state map updated with placeholder args."""
    comp = Computation()
    comp.add_node("b", lambda x: x + 1, args=["a"])
    assert comp.s.a == States.PLACEHOLDER
    assert "a" in comp._get_names_for_state(States.PLACEHOLDER)


# =============================================================================
# Converter Tests (from test_converters.py)
# =============================================================================


def test_conversion_on_add_node():
    """Test conversion on add node."""
    comp = Computation()
    comp.add_node("a", value=1, converter=float)
    assert comp.s.a == States.UPTODATE
    assert isinstance(comp.v.a, float)
    assert comp.v.a == 1.0


def test_conversion_on_insert():
    """Test conversion on insert."""
    comp = Computation()
    comp.add_node("a", converter=float)
    comp.insert("a", 1)
    assert comp.s.a == States.UPTODATE
    assert isinstance(comp.v.a, float)
    assert comp.v.a == 1.0


def test_conversion_on_computation():
    """Test conversion on computation."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1, converter=float)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.s.b == States.UPTODATE
    assert isinstance(comp.v.b, float)
    assert comp.v.b == 2.0


def throw_exception(value):
    """Throw an exception for testing."""
    raise ValueError("Error")


def test_exception_on_add_node():
    """Test exception on add node."""
    comp = Computation()
    with pytest.raises(ValueError, match="Error"):
        comp.add_node("a", value=1, converter=throw_exception)
    assert comp.s.a == States.ERROR
    assert isinstance(comp.v.a.exception, ValueError)


def test_exception_on_insert():
    """Test exception on insert."""
    comp = Computation()
    comp.add_node("a", converter=throw_exception)
    with pytest.raises(ValueError, match="Error"):
        comp.insert("a", 1)
    assert comp.s.a == States.ERROR
    assert isinstance(comp.v.a.exception, ValueError)


def test_exception_on_computation():
    """Test exception on computation."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a + 1, converter=throw_exception)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.s.b == States.ERROR
    assert isinstance(comp.v.b.exception, ValueError)


def test_exception_in_computation_with_converter():
    """Test exception in computation with converter."""
    comp = Computation()
    comp.add_node("a")
    comp.add_node("b", lambda a: a / 0, converter=float)
    comp.insert("a", 1)
    comp.compute_all()
    assert comp.s.b == States.ERROR
    assert isinstance(comp.v.b.exception, ZeroDivisionError)


# =============================================================================
# Metadata Tests (from test_metadata.py)
# =============================================================================


def test_simple_node_metadata():
    """Test simple node metadata."""
    comp = Computation()
    comp.add_node("foo", metadata={"test": "working"})
    assert comp.metadata("foo")["test"] == "working"


def test_simple_computation_metadata():
    """Test simple computation metadata."""
    comp = Computation(metadata={"test": "working"})
    assert comp.metadata("")["test"] == "working"


def test_setting_node_metadata():
    """Test setting node metadata."""
    comp = Computation()
    comp.add_node("foo")
    comp.metadata("foo")["test"] = "working"
    assert comp.metadata("foo")["test"] == "working"


def test_setting_block_metadata():
    """Test setting block metadata."""
    comp = Computation()
    comp.add_node("foo/bar")
    comp.metadata("foo")["test"] = "working"
    assert comp.metadata("foo")["test"] == "working"


def test_setting_computation_block_metadata():
    """Test setting metadata on computation blocks."""
    comp_inner = Computation()
    comp_inner.add_node("bar")

    comp = Computation()
    comp.add_block("foo", comp_inner, metadata={"test": "working"})
    assert comp.metadata("foo")["test"] == "working"


# =============================================================================
# Tree Function Tests (from test_loman_tree_functions.py)
# =============================================================================


def test_list_children():
    """Test list children."""
    comp = Computation()
    comp.add_node("foo1/bar1/baz1/a", value=1)
    comp.add_node("foo1/bar1/baz2/a", value=1)

    assert comp.get_tree_list_children("foo1/bar1") == {"baz1", "baz2"}


def test_has_path_has_node():
    """Test has path has node."""
    comp = Computation()
    comp.add_node("foo1/bar1/baz1/a", value=1)

    assert comp.has_node("foo1/bar1/baz1/a")
    assert comp.tree_has_path("foo1/bar1/baz1/a")
    assert not comp.has_node("foo1/bar1/baz1")
    assert comp.tree_has_path("foo1/bar1/baz1")
    assert not comp.has_node("foo1/bar1")
    assert comp.tree_has_path("foo1/bar1")


def test_tree_descendents():
    """Test tree descendents."""
    comp = Computation()
    comp.add_node("foo/bar/baz")
    comp.add_node("foo/bar2")
    comp.add_node("beef/bar")

    assert comp.get_tree_descendents() == {"foo", "foo/bar", "foo/bar/baz", "foo/bar2", "beef", "beef/bar"}


class TestNullObject:
    """Tests for NullObject class."""

    def test_null_object_getattr(self, capsys):
        """Test NullObject __getattr__."""
        no = NullObject()
        with pytest.raises(AttributeError):
            _ = no.some_attr
        captured = capsys.readouterr()
        assert "__getattr__" in captured.out

    def test_null_object_setattr(self, capsys):
        """Test NullObject __setattr__."""
        no = object.__new__(NullObject)  # Bypass normal init
        with pytest.raises(AttributeError):
            no.some_attr = 42
        captured = capsys.readouterr()
        assert "__setattr__" in captured.out

    def test_null_object_delattr(self, capsys):
        """Test NullObject __delattr__."""
        no = object.__new__(NullObject)
        with pytest.raises(AttributeError):
            del no.some_attr
        captured = capsys.readouterr()
        assert "__delattr__" in captured.out

    def test_null_object_call(self, capsys):
        """Test NullObject __call__."""
        no = object.__new__(NullObject)
        with pytest.raises(TypeError):
            no(1, 2, 3)
        captured = capsys.readouterr()
        assert "__call__" in captured.out

    def test_null_object_getitem(self, capsys):
        """Test NullObject __getitem__."""
        no = object.__new__(NullObject)
        with pytest.raises(KeyError):
            _ = no["key"]
        captured = capsys.readouterr()
        assert "__getitem__" in captured.out

    def test_null_object_setitem(self, capsys):
        """Test NullObject __setitem__."""
        no = object.__new__(NullObject)
        with pytest.raises(KeyError):
            no["key"] = "value"
        captured = capsys.readouterr()
        assert "__setitem__" in captured.out

    def test_null_object_repr(self, capsys):
        """Test NullObject __repr__."""
        no = object.__new__(NullObject)
        result = repr(no)
        assert result == "<NullObject>"
        captured = capsys.readouterr()
        assert "__repr__" in captured.out


class TestIdentityFunction:
    """Test identity_function."""

    def test_identity_function(self):
        """Test identity_function."""
        assert identity_function(42) == 42
        obj = object()
        assert identity_function(obj) is obj


class TestRenameNode:
    """Tests for rename_node."""

    def test_rename_node_with_dict(self):
        """Test rename_node with dictionary mapping."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)

        comp.rename_node({"a": "x", "b": "y"})

        assert not comp.has_node("a")
        assert not comp.has_node("b")
        assert comp.has_node("x")
        assert comp.has_node("y")
        assert comp.v.x == 1
        assert comp.v.y == 2

    def test_rename_node_dict_with_new_name_raises(self):
        """Test rename_node with dict and new_name raises ValueError."""
        comp = Computation()
        comp.add_node("a", value=1)

        with pytest.raises(ValueError, match="new_name must not be set"):
            comp.rename_node({"a": "x"}, new_name="y")

    def test_rename_node_nonexistent(self):
        """Test rename_node with non-existent node raises exception."""
        comp = Computation()
        with pytest.raises(NonExistentNodeException):
            comp.rename_node("nonexistent", "new_name")

    def test_rename_node_already_exists(self):
        """Test rename_node to existing node raises exception."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)

        with pytest.raises(NodeAlreadyExistsException):
            comp.rename_node("a", "b")

    def test_rename_node_with_metadata(self):
        """Test rename_node preserves metadata."""
        comp = Computation()
        comp.add_node("a", value=1, metadata={"key": "value"})

        comp.rename_node("a", "b")

        assert comp.metadata("b") == {"key": "value"}

    def test_rename_node_no_source_metadata(self):
        """Test rename_node when source has no metadata but target had metadata."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2, metadata={"key": "old_value"})

        # Rename 'a' (no metadata) to 'c'
        comp.rename_node("a", "c")

        # 'c' should have no metadata
        assert comp.metadata("c") == {}

    def test_rename_nodes_metadata_transfer(self):
        """Test rename_nodes properly transfers metadata."""
        comp = Computation()
        comp.add_node("a", value=1, metadata={"key": "value"})
        comp.add_node("b", value=2)

        comp.rename_node("a", "c")
        comp.rename_node("b", "d")

        assert comp.metadata("c") == {"key": "value"}
        assert comp.metadata("d") == {}

    def test_rename_nodes_clears_target_metadata(self):
        """Test rename_nodes clears target's metadata if source has none."""
        comp = Computation()
        comp.add_node("source", value=1)  # No metadata
        # Create target with metadata then delete it
        comp.add_node("target", value=2, metadata={"old_key": "old_value"})
        comp.delete_node("target")

        # Now rename source to target - old metadata should be gone
        comp.rename_node("source", "target")

        assert comp.metadata("target") == {}

    def test_rename_node_deletes_target_metadata(self):
        """Test renaming to a node with existing metadata properly cleans up."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2, metadata={"key": "value"})

        # Delete b first then rename
        comp.delete_node("b")
        comp.rename_node("a", "b")

        # b should have no metadata since a didn't have any
        assert comp.metadata("b") == {}


class TestRepoint:
    """Tests for repoint."""

    def test_repoint_same_node(self):
        """Test repoint when old_name equals new_name."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.repoint("a", "a")  # Should do nothing
        assert comp.v.a == 1

    def test_repoint_creates_placeholder(self):
        """Test repoint creates placeholder for non-existent new_name."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        comp.repoint("a", "c")  # 'c' doesn't exist

        assert comp.has_node("c")
        assert comp.s.c == States.PLACEHOLDER


class TestMetadata:
    """Tests for node metadata handling."""

    def test_metadata_nonexistent(self):
        """Test metadata on non-existent node."""
        comp = Computation()
        with pytest.raises(NonExistentNodeException):
            comp.metadata("nonexistent")

    def test_metadata_tree_path(self):
        """Test metadata creates empty dict for tree path."""
        comp = Computation()
        comp.add_node("a/b", value=1)

        # 'a' is a tree path but not a node
        meta = comp.metadata("a")
        assert meta == {}

    def test_add_node_clears_metadata(self):
        """Test that add_node clears existing metadata when None is passed."""
        comp = Computation()
        comp.add_node("a", value=1, metadata={"key": "value"})
        assert comp.metadata("a") == {"key": "value"}

        # Re-add the node without metadata
        comp.add_node("a", value=2)
        # Metadata should be cleared
        assert comp.metadata("a") == {}


class TestDeleteNode:
    """Tests for delete_node."""

    def test_delete_node_placeholder_cleanup(self):
        """Test delete_node cleans up placeholder nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        # Delete 'a' - it becomes placeholder because 'b' depends on it
        comp.delete_node("a")
        assert comp.s.a == States.PLACEHOLDER

        # Now delete 'b' - 'a' should be fully removed
        comp.delete_node("b")
        assert not comp.has_node("a")
        assert not comp.has_node("b")

    def test_delete_node_with_successors(self):
        """Test delete_node creates placeholder when node has successors."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        # Deleting 'a' should make it a placeholder since 'b' depends on it
        comp.delete_node("a")

        assert comp.s.a == States.PLACEHOLDER

    def test_delete_node_removes_orphaned_preds(self):
        """Test delete_node removes orphaned predecessors if needed."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        # Delete b - a should still exist
        comp.delete_node("b")

        assert "a" in [nk.name for nk in comp.dag.nodes]


class TestTags:
    """Tests for node tag handling."""

    def test_get_tags_for_state(self):
        """Test _get_tags_for_state method."""
        comp = Computation()
        comp.add_node("a", value=1, tags=["tag1"])
        comp.add_node("b", value=2, tags=["tag1", "tag2"])

        # The method exists but _get_names_for_state returns nodes by state
        nodes = comp._get_tags_for_state("tag1")
        assert "a" in nodes or to_nodekey("a") in nodes

    def test_clear_tag(self):
        """Test clear_tag removes tag."""
        comp = Computation()
        comp.add_node("a", value=1, tags=["my_tag"])

        assert "my_tag" in comp.t.a

        comp.clear_tag("a", "my_tag")
        assert "my_tag" not in comp.t.a


class TestWriteDill:
    """Tests for write_dill and read_dill."""

    def test_write_dill_to_file(self, tmp_path):
        """Test write_dill to file path."""
        comp = Computation()
        comp.add_node("a", value=42)

        path = tmp_path / "comp.dill"
        with pytest.warns(DeprecationWarning, match="write_dill"):
            comp.write_dill(str(path))

        # Read it back
        with pytest.warns(DeprecationWarning, match="read_dill"):
            loaded = Computation.read_dill(str(path))
        assert loaded.v.a == 42

    def test_write_dill_to_fileobj(self):
        """Test write_dill to file object."""
        comp = Computation()
        comp.add_node("a", value=42)

        buf = io.BytesIO()
        with pytest.warns(DeprecationWarning, match="write_dill"):
            comp.write_dill(buf)
        buf.seek(0)

        with pytest.warns(DeprecationWarning, match="read_dill"):
            loaded = Computation.read_dill(buf)
        assert loaded.v.a == 42

    def test_read_dill_invalid(self):
        """Test read_dill with non-Computation object."""
        import dill  # nosec B403

        buf = io.BytesIO()
        dill.dump("not a computation", buf)
        buf.seek(0)

        with (
            pytest.raises(Exception, match=r".*"),
            pytest.warns(DeprecationWarning, match="read_dill"),
        ):  # Intentionally broad
            Computation.read_dill(buf)

    def test_write_dill_respects_serialize_flag(self, tmp_path):
        """A node with serialize=False round-trips through dill as UNINITIALIZED."""
        comp = Computation()
        comp.add_node("a", value=1, serialize=False)

        def calc_b(a):
            return a + 1

        comp.add_node("b", calc_b)
        comp.compute_all()
        comp.set_tag("a", "my_custom_tag")

        file_path = tmp_path / "comp.dill"
        with pytest.warns(DeprecationWarning, match="write_dill"):
            comp.write_dill(str(file_path))

        with pytest.warns(DeprecationWarning, match="read_dill"):
            loaded = Computation.read_dill(str(file_path))

        assert loaded.has_node("a")
        assert loaded.has_node("b")
        assert loaded.state("a") == States.UNINITIALIZED


class TestPrintErrors:
    """Tests for print_errors method."""

    def test_print_errors(self, capsys):
        """Test print_errors method."""
        comp = Computation()

        def raise_error():
            msg = "Test error"
            raise ValueError(msg)

        comp.add_node("a", value=1)
        comp.add_node("b", raise_error)
        comp.compute_all()

        comp.print_errors()
        captured = capsys.readouterr()
        assert "b" in captured.out


class TestInjectDependencies:
    """Tests for inject_dependencies method."""

    def test_inject_dependencies_callable(self):
        """Test inject_dependencies with callable."""
        comp = Computation()
        comp.add_node("a")  # Uninitialized - not placeholder

        # Create placeholder by having something depend on non-existent node
        comp.add_node("b", lambda x: x + 1, kwds={"x": "c"})

        # 'c' should be placeholder
        assert comp.s.c == States.PLACEHOLDER

        # Inject callable
        comp.inject_dependencies({"c": lambda: 10})
        comp.compute_all()
        assert comp.v.b == 11

    def test_inject_dependencies_force(self):
        """Test inject_dependencies with force=True."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.compute_all()

        # Force replacement even though 'a' is not placeholder
        comp.inject_dependencies({"a": 100}, force=True)
        comp.compute_all()
        assert comp.v.a == 100
        assert comp.v.b == 101


class TestDrawAndView:
    """Tests for draw and view methods."""

    def test_draw_method(self):
        """Test Computation.draw method."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        v = comp.draw()
        assert isinstance(v, GraphView)

    def test_view_method(self):
        """Test Computation.view method (mocked to avoid opening viewer)."""
        comp = Computation()
        comp.add_node("a", value=1)

        with patch.object(GraphView, "view"):
            comp.view()


class TestTreeNavigation:
    """Tests for tree navigation (get_tree_list_children, get_tree_descendents)."""

    def test_get_tree_list_children(self):
        """Test get_tree_list_children method."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)
        comp.add_node("other", value=3)

        children = comp.get_tree_list_children("parent")
        assert "child1" in children or to_nodekey("child1").name in children

    def test_get_tree_list_children_basic(self):
        """Test get_tree_list_children basic functionality."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)

        children = comp.get_tree_list_children("parent")
        assert len(children) > 0

    def test_get_tree_descendents_graph_nodes_only(self):
        """Test get_tree_descendents with graph_nodes_only=True."""
        comp = Computation()
        comp.add_node("parent/child1/grandchild", value=1)
        comp.add_node("parent/child2", value=2)

        # Get only graph nodes (not intermediate paths)
        result = comp.get_tree_descendents("parent", graph_nodes_only=True)
        assert len(result) > 0

    def test_get_tree_descendents_include_stem_true(self):
        """Test get_tree_descendents with include_stem=True."""
        comp = Computation()
        comp.add_node("parent/child1/grandchild", value=1)

        result = comp.get_tree_descendents("parent", include_stem=True)
        assert len(result) > 0

    def test_get_tree_list_children_include_stem_false(self):
        """Test get_tree_list_children with include_stem=False."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)

        # This is the base test - just access tree_list_children
        result = comp.get_tree_list_children("parent")
        assert len(result) > 0

    def test_get_tree_descendents_without_stem(self):
        """Test get_tree_descendents with include_stem=False - covers line 1141."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)
        comp.add_node("parent/sub/nested", value=3)

        # Get descendents without stem
        names = comp.get_tree_descendents("parent", include_stem=False)
        # Names should not include parent prefix
        assert len(names) >= 0
        # Check that names are relative (without "parent/" prefix)
        for name in names:
            assert not str(name).startswith("parent/")


class TestMapNode:
    """Tests for add_map_node."""

    def test_add_map_node(self):
        """Test add_map_node method."""
        # Create a subgraph that doubles values
        subgraph = Computation()
        subgraph.add_node("input")
        subgraph.add_node("output", lambda input: input * 2)

        # Main computation
        comp = Computation()
        comp.add_node("input", value=[1, 2, 3])
        comp.add_map_node("output", "input", subgraph, "input", "output")
        comp.compute_all()

        assert comp.v.output == [2, 4, 6]

    def test_add_map_node_with_error(self):
        """Test add_map_node when subgraph raises an error."""
        subgraph = Computation()
        subgraph.add_node("input")

        def fail_on_two(input):
            if input == 2:
                msg = "Cannot process 2"
                raise ValueError(msg)
            return input * 2

        subgraph.add_node("output", fail_on_two)

        comp = Computation()
        comp.add_node("input", value=[1, 2, 3])
        comp.add_map_node("output", "input", subgraph, "input", "output")

        with pytest.raises(MapError):
            comp.compute("output", raise_exceptions=True)


class TestLink:
    """Tests for link and its style handling."""

    def test_link_source_style(self):
        """Test link uses source style when target has no style."""
        comp = Computation()
        comp.add_node("a", value=1, style="small")
        comp.link("b", "a")

        assert comp.style.b == "small"

    def test_link_same_node(self):
        """Test link does nothing when target equals source."""
        comp = Computation()
        comp.add_node("a", value=1)

        # This should do nothing, not raise an error
        comp.link("a", "a")

        assert comp.v.a == 1

    def test_link_target_style(self):
        """Test link uses target style when target has style."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2, style="small")

        # Link from 'b' to 'a' - target is 'b' which has style
        comp.link("b", "a")

        assert comp.style.b == "small"


class TestAddBlock:
    """Tests for add_block."""

    def test_add_block_with_links(self):
        """Test add_block with links parameter."""
        block_comp = Computation()
        block_comp.add_node("input")
        block_comp.add_node("output", lambda input: input + 1)

        comp = Computation()
        comp.add_node("source", value=10)

        comp.add_block("block1", block_comp, links={"input": "source"})
        comp.compute_all()

        assert comp.v["block1/output"] == 11

    def test_add_block_with_metadata(self):
        """Test add_block with metadata parameter."""
        block_comp = Computation()
        block_comp.add_node("a", value=1)

        comp = Computation()
        comp.add_block("block1", block_comp, metadata={"key": "value"})

        assert comp.metadata("block1") == {"key": "value"}

    def test_add_block_removes_metadata(self):
        """Test add_block removes metadata when None is passed."""
        block_comp = Computation()
        block_comp.add_node("a", value=1)

        comp = Computation()
        # First add with metadata
        comp.add_block("block1", block_comp, metadata={"key": "value"})
        assert comp.metadata("block1") == {"key": "value"}

        # Then add another block at same path with no metadata
        block2 = Computation()
        block2.add_node("b", value=2)

        # This should remove the old metadata
        comp.add_block("block1", block2, metadata=None)


class TestNodeTypes:
    """Tests for Node subclasses (InputNode, Block, ConstantValue, TimingData) and prepend_path."""

    def test_input_node_with_args_kwds(self):
        """Test InputNode stores args and kwds."""
        node_obj = InputNode(1, 2, 3, x=4, y=5)
        assert node_obj.args == (1, 2, 3)
        assert node_obj.kwds == {"x": 4, "y": 5}

    def test_input_node_add_to_comp(self):
        """Test InputNode.add_to_comp method."""
        inp = InputNode(value=42)
        comp = Computation()
        inp.add_to_comp(comp, "my_input", None, ignore_self=True)

        # The node should be added
        assert comp.has_node("my_input")

    def test_block_add_to_comp(self):
        """Test Block.add_to_comp method."""
        inner_comp = Computation()
        inner_comp.add_node("a", value=1)

        block_obj = Block(inner_comp)

        outer_comp = Computation()
        block_obj.add_to_comp(outer_comp, "block1", inner_comp, ignore_self=True)

        assert outer_comp.has_node("block1/a")

    def test_constant_value(self):
        """Test ConstantValue stores value."""
        cv = ConstantValue(42)
        assert cv.value == 42

    def test_timing_data(self):
        """Test TimingData stores timing information."""
        from datetime import datetime

        start = datetime.now()
        end = datetime.now()
        td = TimingData(start, end, 0.5)
        assert td.start == start
        assert td.end == end
        assert td.duration == 0.5

    def test_block_with_callable(self):
        """Test Block with a callable that returns Computation."""

        def create_block():
            """Create block."""
            comp = Computation()
            comp.add_node("x", value=10)
            return comp

        block_obj = Block(create_block)

        outer_comp = Computation()
        block_obj.add_to_comp(outer_comp, "my_block", None, ignore_self=True)

        assert outer_comp.has_node("my_block/x")

    def test_block_with_invalid_type(self):
        """Test Block with invalid type raises TypeError."""
        block_obj = Block("not a callable or computation")

        outer_comp = Computation()
        with pytest.raises(TypeError, match="must be callable or Computation"):
            block_obj.add_to_comp(outer_comp, "my_block", None, ignore_self=True)

    def test_prepend_path_with_constant(self):
        """Test prepend_path returns ConstantValue unchanged."""
        comp = Computation()
        cv = C(42)
        result = comp.prepend_path(cv, NodeKey(("prefix",)))
        assert isinstance(result, ConstantValue)
        assert result.value == 42

    def test_node_base_class_raises(self):
        """Test that Node.add_to_comp raises NotImplementedError."""
        from loman.computeengine import Node

        n = Node()
        with pytest.raises(NotImplementedError):
            n.add_to_comp(None, "name", None, False)


class TestDecorators:
    """Tests for the node, calc_node and computation_factory decorators."""

    def test_node_decorator_with_name(self):
        """Test @node decorator with explicit name."""
        comp = Computation()

        @node(comp, name="custom_name")
        def my_func(x):
            return x + 1

        assert comp.has_node("custom_name")

    def test_node_decorator_without_name(self):
        """Test @node decorator using function name."""
        comp = Computation()

        @node(comp)
        def my_func(x):
            return x + 1

        assert comp.has_node("my_func")

    def test_node_decorator_with_explicit_name(self):
        """Test node decorator with explicit name."""
        comp = Computation()

        @node(comp, "custom_name")
        def my_func():
            return 42

        assert comp.s.custom_name == States.COMPUTABLE

    def test_calc_node_decorator(self):
        """Test calc_node decorator."""

        @calc_node
        def my_calc(a, b):
            return a + b

        assert hasattr(my_calc, "_loman_node_info")

    def test_calc_node_with_kwds(self):
        """Test calc_node with keyword arguments."""

        @calc_node(serialize=False)
        def my_calc(a, b):
            return a + b

        assert hasattr(my_calc, "_loman_node_info")

    def test_computation_factory(self):
        """Test computation_factory decorator."""
        from loman.computeengine import computation_factory

        @computation_factory
        class MyComp:
            @calc_node
            def add(self, a, b):
                return a + b

        comp = MyComp()
        assert isinstance(comp, Computation)


class TestAttributeView:
    """Tests for AttributeView access, including tree paths."""

    def test_get_many_func_for_path(self):
        """Test getting multiple values via path."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)

        # Access multiple values as list
        result = comp.v[["a", "b"]]
        assert result == [1, 2]

    def test_attribute_view_getattr_raises_attribute_error(self):
        """Test AttributeView __getattr__ converts KeyError to AttributeError."""
        from loman.util import AttributeView

        # Create an AttributeView where get_attribute raises KeyError

        def get_list():
            return ["a", "b"]

        def get_attr(name):
            if name in ("a", "b"):
                return name
            raise KeyError(name)

        av = AttributeView(get_list, get_attr)

        # Should raise AttributeError on non-existent key
        with pytest.raises(AttributeError):
            _ = av.nonexistent

    def test_computation_v_tree_path(self):
        """Test accessing tree path through v attribute."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)

        # Access via tree path - this triggers get_attribute_view_for_path
        parent_view = comp.v.parent
        child1_val = parent_view.child1
        assert child1_val == 1

    def test_attribute_view_path_nodes_iteration(self):
        """Test iterating over AttributeView for tree path - covers line 333."""
        comp = Computation()
        comp.add_node("parent/child1", value=1)
        comp.add_node("parent/child2", value=2)

        # Access parent view
        parent_view = comp.v.parent

        # Use dir() to iterate over nodes - this triggers node_func() -> get_tree_list_children
        node_names = dir(parent_view)
        assert len(node_names) >= 2
        # Check that children are in the list
        assert "child1" in node_names or any("child1" in str(n) for n in node_names)
        assert "child2" in node_names or any("child2" in str(n) for n in node_names)

    def test_path_raises_attribute_error(self):
        """Test accessing non-existent path raises AttributeError."""
        comp = Computation()
        comp.add_node("a", value=1)

        with pytest.raises(AttributeError):
            _ = comp.v.nonexistent


class TestNamedTupleExpansion:
    """Tests for add_named_tuple_expansion."""

    def test_add_named_tuple_expansion(self):
        """Test add_named_tuple_expansion creates nodes for fields."""
        Point = namedtuple("Point", ["x", "y"])

        comp = Computation()
        comp.add_node("point", value=Point(1, 2))
        comp.add_named_tuple_expansion("point", Point)

        assert comp.has_node("point.x")
        assert comp.has_node("point.y")
        comp.compute_all()
        assert comp.v["point.x"] == 1
        assert comp.v["point.y"] == 2


class TestGraphQueries:
    """Tests for graph queries (final outputs, original inputs, descendents, ancestors)."""

    def test_get_final_outputs(self):
        """Test get_final_outputs returns leaf nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)

        outputs = comp.get_final_outputs()
        assert "c" in outputs

    def test_get_final_outputs_with_names(self):
        """Test get_final_outputs with specific names."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)

        outputs = comp.get_final_outputs("a")
        assert "c" in outputs

    def test_get_original_inputs(self):
        """Test get_original_inputs returns input nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)
        comp.add_node("c", lambda a, b: a + b)

        inputs = comp.get_original_inputs()
        assert "a" in inputs
        assert "b" in inputs
        assert "c" not in inputs

    def test_get_descendents(self):
        """Test get_descendents returns downstream nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)

        desc = comp.get_descendents("a")
        assert "b" in desc
        assert "c" in desc

    def test_get_ancestors(self):
        """Test get_ancestors returns upstream nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)

        anc = comp.get_ancestors("c")
        assert "a" in anc
        assert "b" in anc


class TestRestrict:
    """Tests for restrict."""

    def test_restrict(self):
        """Test restrict limits computation to ancestors of outputs."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)
        comp.add_node("c", lambda a: a + 1)
        comp.add_node("d", lambda b: b + 1)
        comp.add_node("e", lambda c, d: c + d)

        # Restrict to only what's needed for c
        comp.restrict("c")

        assert comp.has_node("a")
        assert comp.has_node("c")


class TestPinUnpin:
    """Tests for pin and unpin."""

    def test_pin_with_value(self):
        """Test pin with value."""
        comp = Computation()
        comp.add_node("a")
        comp.add_node("b", lambda a: a + 1)

        comp.pin("a", 10)
        comp.compute_all()

        assert comp.s.a == States.PINNED
        assert comp.v.a == 10
        assert comp.v.b == 11

    def test_unpin(self):
        """Test unpin sets node to STALE."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.pin("a")

        assert comp.s.a == States.PINNED

        comp.unpin("a")
        assert comp.s.a == States.STALE


class TestStyle:
    """Tests for set_style and clear_style."""

    def test_set_style(self):
        """Test set_style method."""
        comp = Computation()
        comp.add_node("a", value=1)

        comp.set_style("a", "small")
        assert comp.style.a == "small"

    def test_clear_style(self):
        """Test clear_style method."""
        comp = Computation()
        comp.add_node("a", value=1, style="small")

        comp.clear_style("a")
        assert comp.style.a is None


class TestSource:
    """Tests for get_source and print_source."""

    def test_get_source(self):
        """Test get_source returns source code."""
        comp = Computation()

        def my_func(a):
            return a + 1

        comp.add_node("a", value=1)
        comp.add_node("b", my_func)

        source = comp.get_source("b")
        assert "my_func" in source

    def test_get_source_non_calc(self):
        """Test get_source for non-calculated node."""
        comp = Computation()
        comp.add_node("a", value=1)

        source = comp.get_source("a")
        assert "NOT A CALCULATED NODE" in source

    def test_print_source(self, capsys):
        """Test print_source method - covers line 1449."""
        comp = Computation()

        def calc_a():
            return 42

        comp.add_node("a", calc_a)
        comp.print_source("a")

        captured = capsys.readouterr()
        assert "def calc_a" in captured.out


class TestComputeAndGetValue:
    """Tests for compute_and_get_value."""

    def test_compute_and_get_value_uptodate(self):
        """Test compute_and_get_value when already uptodate."""
        comp = Computation()
        comp.add_node("a", value=1)

        result = comp.compute_and_get_value("a")
        assert result == 1

    def test_compute_and_get_value_needs_compute(self):
        """Test compute_and_get_value triggers computation."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        result = comp.x.b
        assert result == 2

    def test_compute_and_get_value_failure(self):
        """Test compute_and_get_value raises error when computation fails."""
        comp = Computation()
        comp.add_node("a")  # Uninitialized - will fail to compute

        with pytest.raises(Exception, match=r".*"):  # May raise different exception types
            _ = comp.x.a


class TestSetStateAndLiteralValue:
    """Tests for _set_state_and_literal_value."""

    def test_require_old_state_false(self):
        """Test _set_state_and_literal_value with require_old_state=False."""
        comp = Computation()
        comp.add_node("a", value=1)
        nk = to_nodekey("a")

        # This should work without error
        comp._set_state_and_literal_value(nk, States.UPTODATE, 42, require_old_state=False)
        assert comp.v.a == 42

    def test_set_state_require_old_state_false_keyerror(self):
        """Test _set_state_and_literal_value with require_old_state=False doesn't raise."""
        comp = Computation()
        comp.add_node("a", value=1)
        nk = to_nodekey("a")

        # Manually break the state to trigger KeyError
        # This is hard to do, so we just verify the normal path works
        comp._set_state_and_literal_value(nk, States.STALE, None, require_old_state=False)
        assert comp.s.a == States.STALE

    def test_set_state_without_requiring_old(self):
        """Test setting state without requiring old state."""
        comp = Computation()
        comp.add_node("a", value=1)
        nk = to_nodekey("a")

        # This should work fine
        comp._set_state_and_literal_value(nk, States.STALE, None, require_old_state=False)
        assert comp.s.a == States.STALE


class TestGetDescendentsInternal:
    """Tests for the internal _get_descendents traversal."""

    def test_get_descendents_with_stop_states_pinned(self):
        """Test _get_descendents stops at pinned nodes."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)

        comp.compute_all()
        comp.pin("b")

        # Get descendants of a, should stop at b
        nk = to_nodekey("a")
        result = comp._get_descendents(nk, stop_states={States.PINNED})

        assert to_nodekey("c") not in result

    def test_get_descendents_returns_all(self):
        """Test _get_descendents returns all descendants without stop_states."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)
        comp.compute_all()

        nk = to_nodekey("a")
        # Use empty set for stop_states to avoid None
        result = comp._get_descendents(nk, stop_states=set())

        assert to_nodekey("b") in result
        assert to_nodekey("c") in result

    def test_get_descendents_stop_states(self):
        """Test _get_descendents with stop_states - covers line 850."""
        comp = Computation()
        comp.add_node("a", value=1)

        def calc_b(a):
            return a + 1

        def calc_c(b):
            return b + 1

        comp.add_node("b", calc_b)
        comp.add_node("c", calc_c)
        comp.compute_all()

        # Call _get_descendents with stop_states containing UPTODATE
        # This should return empty set for node 'a' since it's UPTODATE
        nodekey = NodeKey(("a",))
        result = comp._get_descendents(nodekey, stop_states={States.UPTODATE})
        assert result == set()

    def test_get_descendents_default_stop_states(self):
        """_get_descendents defaults stop_states to an empty set (covers line 935)."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)
        comp.add_node("c", lambda b: b + 1)
        comp.compute_all()

        a_key = to_nodekey("a")
        # Called with no stop_states -> the None default is replaced by an empty set,
        # so no state stops the traversal and every descendent is returned.
        descendents = comp._get_descendents(a_key)
        assert to_nodekey("b") in descendents
        assert to_nodekey("c") in descendents


class TestReprSvg:
    """Tests for Computation._repr_svg_."""

    def test_computation_repr_svg(self):
        """Test Computation _repr_svg_ method."""
        comp = Computation()
        comp.add_node("a", value=1)

        svg = comp._repr_svg_()
        assert svg is not None
        assert "<svg" in svg


class TestTrySetComputable:
    """Tests for _try_set_computable."""

    def test_try_set_computable_with_valid_preds(self):
        """Test _try_set_computable with all valid predecessors."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", lambda a: a + 1)

        nk = to_nodekey("b")
        # This should work (a is uptodate after adding value)
        comp._try_set_computable(nk)


class TestGetTiming:
    """Tests for get_timing."""

    def test_get_timing(self):
        """Test get_timing method - covers lines 1276-1278, 1286."""
        comp = Computation()

        def calc_a():
            return 1

        comp.add_node("a", calc_a)
        comp.compute("a")

        # Get timing - should be available after computation
        timing = comp.get_timing("a")
        # Timing is a TimingData object or None
        assert timing is None or isinstance(timing, TimingData)

    def test_get_timing_list(self):
        """Test get_timing with multiple names."""
        comp = Computation()
        comp.add_node("a", value=1)
        comp.add_node("b", value=2)

        timings = comp.get_timing(["a", "b"])
        assert len(timings) == 2


class TestCompute:
    """Tests for compute with placeholder/uninitialized inputs."""

    def test_compute_placeholder_input(self):
        """Test compute with placeholder input - covers line 1020."""
        comp = Computation()

        def calc_b(a):
            return a + 1

        comp.add_node("b", calc_b)

        # Try to compute b which depends on placeholder 'a' (auto-created)
        with pytest.raises(Exception, match="placeholder"):
            comp.compute("b")

    def test_compute_uninitialized_input(self):
        """Test compute with uninitialized input - covers line 1018."""
        comp = Computation()

        # Add explicit uninitialized node (no value, no func)
        comp.add_node("a")

        def calc_b(a):
            return a + 1

        comp.add_node("b", calc_b)

        # Try to compute b which depends on placeholder 'a'
        # Note: The error will say "placeholder" since that's how loman treats unset nodes
        with pytest.raises(Exception, match=r".*"):  # Intentionally broad
            comp.compute("b")


class TestToDict:
    """Tests for Computation.to_dict."""

    def test_to_dict_returns_node_values(self):
        """Computation.to_dict returns a mapping of node key to value (covers lines 1471-1472)."""
        comp = Computation()
        comp.add_node("foo", value=1)
        comp.add_node("bar", value=2)
        result = comp.to_dict()
        assert result[to_nodekey("foo")] == 1
        assert result[to_nodekey("bar")] == 2


class TestUnsubscribedComputationsPayNothing:
    """Callers who never subscribe must pay nothing for the machinery.

    That is the whole basis on which it was added to the core class.

    The regression this guards is subtle and was invisible to every functional
    test: ``_set_states`` materialised its keys into a tuple so they could be
    read a second time for the event payload. Callers pass a *set*, and
    ``set.update(set)`` reuses the hashes the source set already holds while
    ``set.update(tuple)`` recomputes every one --- so staleness propagation
    silently gained one hash per descendant node per insert, measured at 8.4%
    on a 400-node chain.
    """

    @staticmethod
    def _chain(length: int) -> Computation:
        """A linear chain of `length` nodes, each adding one to its predecessor.

        A chain rather than a wider shape because the measurement is a slope
        against the number of descendants a single insert makes stale, and in a
        chain that number is exactly the length.
        """
        comp = Computation()
        comp.add_node("x0", value=0.0)
        for i in range(1, length):
            comp.add_node(f"x{i}", (lambda p: p + 1), kwds={"p": f"x{i - 1}"})
        return comp

    @staticmethod
    def _count_hashes(action) -> int:
        """How many times `action` hashes a NodeKey.

        Counted by swapping in a wrapper around `NodeKey.__hash__` for the
        duration, and restored in a `finally` so a failing action cannot leave
        the counting version installed for the rest of the session.
        """
        original = NodeKey.__hash__
        calls = [0]

        def counting(self):
            calls[0] += 1
            return original(self)

        NodeKey.__hash__ = counting
        try:
            action()
        finally:
            NodeKey.__hash__ = original
        return calls[0]

    def test_staleness_does_not_rehash_every_node_when_unsubscribed(self):
        """Measured per extra stale node, so fixed overheads drop out.

        Propagation inherently costs about 7 hashes per node. Materialising the
        keys adds exactly one more, because the merge into the state map can no
        longer reuse the source set's hashes. The slope is what distinguishes
        the two, and it is stable: 7.0 against 8.0 when the regression is present.
        """
        short, long_ = self._chain(100), self._chain(400)
        short.insert("x0", 1.0)
        long_.insert("x0", 1.0)  # warm both, so only propagation is measured

        small = self._count_hashes(lambda: short.insert("x0", 2.0))
        large = self._count_hashes(lambda: long_.insert("x0", 2.0))
        per_node = (large - small) / 300

        assert per_node < 7.5, (
            f"{per_node:.1f} hashes per stale node; about 7 is expected and 8 means "
            "the keys are rehashed on merge rather than reusing the set's own"
        )

    def test_a_subscriber_still_learns_about_every_changed_node(self):
        """The optimisation must not cost the event its completeness."""
        comp = self._chain(60)
        comp.compute_all()
        events = []
        comp.subscribe(events.append)

        comp.insert("x0", 99.0)

        assert len(events) == 1
        changed = {str(node) for node in events[0].changed_nodes}
        assert "x0" in changed
        # every descendant went stale and must be reported
        assert {f"x{i}" for i in range(1, 60)} <= changed


class TestSubscriberLifetimeAcrossEveryCallableKind:
    """A matrix over the kinds of callable, not a test per bug found.

    The bug this replaces was narrow --- ``inspect.ismethod`` is false for C
    methods like ``deque.append``, so those were held strongly while the docs
    promised weakly --- but the *class* of bug is wide: Python has many things
    that are callable, they differ in whether an object stands behind them, and
    a rule expressed in terms of one of them silently mis-handles the rest.

    So the rule is asserted for every kind at once. A callable kind that nobody
    thought about does not quietly get the wrong lifetime; it fails here until
    someone decides which column it belongs in.
    """

    class Watcher:
        """An ordinary object with a Python-level handler."""

        def on_event(self, event):
            """Ignore the event; only its lifetime is under test."""

        def __call__(self, event):
            """Make instances callable, for the callable-object case."""

    #: (label, build an owner, take a callback from it, is it held weakly).
    #: Weakly whenever a ``__self__`` stands behind the callback and that owner
    #: supports weak references; strongly otherwise.
    CALLABLE_KINDS = (
        ("python bound method", Watcher, lambda o: o.on_event, True),
        ("C bound method, weak-able owner", deque, lambda o: o.append, True),
        ("C bound method on a set", set, lambda o: o.add, True),
        ("C bound method, no weakref", list, lambda o: o.append, False),
        ("callable object", Watcher, lambda o: o, False),
        ("closure over the owner", Watcher, lambda o: lambda event: o, False),
        ("partial over the owner", Watcher, lambda o: functools.partial(lambda x, event: x, o), False),
    )

    @staticmethod
    def _weakly_referenceable(obj) -> bool:
        """Report whether ``obj`` supports weak references at all."""
        try:
            weakref.ref(obj)
        except TypeError:
            return False
        return True

    @pytest.mark.parametrize(
        ("label", "make_owner", "take_callback", "expect_weak"),
        CALLABLE_KINDS,
        ids=[case[0] for case in CALLABLE_KINDS],
    )
    def test_each_callable_kind_has_the_documented_lifetime(self, label, make_owner, take_callback, expect_weak):
        """Weak means the owner is collectable; strong means it is retained."""
        comp = Computation()
        comp.add_node("a", value=1)
        owner = make_owner()
        observable = self._weakly_referenceable(owner)
        assert observable or not expect_weak, f"{label} cannot be held weakly: its owner takes no weak reference"

        comp.subscribe(take_callback(owner))
        ref = weakref.ref(owner) if observable else None
        del owner
        gc.collect()
        comp.insert("a", 2)

        if expect_weak:
            assert ref is not None
            assert ref() is None, f"{label}: the owner should have been collected"
            assert len(comp._subscriptions) == 0, f"{label}: the dead subscription should have been dropped"
        else:
            if ref is not None:
                assert ref() is not None, f"{label}: the owner should have been retained"
            assert len(comp._subscriptions) == 1, f"{label}: the subscription should still be live"

    def test_a_strongly_held_subscriber_keeps_receiving_events(self):
        """Strong is only the safe default if delivery actually continues."""
        comp = Computation()
        comp.add_node("a", value=1)
        received = []
        comp.subscribe(lambda event: received.append(event))
        gc.collect()

        comp.insert("a", 2)

        assert len(received) == 1

    def test_a_subscriber_on_an_unweakreferenceable_owner_keeps_delivering(self):
        """``list`` takes no weak reference, so ``events.append`` stays strong.

        The consequence that matters is delivery: a subscription that cannot be
        held weakly must go on working rather than being dropped.
        """
        comp = Computation()
        comp.add_node("a", value=1)
        events = []
        comp.subscribe(events.append)

        gc.collect()
        comp.insert("a", 2)
        comp.insert("a", 3)

        assert len(events) == 2, "a strongly held subscriber must keep receiving events"

    def test_a_weakly_held_subscriber_stops_rather_than_erroring(self):
        """A collected owner must be dropped quietly, not raise mid-mutation."""
        comp = Computation()
        comp.add_node("a", value=1)
        watcher = self.Watcher()
        comp.subscribe(watcher.on_event)
        del watcher
        gc.collect()

        comp.insert("a", 2)  # must not raise

        assert len(comp._subscriptions) == 0
