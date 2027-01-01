"""Check invalidation during a run against the full walk it replaced, after every completed node.

The final states alone would not be enough: a node left current when it should
be stale is often recalculated or marked later in the same run. The oracle here
therefore runs the original walk on the states each step actually started from.
"""

from collections import deque
from concurrent.futures import Future

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import loman.computeengine as engine
from loman import Computation, States
from loman.consts import NodeAttributes
from loman.exception import LoopDetectedError
from loman.nodekey import to_nodekey
from tests.perf import chain, counting_hashes


def states_of(comp):
    """Read every node's state from the graph."""
    return {key: data[NodeAttributes.STATE] for key, data in comp.dag.nodes(data=True)}


def full_walk(dag, node_key):
    """Find what the original algorithm marked: every descendant not behind a pin."""
    found, pending = set(), [node_key]
    while pending:
        for child in dag.successors(pending.pop()):
            if child not in found and dag.nodes[child][NodeAttributes.STATE] != States.PINNED:
                found.add(child)
                pending.append(child)
    return found - {node_key}


class CheckedComputation(Computation):
    """Assert that every step leaves exactly the states a full walk would."""

    steps = 0

    def _set_descendents_stale_once(self, node_key, settled):
        """Compare states, the state index and the pending event with the full walk."""
        expected_marks = full_walk(self.dag, node_key)
        expected = states_of(self) | dict.fromkeys(expected_marks, States.STALE)
        super()._set_descendents_stale_once(node_key, settled)
        actual = states_of(self)
        assert actual == expected, f"after {node_key}"
        for state in States:
            assert self._state_map[state] == {key for key, value in actual.items() if value == state}
        if self._subscriptions:
            assert expected_marks <= self._pending_changed_nodes
        self.steps += 1


class FullWalkComputation(Computation):
    """Invalidate as the engine did before, to compare whole runs."""

    def _set_descendents_stale_once(self, node_key, settled):
        """Ignore what the run has already marked."""
        self._set_descendents(node_key, States.STALE)


class ManualExecutor:
    """Hold submitted calls until a schedule picks one, so any completion order can be replayed."""

    def __init__(self, choices=()):
        """Take the index to pick at each step, falling back to submission order."""
        self.calls = {}
        self.completed = []
        self.choices = deque(choices)

    def submit(self, func, *args):
        """Record a call without running it."""
        future = Future()
        self.calls[future] = (func, args)
        return future

    def wait(self, futures, return_when):
        """Stand in for ``concurrent.futures.wait``, completing exactly one call."""
        if len(self.completed) >= 60:
            pytest.fail("Manual schedule exceeded 60 completions")
        waiting = [future for future in self.calls if future in futures]
        chosen = waiting[self.choices.popleft() % len(waiting)] if self.choices else waiting[0]
        func, args = self.calls.pop(chosen)
        # The engine's own wrapper turns a node's exception into a result.
        self.completed.append(args[0])
        chosen.set_result(func(*args))
        return {chosen}, set(futures) - {chosen}


def build(cls, parents, *, choices=(), actions=None, converters=()):
    """Build a graph whose functions may fail, or change the computation they run in."""
    executor = ManualExecutor(choices)
    comp = cls(default_executor=executor)
    actions = actions or {}

    def function(name):
        """Make a node function which performs its scripted action first."""

        def calculate(**kwargs):
            """Fail, mutate or simply combine the inputs."""
            action = actions.get(name)
            if action == "fail":
                raise ZeroDivisionError(name)
            if action is not None:
                method, target = action
                getattr(comp, method)(target, *([0] if method == "insert" else []))
            return 1 + sum(value for value in kwargs.values() if isinstance(value, int))

        return calculate

    def bad_converter(value):
        """Fail after the node function has succeeded."""
        raise ValueError(value)

    for name, inputs in parents.items():
        if inputs:
            converter = bad_converter if name in converters else None
            comp.add_node(name, function(name), kwds={p: p for p in inputs}, converter=converter)
        else:
            comp.add_node(name, value=1)
    return comp, executor


def run(comp, executor, targets=None):
    """Require completion unless the caller explicitly checks a synthetic schedule."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "wait", executor.wait)
        if targets is None:
            comp.compute_all()
        else:
            comp._compute_nodes([to_nodekey(t) for t in targets])


def replay(cls, parents, choices, actions, converters, subscribed, initial, targets):
    """Compare termination and progress even for inconsistent synthetic states."""
    comp, executor = build(cls, parents, choices=choices, actions=actions, converters=converters)
    if subscribed:
        comp.subscribe(lambda _event: None)
    for node in parents:
        if node in initial:
            comp._set_state(to_nodekey(node), initial[node])
        comp.dag.nodes[to_nodekey(node)].setdefault(NodeAttributes.VALUE, 0)

    try:
        run(comp, executor, targets)
    except LoopDetectedError as exc:
        # Arbitrary starting states can make a child finish ahead of a parent.
        # Only accept this when the original walk stops at the same point.
        return str(exc), executor.completed, states_of(comp)
    return None, executor.completed, states_of(comp)


@st.composite
def graphs(draw, *, cyclic):
    """Draw node names with their inputs. The first node is always an input."""
    size = draw(st.integers(3, 9))
    names = [f"n{i}" for i in range(size)]
    parents = {"n0": []}
    for i in range(1, size):
        choices = names if cyclic else names[:i]
        parents[names[i]] = draw(st.lists(st.sampled_from(choices), min_size=1, max_size=3, unique=True))
    return parents


@pytest.mark.property
@pytest.mark.parametrize("cyclic", [False, True])
@pytest.mark.parametrize("subscribed", [False, True])
@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_every_step_matches_the_full_walk(data, cyclic, subscribed):
    """Start from arbitrary states and explore schedules, failures, cycles and mutating functions."""
    parents = data.draw(graphs(cyclic=cyclic))
    names = list(parents)
    name = st.sampled_from(names)
    action = st.one_of(st.just("fail"), st.tuples(st.sampled_from(["insert", "pin", "unpin", "set_stale"]), name))
    actions = data.draw(st.dictionaries(name, action, max_size=2))
    converters = data.draw(st.sets(name, max_size=1))
    choices = data.draw(st.lists(st.integers(0, 8), max_size=30))
    initial = {}
    for node in names:
        if data.draw(st.booleans()):
            state = data.draw(st.sampled_from([States.UPTODATE, States.STALE, States.COMPUTABLE, States.PINNED]))
            if state != States.COMPUTABLE or parents[node]:
                initial[node] = state
    targets = data.draw(st.none() | st.lists(name, min_size=1, unique=True))
    schedule = (parents, choices, actions, converters, subscribed, initial, targets)
    assert replay(CheckedComputation, *schedule) == replay(FullWalkComputation, *schedule)


@pytest.mark.property
@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_whole_runs_match_the_full_walk(data):
    """Repeated public edits and runs end with the same values, states and events."""
    parents = data.draw(graphs(cyclic=False))
    name = st.sampled_from(list(parents))
    edits = data.draw(
        st.lists(st.tuples(st.sampled_from(["insert", "pin", "unpin", "set_stale"]), name), min_size=1, max_size=6)
    )
    results = []
    for cls in (Computation, FullWalkComputation):
        comp, executor = build(cls, parents)
        events = []
        comp.subscribe(lambda event, events=events: events.append((event.changed_nodes, event.graph_changed)))
        # Submission order depends on set iteration, so let names decide instead.
        executor.wait = by_name(executor)
        history = []
        for index, (method, target) in enumerate([("insert", "n0"), *edits]):
            getattr(comp, method)(target, *([index] if method == "insert" else []))
            run(comp, executor)
            if index == 0:
                assert len(executor.completed) == len(parents) - 1
                assert all(comp.state(n) == States.UPTODATE for n in parents)
            history.append(
                {n: (comp.state(n), comp.value(n)) for n in parents if "value" in comp.dag.nodes[to_nodekey(n)]}
            )
        results.append((history, events))
    assert results[0] == results[1]


def by_name(executor):
    """Complete the waiting call with the smallest node name."""

    def wait(futures, return_when):
        """Pick by node key, which is the first argument of every submitted call."""
        waiting = [future for future in executor.calls if future in futures]
        chosen = min(waiting, key=lambda future: str(executor.calls[future][1][0]))
        func, args = executor.calls.pop(chosen)
        executor.completed.append(args[0])
        chosen.set_result(func(*args))
        return {chosen}, set(futures) - {chosen}

    return wait


def test_value_inserted_below_a_stale_node_is_still_marked():
    """The case that makes "stop at any stale node" wrong."""
    comp, executor = build(CheckedComputation, {"x": [], "a": ["x"], "b": ["a"], "c": ["b"]})
    comp.insert("b", 10)
    assert [comp.state(n) for n in "abc"] == [States.COMPUTABLE, States.UPTODATE, States.COMPUTABLE]
    comp.insert("x", 2)
    comp.insert("c", 20)
    assert [comp.state(n) for n in "abc"] == [States.COMPUTABLE, States.STALE, States.UPTODATE]
    run(comp, executor, ["a"])
    assert [comp.state(n) for n in "abc"] == [States.UPTODATE, States.COMPUTABLE, States.STALE]
    assert comp.steps == 1


def test_function_that_inserts_below_its_own_descendants():
    """A node function can change states mid-run, so earlier marking must be forgotten."""
    parents = {"x": [], "a": ["x"], "b": ["a"], "c": ["b"], "d": ["c"]}
    comp, executor = build(CheckedComputation, parents, actions={"b": ("insert", "d")})
    # "a" marks everything below it. "b" then makes "d" current underneath the
    # stale "c", and completing "b" has to mark "d" again.
    run(comp, executor, ["a", "b"])
    assert [comp.state(n) for n in "abcd"] == [States.UPTODATE, States.UPTODATE, States.COMPUTABLE, States.STALE]


def test_node_that_finishes_after_an_ancestor_marked_it():
    """With parallel executors a running node can be marked stale, then become current below stale nodes."""
    comp, executor = build(CheckedComputation, {"x": [], "a": ["x"], "c": ["x"], "m": ["a", "c"], "b": ["m"]})
    comp.insert("m", 10)
    # "a", "b" and "c" all start. "a" marks "m" and the running "b". Then "b"
    # finishes, and "c" must mark it again through the already stale "m".
    executor.wait = by_name(executor)
    run(comp, executor, ["a", "b", "c"])
    assert [comp.state(n) for n in "acmb"] == [States.UPTODATE, States.UPTODATE, States.COMPUTABLE, States.STALE]


def test_node_on_a_cycle_is_marked_by_its_own_descendants():
    """A cycle leaves the completed node current below the nodes it has just marked."""
    comp, executor = build(CheckedComputation, {"x": [], "n": ["x", "z"], "m": ["n"], "z": ["m"]})
    comp.insert("z", 10)
    run(comp, executor, ["n", "m"])
    assert [comp.state(n) for n in "nmz"] == [States.STALE, States.UPTODATE, States.COMPUTABLE]


@pytest.mark.parametrize("subscribed", [False, True])
def test_chain_recalculation_scales_linearly(subscribed):
    """Doubling a chain must double the work, where re-marking the rest of it each time quadrupled it."""
    counts = []
    for length in (200, 400):
        comp = chain(length, subscribed=subscribed)
        comp.compute_all()
        comp.insert("x0", 1.0)
        with counting_hashes() as calls:
            comp.compute_all()
        assert comp.value(f"x{length - 1}") == length
        counts.append(calls[0])
    assert counts[1] < 2.5 * counts[0]
