"""Differential checks for targeted computation against the pre-optimisation selector."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loman import Computation, States
from loman.consts import NodeAttributes
from loman.exception import LoopDetectedError, ValidationError
from loman.nodekey import to_nodekey


class ReferenceComputation(Computation):
    """Keep the copy-and-prune algorithm from 2ddc39f independent of production traversal."""

    def _set_descendents_stale_once(self, node_key, settled):
        """Also use the original full invalidation walk for public execution comparisons."""
        self._set_descendents(node_key, States.STALE)

    def _get_calc_node_keys(self, node_key, selected=frozenset()):
        """Use two ancestor queries and NetworkX's own cycle check, ignoring earlier targets."""
        graph = nx.DiGraph()
        graph.add_nodes_from(self.dag.nodes)
        graph.add_edges_from(self.dag.edges)
        for ancestor in nx.ancestors(graph, node_key):
            if self.dag.nodes[ancestor][NodeAttributes.STATE] in (States.UPTODATE, States.PINNED):
                graph.remove_node(ancestor)
        ancestors = nx.ancestors(graph, node_key)
        for ancestor in ancestors:
            state = self.dag.nodes[ancestor][NodeAttributes.STATE]
            if state == States.UNINITIALIZED and not self.dag.pred[ancestor]:
                msg = f"Cannot compute {node_key} because {ancestor} uninitialized"
                raise ValidationError(msg)
            if state == States.PLACEHOLDER:
                msg = f"Cannot compute {node_key} because {ancestor} is placeholder"
                raise ValidationError(msg)
        return list(nx.topological_sort(graph.subgraph(ancestors | {node_key})))


def check_selection(states, edges):
    """Compare membership, ordering constraints and failures without assuming a unique sort."""
    keys = [to_nodekey(f"n{i}") for i in range(len(states))]
    target = keys[0]
    comp = Computation()
    for key, state in zip(keys, states, strict=True):
        comp.dag.add_node(key, state=state, value=key.name)
    comp.dag.add_edges_from((keys[i], keys[j]) for i, j in edges)
    before = comp.dag.copy()
    reference = ReferenceComputation()
    reference.dag = before.copy()
    try:
        expected = reference._get_calc_node_keys(target)
    except nx.NetworkXUnfeasible:
        with pytest.raises(LoopDetectedError, match="DAG cycle"):
            comp._get_calc_node_keys(target)
    except ValidationError:
        # Multiple errors can surface in different orders. Check the actual blocker.
        with pytest.raises(ValidationError) as exc:
            comp._get_calc_node_keys(target)
        active = before.subgraph(
            k for k in keys if k == target or before.nodes[k]["state"] not in (States.PINNED, States.UPTODATE)
        )
        blockers = set()
        for key in nx.ancestors(active, target):
            if before.nodes[key]["state"] == States.PLACEHOLDER:
                blockers.add(f"Cannot compute {target} because {key} is placeholder")
            if before.nodes[key]["state"] == States.UNINITIALIZED and not before.in_degree(key):
                blockers.add(f"Cannot compute {target} because {key} uninitialized")
        assert str(exc.value) in blockers
    else:
        actual = comp._get_calc_node_keys(target)
        assert Counter(actual) == Counter(expected)
        position = {key: index for index, key in enumerate(actual)}
        for parent, child in before.subgraph(actual).edges:
            assert position[parent] < position[child]
    assert nx.utils.graphs_equal(comp.dag, before)
    assert list(comp.dag) == list(before)
    assert list(comp.dag.edges) == list(before.edges)


@pytest.mark.parametrize(("left", "right"), list(product((States.STALE, States.PINNED), repeat=2)))
def test_all_three_node_graphs(left, right):
    """Cover every directed edge subset, including self-loops and cycles through a current target."""
    edges = list(product(range(3), repeat=2))
    for mask in range(1 << len(edges)):
        selected = [edge for i, edge in enumerate(edges) if mask & (1 << i)]
        try:
            check_selection([States.UPTODATE, left, right], selected)
        except AssertionError as exc:
            exc.add_note(f"Failed on edges {selected}")
            raise


@pytest.mark.property
@settings(max_examples=250, deadline=None)
@given(data=st.data(), states=st.lists(st.sampled_from(list(States)), min_size=2, max_size=12))
def test_selection_with_mixed_states(data, states):
    """Exercise every state, including invalid inputs behind current or pinned ancestors."""
    index = st.integers(0, len(states) - 1)
    edges = data.draw(st.sets(st.tuples(index, index), min_size=1, max_size=min(30, len(states) ** 2)))
    check_selection(states, edges)


def select_all(comp, targets, *, shared):
    """Collect one request's nodes, or the first failure, with or without reusing earlier walks."""
    chosen = set()
    try:
        for target in targets:
            chosen.update(comp._get_calc_node_keys(target, chosen) if shared else comp._get_calc_node_keys(target))
    except (nx.NetworkXUnfeasible, LoopDetectedError):
        return "cycle"
    except ValidationError as exc:
        return str(exc)
    return chosen


def check_shared_selection(states, edges, targets):
    """Reusing earlier targets' walks must give the outcome of walking each target alone."""
    keys = [to_nodekey(f"n{i}") for i in range(len(states))]
    comp, reference = Computation(), ReferenceComputation()
    for key, state in zip(keys, states, strict=True):
        comp.dag.add_node(key, state=state, value=key.name)
    comp.dag.add_edges_from((keys[i], keys[j]) for i, j in edges)
    before = comp.dag.copy()
    reference.dag = before.copy()
    requested = [keys[i] for i in targets]

    actual = select_all(comp, requested, shared=True)
    # Exact, including which blocker is reported and for which target.
    assert actual == select_all(comp, requested, shared=False)
    # The original algorithm may meet a different blocker first, but must agree
    # on whether the request is a selection, a cycle or a validation failure.
    expected = select_all(reference, requested, shared=False)
    if isinstance(expected, str) and expected != "cycle":
        assert isinstance(actual, str)
        assert actual != "cycle"
    else:
        assert actual == expected
    assert nx.utils.graphs_equal(comp.dag, before)


@pytest.mark.parametrize("states", list(product((States.STALE, States.PINNED, States.UNINITIALIZED), repeat=3)))
def test_shared_selection_on_all_three_node_graphs(states):
    """Request all three nodes of every wiring, so each is both a target and a possible ancestor."""
    edges = list(product(range(3), repeat=2))
    for mask in range(1 << len(edges)):
        chosen = [edge for i, edge in enumerate(edges) if mask & (1 << i)]
        try:
            check_shared_selection(states, chosen, (0, 1, 2))
        except AssertionError as exc:
            exc.add_note(f"Failed on edges {chosen}")
            raise


@pytest.mark.property
@settings(max_examples=250, deadline=None)
@given(data=st.data(), states=st.lists(st.sampled_from(list(States)), min_size=2, max_size=12))
def test_shared_selection_with_mixed_states(data, states):
    """Exercise repeated and overlapping targets in arbitrary order across every state."""
    index = st.integers(0, len(states) - 1)
    edges = data.draw(st.sets(st.tuples(index, index), min_size=1, max_size=min(30, len(states) ** 2)))
    targets = data.draw(st.lists(index, min_size=2, max_size=6))
    check_shared_selection(states, edges, targets)


def test_shared_selection_finds_cycle_through_later_current_target():
    """The first walk stops at the current target, so only that target's own walk can see the cycle."""
    # a -> b -> a, with a current and requested last.
    states = [States.UPTODATE, States.STALE]
    check_shared_selection(states, [(0, 1), (1, 0)], (1, 0))
    comp = Computation()
    a, b = to_nodekey("a"), to_nodekey("b")
    comp.dag.add_node(a, state=States.UPTODATE)
    comp.dag.add_node(b, state=States.STALE)
    comp.dag.add_edges_from([(a, b), (b, a)])
    assert select_all(comp, [b, a], shared=True) == "cycle"


def test_unknown_target_error_is_unchanged():
    """A name that is neither a node nor a block still fails in NetworkX rather than as a KeyError."""
    with pytest.raises(nx.NetworkXError, match="missing"):
        Computation().compute("missing")


def run_sequence(engine, parents, pin):
    """Record public results and execution counts across edits to a generated DAG."""
    calls = Counter()

    def function(name):
        """Record which calculations actually ran, including redundant calls."""

        def calculate(*values):
            """Use a deterministic function with a simple independent oracle."""
            calls[name] += 1
            return 1 + sum(values)

        return calculate

    with ThreadPoolExecutor(1) as executor:
        comp = engine(default_executor=executor)
        comp.add_node("x", value=2)
        for name, inputs in parents.items():
            comp.add_node(name, function(name), args=inputs, inspect=False)
        targets = list(parents)[-2:]
        history = []
        for action in ("initial", "cached", "pin", "unpin"):
            calls.clear()
            if action == "pin":
                comp.pin(pin, 101)
                comp.insert("x", 7)
            if action == "unpin":
                comp.unpin(pin)
            comp.compute(targets, raise_exceptions=True)
            expected = {"x": 2 if action in ("initial", "cached") else 7}
            for name, inputs in parents.items():
                expected[name] = 101 if action == "pin" and name == pin else 1 + sum(expected[p] for p in inputs)
            for target in targets:
                assert comp.value(target) == expected[target]
            if action == "cached":
                assert not calls
            if action == "pin":
                assert calls[pin] == 0
            history.append(({n: (comp.state(n), comp.value(n)) for n in expected}, calls.copy()))
        return history


@pytest.mark.property
@settings(max_examples=100, deadline=None)
@given(data=st.data(), size=st.integers(3, 10))
def test_public_compute_sequence(data, size):
    """Compare repeated multi-target execution, values, states and call counts on separate graphs."""
    parents = {}
    for i in range(size):
        available = ["x", *parents]
        parents[f"n{i}"] = data.draw(st.lists(st.sampled_from(available), min_size=1, unique=True))
    # Ensure the pin actually lies on a requested path, even for sparse graphs.
    pin = data.draw(st.sampled_from(list(parents)[:-2]))
    if pin not in parents[f"n{size - 1}"]:
        parents[f"n{size - 1}"].append(pin)
    assert run_sequence(Computation, parents, pin) == run_sequence(ReferenceComputation, parents, pin)


@pytest.mark.parametrize("engine", [ReferenceComputation, Computation])
@pytest.mark.parametrize("raise_exceptions", [False, True])
def test_error_and_recovery(engine, raise_exceptions):
    """A failed dependency blocks the target until changing the input allows a retry."""
    with ThreadPoolExecutor(1) as executor:
        comp = engine(default_executor=executor)
        comp.add_node("x", value=0)
        comp.add_node("ratio", lambda x: 10 / x)
        comp.add_node("result", lambda ratio: ratio + 1)
        if raise_exceptions:
            with pytest.raises(ZeroDivisionError):
                comp.compute("result", raise_exceptions=True)
        else:
            comp.compute("result")
        assert comp.state("ratio") == States.ERROR
        assert isinstance(comp.value("ratio").exception, ZeroDivisionError)
        assert comp.state("result") == States.STALE
        comp.insert("x", 2)
        comp.compute("result", raise_exceptions=True)
        assert comp.value("result") == 6
        assert comp.state("result") == States.UPTODATE


@pytest.mark.parametrize("engine", [ReferenceComputation, Computation])
def test_invalid_second_target_prevents_partial_execution(engine):
    """All targets must pass validation before even a valid branch is submitted."""
    comp = engine()
    comp.add_node("x", value=2)
    comp.add_node("valid", lambda x: x + 1)
    comp.add_node("invalid", lambda missing: missing + 1)
    with pytest.raises(ValidationError, match="missing is placeholder"):
        comp.compute(["valid", "invalid"])
    assert comp.state("valid") == States.COMPUTABLE


@pytest.mark.parametrize("engine", [ReferenceComputation, Computation])
@pytest.mark.parametrize(("target", "expected"), [("leaf", 12), ("total", 120)])
def test_generator_mutation_refreshes_shared_dependencies(engine, target, expected):
    """A repeated target or a later consumer must see an input changed between yields."""
    with ThreadPoolExecutor(1) as executor:
        comp = engine(default_executor=executor)
        comp.add_node("x", value=1)
        comp.add_node("mid", lambda x: x + 1)
        comp.add_node("leaf", lambda mid: mid + 1)
        comp.add_node("total", lambda leaf: leaf * 10)
        comp.compute("total")
        assert comp.value("total") == 30

        def targets():
            """Select while cached, invalidate the chain, then request it again."""
            yield "leaf"
            comp.insert("x", 10)
            yield target

        comp.compute(targets(), raise_exceptions=True)
        assert comp.state(target) == States.UPTODATE
        assert comp.value(target) == expected


def test_generator_keeps_work_selected_before_each_mutation():
    """Refresh traversal without discarding pending work from earlier yields."""
    comp = Computation()
    comp.add_node("x", value=1)
    comp.add_node("first", lambda x: x + 1)
    comp.add_node("second", lambda x: x + 2)
    comp.add_node("third", lambda x: x + 3)

    def targets():
        """Keep independent pending leaves across two input changes."""
        yield "first"
        comp.insert("x", 2)
        yield "second"
        comp.insert("x", 3)
        yield "third"

    comp.compute(targets(), raise_exceptions=True)
    assert comp.value(["first", "second", "third"]) == [4, 5, 6]
