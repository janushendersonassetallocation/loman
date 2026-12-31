"""Check every ordered field of targeted plans against a reachability-based reference."""

import networkx as nx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from loman import Computation, ExecutionPlan, States, ValidationReport
from loman.nodekey import to_nodekey
from tests.perf import counting_hashes, fan_out


def reference_order(dag, requested, current, blocked):
    """Keep the original tie-break for otherwise independent runnable nodes."""
    # Sparse NetworkX views can iterate a set directly. Reconstruct the old
    # insertion sequence here only for ordering, so hash collisions cannot
    # cause a spurious mismatch against the graph-ordered reachability oracle.
    seen = set()
    satisfied = set()
    stack = list(reversed(requested))
    while stack:
        key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        if key in current:
            satisfied.add(key)
        else:
            stack.extend(reversed(list(dag.predecessors(key))))
    return tuple(nx.topological_sort(dag.subgraph((seen - satisfied) - set(blocked))))


def reference_plan(dag, executors, targets):
    """Use transitive closure on small graphs, independently of the planner's traversal."""
    requested = tuple(dict.fromkeys(targets))
    current = {k for k, state in dag.nodes.data("state") if state in (States.PINNED, States.UPTODATE)}
    # Cut incoming edges at satisfied nodes for selection only. Validation sees
    # all original edges between selected nodes, including edges into pins.
    cut = dag.copy()
    cut.remove_edges_from(dag.in_edges(current))
    reachable = nx.transitive_closure(cut, reflexive=True)
    selected = [k for k in dag if any(reachable.has_edge(k, t) for t in requested)]
    pending = set(selected) - current
    closure = nx.transitive_closure(dag.subgraph(selected))
    components = {}
    for k in selected:
        if closure.has_edge(k, k):
            cycle = tuple(n for n in selected if closure.has_edge(k, n) and closure.has_edge(n, k))
            components[cycle] = None

    states = {k: dag.nodes[k]["state"] for k in selected}
    validation = ValidationReport(
        cycles=tuple(components),
        placeholders=tuple(k for k in selected if states[k] == States.PLACEHOLDER),
        uninitialized_inputs=tuple(
            k
            for k in selected
            if k in pending and states[k] not in (States.ERROR, States.PLACEHOLDER) and dag.nodes[k].get("func") is None
        ),
        error_nodes=tuple(k for k in selected if states[k] == States.ERROR),
        missing_executors=tuple(
            (k, dag.nodes[k]["executor"])
            for k in selected
            if k in pending
            and dag.nodes[k].get("func") is not None
            and dag.nodes[k].get("executor") is not None
            and dag.nodes[k]["executor"] not in executors
        ),
    )
    # The most specific reason wins when multiple findings apply to one node.
    reasons = dict.fromkeys(validation.placeholders, "Node has no definition")
    reasons.update(dict.fromkeys(validation.uninitialized_inputs, "Input value has not been supplied"))
    reasons.update(dict.fromkeys(validation.error_nodes, "Previous calculation failed"))
    for cycle in validation.cycles:
        reasons.update(dict.fromkeys(cycle, f"Dependency cycle: {', '.join(map(str, cycle))}"))
    for k, executor in validation.missing_executors:
        reasons[k] = f"Executor {executor!r} is not configured"

    paths = nx.transitive_closure(dag.subgraph(pending), reflexive=True)
    blockers = {k: tuple(b for b in selected if b in reasons and paths.has_edge(b, k)) for k in selected}
    blocked = tuple(k for k in selected if blockers[k])
    order = reference_order(dag, requested, current, blocked)
    assert set(order) == pending - set(blocked)
    return ExecutionPlan(
        targets=requested,
        execution_order=order,
        current_nodes=tuple(k for k in selected if k in current),
        blocked_nodes=blocked,
        node_states=tuple(states.items()),
        blocked_by=tuple((k, blockers[k]) for k in blocked),
        blocker_reasons=tuple((k, reasons[k]) for k in selected if k in reasons),
        executor_assignments=tuple((k, dag.nodes[k].get("executor") or "default") for k in order),
        validation=validation,
    )


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(data=st.data(), size=st.integers(1, 10))
def test_targeted_plan_matches_reachability(data, size):
    """Vary state, topology, target order and executor availability, including invalid graphs."""
    comp = Computation()
    comp.executor_map["pool"] = comp.default_executor
    keys = [to_nodekey(f"node{i}") for i in range(size)]
    node = st.sampled_from(keys)
    for key in keys:
        state = data.draw(st.sampled_from(list(States)))
        func = None if state in (States.PLACEHOLDER, States.UNINITIALIZED) else sum
        executor = data.draw(st.sampled_from([None, "pool", "missing"]))
        comp.dag.add_node(key, state=state, func=func, executor=executor)
    comp.dag.add_edges_from(data.draw(st.lists(st.tuples(node, node), max_size=30)))
    targets = data.draw(st.lists(node, max_size=12))
    before = comp.dag.copy()
    expected = reference_plan(comp.dag, comp.executor_map, targets)
    assert comp.plan(targets) == expected
    assert nx.utils.graphs_equal(comp.dag, before)


def test_targeted_plan_preserves_cycles_and_blockers_across_pin():
    """A pin breaks blocker propagation but cannot erase a selected structural cycle."""
    comp = Computation()
    comp.add_node("cached", lambda pending: pending)
    comp.add_node("pending", lambda cached: cached)
    comp.pin("cached", 1)
    comp.add_node("bad", lambda: 0, executor="missing")
    comp.add_node("result", lambda pending, bad: pending + bad)
    comp.add_node("ready", lambda cached: cached + 1)
    targets = [to_nodekey(k) for k in ("ready", "result", "ready")]
    plan = comp.plan(targets)
    assert plan == reference_plan(comp.dag, comp.executor_map, targets)
    assert plan.execution_order == (to_nodekey("ready"),)
    assert dict(plan.blocked_by)[to_nodekey("result")] == (to_nodekey("pending"), to_nodekey("bad"))


def test_sparse_plan_retains_graph_order():
    """Insertion order of reported states differs from target order on a wide graph."""
    comp = fan_out(100)
    targets = [to_nodekey(k) for k in ("n99", "n1", "n0", "n1")]
    assert comp.plan(targets) == reference_plan(comp.dag, comp.executor_map, targets)


@pytest.mark.parametrize("last", [False, True])
def test_targeted_plan_hash_growth(last):
    """Allow one insertion-order scan for a late leaf and bounded work for an early one."""
    counts = []
    for width in (100, 1_000):
        comp = fan_out(width)
        target = f"n{width - 1}" if last else "n0"
        with counting_hashes() as calls:
            plan = comp.plan(target)
        assert plan.execution_order == (to_nodekey(target),)
        counts.append(calls[0])

    # Leave room for differences in NetworkX versions. Previously each extra
    # leaf incurred 13 hashes regardless of the target's insertion position.
    assert counts[1] - counts[0] <= (2 * 900 if last else 100)
