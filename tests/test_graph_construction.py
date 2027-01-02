"""Guard dependency wiring, invalidation and name parsing during registration."""

import inspect
import re

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from loman import Computation, States
from loman.nodekey import _parse_nodekey, parse_nodekey, to_nodekey


@given(st.text())
@example("")
@example("a//b")
@example('"quoted/slash"')
@example('"unterminated')
@example('embedded"quote')
def test_single_component_matches_parser(name):
    """The shortcut must produce the same path or the same parsing error."""
    try:
        expected = _parse_nodekey(name, 0)
    except ValueError as exc:
        with pytest.raises(type(exc), match=re.escape(str(exc))):
            parse_nodekey(name)
    else:
        assert parse_nodekey(name) == expected


def test_string_subclass_normalized():
    """A string subclass must not leak custom semantics into dictionary keys."""

    class Name(str):
        """A string that cannot itself be hashed."""

        __hash__ = None

    key = parse_nodekey(Name("price"))
    assert {key: 1}[parse_nodekey("price")] == 1


def test_new_leaves_skip_empty_work(monkeypatch):
    """Registering a fresh leaf needs neither edge removal nor a descendant walk."""
    comp = Computation()
    comp.add_node("x", value=2)
    removals = []
    walks = []
    monkeypatch.setattr(comp.dag, "remove_edges_from", removals.append)
    monkeypatch.setattr(comp, "_set_descendents", lambda key, state: walks.append(key))
    for i in range(50):
        comp.add_node(f"leaf{i}", lambda x: x + 1)
    assert not removals
    assert not walks
    assert len(comp.dag.edges) == 50


def test_replace_with_live_and_pinned_consumers():
    """Replace a placeholder then rewire its inputs without losing outgoing edges."""
    comp = Computation()
    comp.add_node("old", value=1)
    comp.add_node("new", value=4)
    comp.add_node("live", lambda mid: mid + 1)
    comp.add_node("fixed", lambda mid: mid + 2)
    assert comp.state("mid") == States.PLACEHOLDER
    comp.add_node("mid", lambda x: x * 2, args=["old"])
    comp.compute_all(raise_exceptions=True)
    comp.pin("fixed")
    events = []
    comp.subscribe(events.append)
    comp.add_node("mid", lambda new: new * 3)
    assert len(events) == 1
    assert events[0].graph_changed
    assert events[0].states == {to_nodekey("mid"): States.COMPUTABLE, to_nodekey("live"): States.STALE}
    assert set(comp.dag.predecessors(to_nodekey("mid"))) == {to_nodekey("new")}
    comp.compute_all(raise_exceptions=True)
    assert comp.value(["live", "fixed"]) == [13, 4]
    assert comp.state("fixed") == States.PINNED


def test_consumer_added_during_inspection():
    """A new node may already have a consumer by the time its inputs are wired."""
    comp = Computation()

    class Source:
        """Register a consumer while Loman discovers the function parameters."""

        @property
        def __signature__(self):
            """Create a downstream node with an initially current value."""
            comp.add_node("consumer", lambda source: source + 1, value=99)
            return inspect.Signature()

        def __call__(self):
            """Return the new source value."""
            return 3

    comp.add_node("source", Source())
    assert comp.state("consumer") == States.STALE
    comp.compute_all(raise_exceptions=True)
    assert comp.value("consumer") == 4
