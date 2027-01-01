"""Compatibility between string and streaming JSON, including graph keys."""

import io
import json
import math

import pytest

from loman import Computation
from loman.nodekey import parse_nodekey
from loman.serialization import ComputationSerializer
from loman.serialization import computation as codec


def negate(x):
    """An importable function for round-trip tests."""
    return -x


def test_string_matches_stream():
    """Use the streaming path as an independent JSON encoder."""
    comp = Computation(metadata={"language": "日本語"})
    comp.add_node("input", value=2.5, tags=["quote"])
    comp.add_node('book/"a/b"', negate, kwds={"x": "input"})
    comp.add_node("other", value=[None, True, math.nan, math.inf, -math.inf, -0.0, "☃\n"])
    comp.compute_all(raise_exceptions=True)
    serializer = ComputationSerializer()
    stream = io.StringIO()
    serializer.dump(comp, stream)
    payload = serializer.dumps(comp)
    assert payload == stream.getvalue()
    restored = serializer.loads(payload)
    restored.insert("input", 4)
    restored.compute_all(raise_exceptions=True)
    assert restored.value('book/"a/b"') == -4


def test_parse_each_declared_name_once(monkeypatch):
    """Fan-out should not cause a repeated parse of the same source path."""
    comp = Computation()
    comp.add_node("book/price", value=4)
    for i in range(20):
        comp.add_node(f"book/target{i}", negate, kwds={"x": "book/price"})
    serializer = ComputationSerializer()
    payload = serializer.dumps(comp)
    parsed = []

    def count(name):
        """Record the actual parsing work."""
        parsed.append(name)
        return parse_nodekey(name)

    monkeypatch.setattr(codec, "parse_nodekey", count)
    restored = serializer.loads(payload, allow_code=False)
    assert parsed == comp.nodes()
    assert list(restored.dag.edges) == list(comp.dag.edges)


@pytest.mark.parametrize("endpoint", ["src", "dst"])
def test_alternate_edge_spelling(endpoint):
    """An edge can use a leading slash even if the node table omits it."""
    comp = Computation()
    comp.add_node("x", value=3)
    comp.add_node("y", negate)
    serializer = ComputationSerializer()
    data = json.loads(serializer.dumps(comp))
    data["edges"][0][endpoint] = "/" + data["edges"][0][endpoint]
    restored = serializer.loads(json.dumps(data))
    restored.compute_all(raise_exceptions=True)
    assert restored.value("y") == -3
