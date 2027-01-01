"""Hash and persistence invariants for immutable graph keys."""

import pickle
from copy import deepcopy

import pytest

from loman.nodekey import NodeKey


class CountingPart:
    """A hashable name that reveals repeated traversal of a path."""

    def __init__(self):
        """Start with no calls."""
        self.calls = 0

    def __hash__(self):
        """Count calls while producing a stable hash."""
        self.calls += 1
        return 42


class LabelledKey(NodeKey):
    """A user subclass with separate slot storage."""

    __slots__ = ("label_text",)


def test_hash_reuses_path():
    """Hash each path component only once, even across multiple containers."""
    path = tuple(CountingPart() for _ in range(10))
    key = NodeKey(path)
    assert all(part.calls == 0 for part in path)
    mapping = {key: 1}
    keys = {key}
    for _ in range(10):
        assert key in keys
        assert mapping[key] == 1
    assert all(part.calls == 1 for part in path)


@pytest.mark.parametrize("parts", [(), ("foo",), ("foo/bar", 3, ("x", 1))])
def test_hash_and_pickle_compatibility(parts):
    """Preserve the generated dataclass hash and keep it out of persisted data."""
    key = NodeKey(parts)
    cold = pickle.dumps(key)
    expected = hash((parts,))
    assert hash(key) == expected
    assert pickle.dumps(key) == cold
    assert hash(key) == expected
    assert {key: 1}[NodeKey(parts)] == 1


def test_hash_collision_and_equal_parts():
    """Unequal parts with equal hashes still identify different nodes."""
    first, second = CountingPart(), CountingPart()
    values = {NodeKey((first,)): 1, NodeKey((second,)): 2}
    assert values[NodeKey((first,))] == 1
    assert values[NodeKey((second,))] == 2
    assert {NodeKey((1,)): 3}[NodeKey((1.0,))] == 3


def test_copy_preserves_subclass_slots():
    """A copied key must hash its own parts, even when the original was warm."""
    key = LabelledKey((CountingPart(),))
    key.label_text = "example"
    hash(key)
    clone = deepcopy(key)
    assert clone.label_text == "example"
    assert clone.parts[0] is not key.parts[0]
    before = clone.parts[0].calls
    assert hash(clone) == hash(key)
    assert clone.parts[0].calls == before + 1


def test_failed_hash_is_not_cached():
    """Preserve lazy failure and allow a later retry."""

    class RetryPart:
        """A part whose first hash attempt fails."""

        ready = False

        def __hash__(self):
            """Only hash once ready."""
            if not self.ready:
                msg = "not ready"
                raise ValueError(msg)
            return 7

    part = RetryPart()
    key = NodeKey((part,))
    with pytest.raises(ValueError, match="not ready"):
        hash(key)
    part.ready = True
    assert hash(key) == hash(((part,),))
