"""Exercise the report used after make benchmark on pull requests."""

import json

import pytest

from scripts.profile_summary import summary


@pytest.fixture
def profiles(tmp_path):
    """Populate the four workload families with representative benchmark output."""
    cases = {
        "test_targeted_plan[100]": {"width": 100},
        "test_recompute_chain[500]": {"length": 500},
        "test_recompute_fan_out[100]": {"width": 100},
        "test_recompute_fan_out[1000]": {"width": 1000},
        "test_portfolio[all-prices]": {"full": True},
        "test_portfolio[single-price]": {"full": False},
    }
    rows = []
    for name, params in cases.items():
        (tmp_path / f"targeted-{name}.prof").write_bytes(b"profile")
        rows.append({"name": name, "params": params, "stats": {"median": 0.001}, "cprofile": [{"ncalls": 1}]})
    (tmp_path / "results.json").write_text(json.dumps({"benchmarks": rows}), encoding="utf-8")
    return tmp_path


def test_profile_workloads(profiles):
    """Show both portfolio modes alongside node counts and widths."""
    report = summary(profiles)
    assert "| portfolio | All prices | 1.000 |" in report
    assert "| portfolio | Single price | 1.000 |" in report
    assert "| recompute_fan_out | 1000 leaves |" in report
    assert "| recompute_chain | 500 nodes |" in report
    assert "| plan | 100 leaves |" in report


@pytest.mark.parametrize("index", range(6))
def test_incomplete_profiles_fail(profiles, index):
    """Fail even when a missing benchmark leaves its profile file behind."""
    path = profiles / "results.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["benchmarks"].pop(index)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="benchmarks"):
        summary(profiles)


def test_empty_profile_fails(profiles):
    """A benchmark row alone cannot establish that profiling worked."""
    (profiles / "targeted-test_portfolio[all-prices].prof").write_bytes(b"")
    with pytest.raises(ValueError, match="Missing profile"):
        summary(profiles)
