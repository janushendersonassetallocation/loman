"""Check the computation profiles and format the GitHub Actions summary."""

import json
from pathlib import Path


def summary(output: Path) -> str:
    """Require profiles for the selected workloads before reporting medians."""
    rows = json.loads((output / "results.json").read_text(encoding="utf-8"))["benchmarks"]
    names = {row["name"] for row in rows}
    for prefix in ("test_targeted_", "test_recompute_chain["):
        if not any(name.startswith(prefix) for name in names):
            msg = f"No benchmarks matching {prefix}"
            raise ValueError(msg)
    required = {
        "test_recompute_fan_out[100]",
        "test_recompute_fan_out[1000]",
        "test_portfolio[all-prices]",
        "test_portfolio[single-price]",
    }
    if missing := required - names:
        msg = f"Missing benchmarks {sorted(missing)}"
        raise ValueError(msg)

    lines = ["### Computation profiles", "| Operation | Workload | Median (ms) |", "| --- | --- | ---: |"]
    for row in rows:
        name = row["name"]
        profile = output / f"targeted-{name}.prof"
        if not row.get("cprofile") or not profile.is_file() or not profile.stat().st_size:
            msg = f"Missing profile for {name}"
            raise ValueError(msg)
        operation = name.split("[")[0].removeprefix("test_").removeprefix("targeted_")
        params = row["params"]
        if operation == "portfolio":
            workload = "All prices" if params["full"] else "Single price"
        elif "length" in params:
            workload = f"{params['length']} nodes"
        else:
            workload = f"{params['width']} leaves"
        lines.append(f"| {operation} | {workload} | {row['stats']['median'] * 1000:.3f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(Path("_tests/benchmarks")))
