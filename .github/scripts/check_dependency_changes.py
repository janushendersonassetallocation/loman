"""Set the compatibility workflow output when dependency declarations change."""

import os
import subprocess  # nosec B404: argument list with shell disabled below
from pathlib import Path


def should_run() -> bool:
    """Only skip pull requests that leave both dependency files untouched."""
    if os.environ["GITHUB_EVENT_NAME"] != "pull_request":
        return True
    base_ref = os.environ["GITHUB_BASE_REF"]
    # Git receives an argument list, so a branch name cannot become shell code.
    changed = subprocess.run(  # noqa: S603  # nosec B603
        ["/usr/bin/git", "diff", "--name-only", f"origin/{base_ref}...HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()
    return bool({"pyproject.toml", "uv.lock"}.intersection(changed))


if __name__ == "__main__":
    run = should_run()
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        output.write(f"run={str(run).lower()}\n")
    if not run:
        print("Neither pyproject.toml nor uv.lock changed; floors cannot have moved.")
