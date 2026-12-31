# Loman development

Work from the repository root. Use the existing checkout in isolated runners
unless the user requests a separate worktree. No background services are needed.

## Setup

Run `make install` on a fresh checkout or after dependencies change. Use the
same command for any runner's setup hook. It checks Graphviz and the lockfile,
installs the development dependencies and extras, and registers pre-commit.

Use a shell with Bash, GNU Make and Git. If downloads or system package
installation are restricted, preinstall uv (including uvx), the Python version
in `.python-version` and Graphviz (`dot`). If the home directory is read-only,
set `XDG_CACHE_HOME` and `XDG_DATA_HOME` to writable directories before running
Make.

## Validation

Run Make targets one at a time so the repository supplies the correct plugins,
flags and thresholds.

- `make test` runs the standard suite and coverage gate.
- `make benchmark` and `make stress` run separate optional suites.
- `make help` lists available targets.
