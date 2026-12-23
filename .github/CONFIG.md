<!-- Copyright (c) 2025 Jebel Quant Research -->
<!-- SPDX-License-Identifier: MIT -->

# GitHub Actions Configuration

This document describes the secrets used by the Rhiza-provided GitHub Actions workflows
(`.github/workflows/rhiza_*.yml`) and how to configure them.

## GH_PAT

Some workflows need to push changes to files under `.github/workflows/` — above all the
daily sync (`rhiza_sync.yml`), since most template releases touch a workflow. The
automatic `github.token` **cannot** do that — GitHub rejects such pushes unless the
token carries the `workflow` scope — and a pull request opened with it starts no CI.
Create a Personal Access Token (PAT) with the permissions below and store it as a
repository (or organisation) secret named `GH_PAT`. The same secret lets the CI, book,
marimo, benchmark, weekly, docker and release workflows install private git dependencies.

If `GH_PAT` is not configured, workflows fall back to `github.token`.

> Older releases of this document called the secret `PAT_TOKEN`. No shipped workflow
> reads that name; a repository that still has only `PAT_TOKEN` set should add the same
> token as `GH_PAT`.

### Creating the token

**Fine-grained PAT** (recommended):

1. Go to **Settings → Developer settings → Fine-grained tokens → Generate new token**
   (<https://github.com/settings/personal-access-tokens/new>).
2. Restrict **Repository access** to the repository (or repositories) using Rhiza.
3. Under **Repository permissions**, grant:
   - **Contents**: Read and write
   - **Workflows**: Read and write
   - **Pull requests**: Read and write (needed for the scheduled sync-PR mode)
4. Generate the token and copy it.

**Classic PAT** (alternative):

1. Go to **Settings → Developer settings → Tokens (classic) → Generate new token**.
2. Select the `repo` and `workflow` scopes.
3. Generate the token and copy it.

### Storing the secret

In the repository that consumes Rhiza:

1. Go to **Settings → Secrets and variables → Actions → New repository secret**.
2. Name: `GH_PAT`
3. Value: the token created above.

Or with the GitHub CLI:

```bash
gh secret set GH_PAT
```

A PAT expires; when sync pushes start failing with a `refusing to allow ... workflow` error,
regenerate the token and update the secret.

## Daily template sync (`rhiza_sync.yml`)

Every day at 06:00 UTC the sync workflow compares `ref` in `.rhiza/template.yml` with
the template repository's latest release. When the ref is behind, the workflow bumps it,
syncs the template files with the rhiza-claude scripts that `/rhiza:update` also uses,
and opens a pull request from `rhiza/sync-<tag>`. The PR stages only paths listed in
`.rhiza/template.lock`. Merge conflicts resolve to the upstream side. A major bump (for
example `v1.x` → `v2.0.0`) is never applied automatically; the run warns and you run
`/rhiza:update` yourself. When the branch for that release already exists, later runs
skip it, so you get one PR per release.

The workflow reads the `GH_PAT` secret. Give the token the permissions listed above
(Contents, Workflows and Pull requests: read and write, or classic `repo` + `workflow`).
Without `GH_PAT` the workflow falls back to `github.token`, which has two limits:

- it cannot push a sync that changes `.github/workflows/*`, and
- GitHub does not start CI on a pull request opened with it.

To run a check right away: `gh workflow run rhiza_sync.yml`.

## Release workflow secrets (optional)

The release workflow (`.github/workflows/rhiza_release.yml`) supports additional secrets, all
optional depending on which release features you use:

| Secret | Purpose |
| --- | --- |
| `PYPI_TOKEN` | Publish the built package to PyPI. Not needed when using trusted publishing (OIDC). |
| `RELEASE_PUBLISH_CREDENTIALS` | Optional credentials input for a repository-owned custom publisher. Not needed when the extension uses OIDC. |
| `GH_PAT` | Git authentication for installing private dependencies during the release build. |
| `UV_EXTRA_INDEX_URL` | Extra package index URL (with credentials) for private dependencies. |

`GITHUB_TOKEN` is provided automatically by GitHub Actions and needs no configuration.

## Release publisher selection

Set the Actions **variable** `RELEASE_PUBLISHER` to choose package deployment:

| Value | Behaviour |
| --- | --- |
| Unset or `pypi` | Existing PyPI Trusted Publishing. `PYPI_REPOSITORY_URL` (variable) and `PYPI_TOKEN` (secret) still support PyPI-compatible custom endpoints. |
| `custom` | Run your repository-owned composite action at `.github/actions/release-publish/action.yml` (or `action.yaml`). No fallback to public PyPI. |
| `crates` | Rust projects only: `cargo publish --workspace` with a crates.io Trusted Publishing token (OIDC), no stored secret. crates.io accepts trusted publishing only for a crate that already exists, so publish the first version by hand, then add this repository's `rhiza_release.yml` and its `release` environment as the crate's trusted publisher. Any other layer fails the release. |
| `none` | Skip package publishing, retaining the other release outputs. |

No bundle syncs the custom action path: it remains repository-owned.
Commit the action before tagging the release;
it runs from that release revision with the `release` environment, `contents: read` and
`id-token: write`. It receives `artifacts-dir` (absolute path to the downloaded build
artifacts), `tag`, `version` (tag without `v`) and the optional `credentials` input.
It owns provider login, tool setup and upload, and must fail on unsuccessful publication.
Use the existing distributions rather than rebuilding them; the directory can also
contain provenance files.

For OIDC-capable feeds, obtain and immediately mask short-lived credentials in this
action. Otherwise, supply the optional `RELEASE_PUBLISH_CREDENTIALS` secret in the
format your action expects. Only that explicit secret is forwarded to the extension.
An optional `artifact-url` output supplies a public HTTPS artifact link for release notes;
omit it for private destinations and never include credentials or signed access tokens.

The private-package classifier still suppresses built-in PyPI uploads; `custom`
explicitly permits private distributions. Invalid modes, missing custom actions and
missing expected distributions fail closed. Failed required uploads prevent release
finalization. Conda recipes are generated only after successful public PyPI publication
with no `PYPI_REPOSITORY_URL` override.

This is a GitHub publishing extension, not private dependency-consumption setup or a
GitLab feature. See the
[publisher contract](https://jebel-quant.github.io/rhiza/reference/ARCHITECTURE/#repository-owned-publishing-action)
for details.

## Conda-forge recipe generation (not publication)

After a successful public PyPI upload, the release workflow's `conda` job generates a
conda-forge `meta.yaml` with grayskull for the tagged version, checks it against the
published sdist (version, source file, SHA256), and uploads it as the `conda-recipe`
workflow artifact. Set the Actions **variable** `PUBLISH_CONDA` to `false` to skip this.
Despite its name, the variable controls only *generation*. Rhiza never publishes to
conda-forge. That happens through a conda-forge feedstock, which its maintainers review
and merge. The job never blocks the release.

To regenerate the recipe for an existing release without republishing it (the job
failed, was skipped, or its artifact expired), run the recipe-only workflow. A Python
project gets it from the `github-python` bundle. It has `contents: read` and nothing else:

```bash
gh workflow run rhiza_conda_recipe.yml -f tag=v1.2.3
```

The [conda-forge recipes guide](https://jebel-quant.github.io/rhiza/development/CONDA_FORGE/)
covers the first submission through `conda-forge/staged-recipes` and later updates through
the feedstock's autotick bot, including what to review and how to keep feedstock-specific
changes.

## Private dependency secrets in other workflows

`GH_PAT` and `UV_EXTRA_INDEX_URL` are read by the CI, benchmark, CodeQL, marimo, book,
weekly and docker workflows too. The stubs that call those reusable workflows forward each secret by
name rather than with `secrets: inherit`, because GitHub only honours `inherit` when the
caller sits in the same organisation or enterprise as `jebel-quant/rhiza` — from any other
organisation the secrets simply never arrived, and private dependencies failed to install
with `could not read Password for 'https://***@github.com'` (#1689). A secret that is not
defined is forwarded empty and the workflow falls back to `github.token`, so nothing is
required for a project with no private dependencies. Pull requests from forks never receive
secrets at all, so a fork PR that needs a private dependency fails at install; that is
GitHub's rule rather than a rhiza setting.

The docker workflow is the one place the runner's git configuration cannot reach, because
`uv sync` runs inside the image build. It passes both secrets to `docker buildx build` as
BuildKit secrets instead, which exist only for that one instruction and are written into no
layer; a build argument would be readable with `docker history` (#1691). See
`docs/development/DOCKER.md` for building such an image locally.

## Private dependency setup (opt-in)

Set `RHIZA_SETUP_ENABLED=true` and commit a consumer-owned
`.github/actions/rhiza-setup/action.yml` (or `action.yaml`). The action receives
`purpose` and the optional `RHIZA_SETUP_CREDENTIALS` secret as `credentials`.
Keep provider settings inside that action; no repository variables are forwarded.
Setup exports through `GITHUB_ENV` survive an unset legacy `UV_EXTRA_INDEX_URL`
secret. Publication is independent: built-in PyPI remains the default.

For Dependabot PRs, also define `RHIZA_SETUP_CREDENTIALS` as a Dependabot secret
when setup requires it; Actions secrets are not available to those runs. The same
applies to `BOOK_SETUP_TOKEN` for deprecated book callers.

In the shipped workflows, OIDC-based setup works only in the release `build` job,
which already has `id-token: write` for attestations. CI, book, marimo, benchmark
and weekly setup support token-based authentication only.

Default setup jobs explicitly retain read-only permissions; the book build never
inherits Pages deployment permissions. A caller-only `id-token: write` grant is
insufficient for OIDC setup: opt in with a consumer-owned workflow copy granting
OIDC only to the dependency jobs, plus the matching caller grant. See the setup
contract below for the procedure. Excluded wrappers no longer receive automatic
workflow-version updates; bump their references and maintain workflow copies manually.
Pages deployment and release signing retain their existing separate permissions.
Fork PRs and `pull_request_target` fail when setup is enabled, before the action runs.

For the CodeArtifact example, IAM/OIDC configuration, workflow coverage, book-hook
migration and deferred container/AWS validation work, see the
[setup contract](https://jebel-quant.github.io/rhiza/reference/ARCHITECTURE/#consumer-owned-dependency-setup).
Rename the former book action to `rhiza-setup`, its `token` input to `credentials`,
and `BOOK_SETUP_TOKEN` to `RHIZA_SETUP_CREDENTIALS`; remove `with.book-setup` and set
`RHIZA_SETUP_ENABLED=true` instead. The old input and secret remain deprecated aliases
until the next major release. `book-setup: true` enables setup for the book job and
emits a warning. The generic action takes precedence; if absent, the old
`rhiza-book-setup` action runs with its `token` input. `RHIZA_SETUP_CREDENTIALS`
takes precedence over `BOOK_SETUP_TOKEN`. Only one action runs.

## CI profiles

Select `lean`, `standard` or `comprehensive` with `[tool.rhiza.ci].profile` in the
consumer's `pyproject.toml`. The default is `comprehensive`. Lean consolidates
quality checks and runs the primary Python version on ordinary changes; scheduled
and full manual runs restore the complete compatibility matrix. Standard moves
lowest-direct dependency testing to those broader runs. Under both Lean and
Standard, CodeQL and the marimo notebooks skip on pull requests and still run on
default-branch pushes, their schedule and manual dispatch.

`rulesets/main-branch-protection.json` requires only `ci / CI gate`, the one check
that reports under every profile. The file changes nothing on GitHub by itself:
re-apply it to the repository (see the guide) when updating from a release that
required the five per-job `ci / ...` contexts, or a Lean repository's PRs wait on
checks that never report.

See the [CI profiles guide](https://github.com/Jebel-Quant/rhiza/blob/main/docs/guides/CI_PROFILES.md)
for the per-workflow table, scope and migration.
