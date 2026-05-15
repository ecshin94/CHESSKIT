# PyPI Publishing Plan (Decisions Applied)

This document captures the release decisions and immediate execution plan for publishing `chesskit` to PyPI.

## Fixed Decisions

- Version source: **B** (single source from `chess.__version__`)
- Publishing auth: **B** (GitHub OIDC Trusted Publishing)
- Stability level: **A** (keep Alpha)
- Python support range: **A** (keep 3.9-3.11)
- Install/import naming: **A** (install `chesskit`, import `chess`)
- Dependency strategy: **A** (keep base minimal + extras)

## Steps 1-4 Execution

1. Policy freeze
- Completed by codifying decisions above and preserving current project metadata/classifiers.

2. Quality gates
- Run local checks:
  - `python -m pytest`
  - `python -m build`
  - `python -m twine check dist/*`

3. Packaging readiness
- Single-source versioning configured via setuptools dynamic version from `chess.__version__`.

4. TestPyPI rehearsal
- Added workflow for OIDC publish to TestPyPI:
  - `.github/workflows/publish-testpypi.yml`
- Added production workflow for PyPI release publish:
  - `.github/workflows/publish-pypi.yml`

## Required One-time Setup (GitHub + PyPI)

1. In TestPyPI project settings for `chesskit`, add Trusted Publisher:
- Owner: your GitHub org/user
- Repository: this repo
- Workflow: `.github/workflows/publish-testpypi.yml`
- Environment: `testpypi`

2. In PyPI project settings for `chesskit`, add Trusted Publisher:
- Owner: your GitHub org/user
- Repository: this repo
- Workflow: `.github/workflows/publish-pypi.yml`
- Environment: `pypi`

3. In GitHub repository settings, create environments:
- `testpypi`
- `pypi`

## Concrete Values for This Repository

Based on `pyproject.toml` URLs, expected values are:

- Owner: `ecshin94`
- Repository: `CHESS-toolkit`
- TestPyPI workflow: `.github/workflows/publish-testpypi.yml`
- PyPI workflow: `.github/workflows/publish-pypi.yml`
- Environments: `testpypi`, `pypi`

If you publish from a fork, replace Owner/Repository with the fork values.

## Recommended Environment Protection Rules

1. `testpypi` environment
- Required reviewers: Off (or 1 reviewer if team policy requires)
- Wait timer: 0 minutes
- Deployment branches/tags: No restriction (for faster rehearsal)

2. `pypi` environment
- Required reviewers: On (at least 1)
- Wait timer: 0-5 minutes (optional)
- Deployment branches/tags: Restrict to release flow only
- Recommended pattern: release event only (already enforced by workflow trigger)

Notes:
- No PyPI API token secret is needed for Trusted Publishing.
- `permissions: id-token: write` is already set in both workflows.

## UI Click Path (GitHub)

1. Repo -> `Settings` -> `Environments` -> `New environment`
2. Create `testpypi` and save rules
3. Create `pypi` and save stricter rules
4. Repo -> `Actions` -> verify workflows are visible:
   - `Publish to TestPyPI`
   - `Publish to PyPI`

## Verification Checklist

1. TestPyPI side Trusted Publisher entry matches exactly:
- Owner / Repository / Workflow / Environment (`testpypi`)

2. PyPI side Trusted Publisher entry matches exactly:
- Owner / Repository / Workflow / Environment (`pypi`)

3. Rehearsal run:
- Actions -> `Publish to TestPyPI` -> `Run workflow`
- Confirm publish step succeeds without token

4. Production run:
- Create GitHub Release as `published`
- Confirm `Publish to PyPI` workflow succeeds

## Fast Troubleshooting

- Error: `trusted publishing exchange failure` or `invalid-publisher`
  - Cause: Mismatch in Owner/Repo/Workflow/Environment values
  - Fix: Copy exact workflow path and environment name from repository settings

- Error: `environment not found`
  - Cause: GitHub Environment name typo or not created
  - Fix: Create environment names exactly as `testpypi` and `pypi`

- Error: workflow has no OIDC permission
  - Cause: Missing `id-token: write`
  - Fix: Ensure both publish jobs keep OIDC permission block

## Triggering

- TestPyPI rehearsal:
  - Manual: Actions -> "Publish to TestPyPI" -> Run workflow
  - Or push tag: `test-v0.1.0rc1`

- PyPI production:
  - Create a GitHub Release (published), which triggers publish.
