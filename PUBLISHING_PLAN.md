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

## Triggering

- TestPyPI rehearsal:
  - Manual: Actions -> "Publish to TestPyPI" -> Run workflow
  - Or push tag: `test-v0.1.0rc1`

- PyPI production:
  - Create a GitHub Release (published), which triggers publish.
