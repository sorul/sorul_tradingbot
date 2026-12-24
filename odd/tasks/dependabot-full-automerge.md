# Dependabot full auto-merge

## Objective
Dependabot updates (production, development, indirect) merge into master
without human action once `quality` and `policy` pass.

## Why
Production bumps fail CI (stale requirements.txt) and policy keeps them manual.
The user accepts unattended production upgrades.

## Scope and constraints
- Keep trust checks: bot author, one verified commit, only pyproject.toml and
  poetry.lock, no custom sources, strict upgrades, required CI checks.
- No push, no live execution. No AI attribution in commits.

## Tasks
- [x] T1 Remove requirements.txt, its sync tests and Makefile export.
      Keep a test that tradeo is an exact published pin, any version.
- [x] T2 Policy accepts production and indirect updates and 1-4 part
      numeric versions; python constraint changes stay manual.
- [x] T3 One Dependabot group for version updates, one for security.
- [x] T4 Update .github/DEPENDABOT.md, docs and README.

Route: delegated writer (2+ non-trivial files).

## Checks
flake8 and pytest.

## Evidence

- T1: `requirements.txt`, its two sync tests and `make requirements` removed.
  No RED applies (removal and a relaxed pin assertion).
- T2/T3 RED: `pytest tests/test_dependabot_policy.py` gave 16 failed,
  25 passed before the policy and `dependabot.yml` changed.
- GREEN: `pytest -q` gave 71 passed; `flake8 --config config/tox.ini`
  (the `make flake8` command) and the `.github/scripts tests` run exit 0.
- Workflow reread: no change needed (`poetry.lock` is about 410 kB, under the
  1 MB contents API limit).
- Real branch data with synthetic PR metadata: urllib3-2.8.1, tqdm-4.70.2,
  development-security and development-updates-d26e347775 are all eligible.
- Not run: end to end on GitHub; branch protection was not inspected.

## Known limits
- `mplfinance` is locked at `0.12.10b0`; a reported update of it is rejected
  (pre-release) and would hold back its whole group.

