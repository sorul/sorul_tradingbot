"""Regression coverage for Dependabot's development security-update scope."""

from pathlib import Path
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.github/scripts'))
from dependabot_policy import evaluate_candidate  # noqa: E402


def test_accepts_valid_development_update() -> None:
  """Allow a verified same-repository development dependency upgrade."""
  eligible, _ = evaluate_candidate(_candidate())

  assert eligible  # noqa: SCS108


@pytest.mark.parametrize(
  'change', ['production', 'mixed', 'author', 'stale_head'],
)
def test_rejects_ineligible_candidate(change: str) -> None:
  """Keep production, mixed-scope, untrusted, or stale candidates manual."""
  candidate = _candidate()

  if change == 'production':
    candidate['metadata'][0]['dependencyType'] = 'direct:production'
  elif change == 'mixed':
    candidate['files'].append(
      {'filename': 'requirements.txt', 'status': 'modified'},
    )
    candidate['pr']['changed_files'] = 2
  elif change == 'author':
    candidate['pr']['user']['login'] = 'maintainer'
  elif change == 'stale_head':
    candidate['pr']['head']['sha'] = 'b' * 40

  eligible, _ = evaluate_candidate(candidate)

  assert not eligible  # noqa: SCS108


def _candidate() -> dict:
  head_sha = 'a' * 40
  base_sha = 'c' * 40
  return {
    'enabled': True,
    'auto_merge_cleared': True,
    'metadata_verified': True,
    **_pull_request_fixture(head_sha, base_sha),
    **_dependency_fixture(),
    'base_lock': _lock_fixture('2.9.0'),
    'head_lock': _lock_fixture('2.10.0'),
  }


def _pull_request_fixture(head_sha: str, base_sha: str) -> dict:
  repository = {'full_name': 'owner/repository', 'default_branch': 'master'}
  head = {'sha': head_sha, 'repo': {'full_name': 'owner/repository'}}
  base = {'ref': 'master', 'sha': base_sha}
  event_pr = {
    'number': 7,
    'user': {'login': 'dependabot[bot]'},
    'head': head,
    'base': base,
  }
  pr = {
    'number': 7,
    'state': 'open',
    'draft': False,
    'user': {'login': 'dependabot[bot]'},
    'head': dict(head),
    'base': dict(base),
    'commits': 1,
    'changed_files': 1,
  }
  commit = {
    'sha': head_sha,
    'author': {'login': 'dependabot[bot]'},
    'commit': {'verification': {'verified': True}},
  }
  return {
    'event': {'repository': repository, 'pull_request': event_pr},
    'pr': pr,
    'files': [{'filename': 'poetry.lock', 'status': 'modified'}],
    'commits': [commit],
  }


def _dependency_fixture() -> dict:
  pyproject = {
    'tool': {
      'poetry': {
        'dependencies': {'runtime-lib': '^1.0'},
        'group': {'dev': {'dependencies': {'dev-lib': '^2.5'}}},
      },
    },
  }
  metadata = {
    'dependencyName': 'dev-lib',
    'dependencyType': 'direct:development',
    'packageEcosystem': 'pip',
    'directory': '/',
    'targetBranch': 'master',
    'updateType': 'version-update:semver-minor',
    'prevVersion': '2.9.0',
    'newVersion': '2.10.0',
  }
  return {
    'metadata': [metadata],
    'base_pyproject': pyproject,
    'head_pyproject': pyproject,
  }


def _lock_fixture(dev_version: str) -> dict:
  metadata = {
    'lock-version': '2.1',
    'python-versions': '3.11',
    'content-hash': 'manifest-hash',
  }
  packages = [
    _package_fixture('runtime-lib', '1.0.0', ['main']),
    _package_fixture('dev-lib', dev_version, ['dev']),
  ]
  return {'metadata': metadata, 'package': packages}


def _package_fixture(name: str, version: str, groups: list[str]) -> dict:
  return {
    'name': name,
    'version': version,
    'groups': groups,
    'dependencies': {},
  }


def test_security_updates_are_grouped_as_development_dependencies() -> None:
  """Keep the security group separate and restricted to development deps."""
  config = yaml.safe_load((ROOT / '.github/dependabot.yml').read_text())
  pip_updates = [
    update for update in config['updates']
    if update['package-ecosystem'] == 'pip'
    and update['directory'] == '/'
  ]

  assert len(pip_updates) == 1  # noqa: SCS108
  groups = pip_updates[0]['groups']
  security_groups = [
    group for group in groups.values()
    if group.get('applies-to') == 'security-updates'
  ]

  assert len(security_groups) == 1  # noqa: SCS108
  security_group = security_groups[0]
  assert security_group['dependency-type'] == 'development'  # noqa: SCS108
  assert security_group['patterns'] == ['*']  # noqa: SCS108
  assert set(security_group['update-types']) == {  # noqa: SCS108
    'major', 'minor', 'patch',
  }
