"""Regression coverage for the unattended Dependabot auto-merge policy."""

from copy import deepcopy
from pathlib import Path
import sys

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.github/scripts'))
from dependabot_policy import evaluate_candidate  # noqa: E402


def test_accepts_valid_development_update() -> None:
  """Allow a verified same-repository dependency upgrade."""
  eligible, _ = evaluate_candidate(_candidate())

  assert eligible  # noqa: SCS108


@pytest.mark.parametrize(
  ('old', 'new', 'update'),
  [
    ('3.20', '3.21', 'minor'),
    ('2024.2', '2025.1', 'major'),
    ('2026.5.20', '2026.11.20', 'minor'),
    ('1.2.3', '1.2.3.1', 'patch'),
    ('6', '7', 'major'),
    ('2.10', '4.0', 'major'),
  ],
)
def test_accepts_numeric_versions(old: str, new: str, update: str) -> None:
  """Accept strict upgrades of versions with one to four numeric parts."""
  candidate = _candidate()
  _bump(candidate, 'dev-lib', old, new, update)

  assert evaluate_candidate(candidate) == (True, 'eligible')  # noqa: SCS108


@pytest.mark.parametrize(
  ('name', 'kind'),
  [
    ('runtime-lib', 'direct:production'),
    ('dev-lib', 'direct:development'),
    ('shared-lib', 'direct:production'),
    ('deep-lib', 'indirect'),
  ],
)
def test_accepts_every_dependency_type(name: str, kind: str) -> None:
  """Merge production, development, shared and indirect upgrades."""
  candidate = _candidate()
  _reset_to_unchanged(candidate)
  _bump(candidate, name, '1.0.0', '2.0.0', 'major', kind)

  assert evaluate_candidate(candidate) == (True, 'eligible')  # noqa: SCS108


@pytest.mark.parametrize('group', ['main', 'dev'])
def test_accepts_plain_constraint_change(group: str) -> None:
  """Allow a version constraint bump together with its lock upgrade."""
  candidate = _candidate()
  _reset_to_unchanged(candidate)
  name = 'runtime-lib' if group == 'main' else 'dev-lib'
  _bump(candidate, name, '1.0.0', '2.0.0', 'major', 'direct:production')
  _change_manifest(candidate, group, name, '^2.0')

  assert evaluate_candidate(candidate) == (True, 'eligible')  # noqa: SCS108


def test_accepts_grouped_update_with_transitive_changes() -> None:
  """Let unreported transitive packages move, appear or disappear."""
  candidate = _candidate()
  _bump(candidate, 'runtime-lib', '1.0.0', '1.0.1', 'patch',
        'direct:production')
  candidate['base_lock']['package'].append(
    _package_fixture('gone-lib', '1.0.0', ['main']),
  )
  _package(candidate['head_lock'], 'deep-lib')['version'] = '0.9.0'
  candidate['head_lock']['package'].append(
    _package_fixture('new-lib', '1.0.0', ['main']),
  )

  assert evaluate_candidate(candidate) == (True, 'eligible')  # noqa: SCS108


@pytest.mark.parametrize(
  ('old', 'new'),
  [
    ('2.9.0', '2.10.0rc1'),
    ('2.9.0b0', '2.10.0'),
    ('2.9.0', '2.8.0'),
    ('2.9', '2.9.0'),
    ('2.9.0', '2.10.0.0.1'),
  ],
)
def test_rejects_unsupported_or_non_upgrade(old: str, new: str) -> None:
  """Keep pre-releases, downgrades and odd versions manual."""
  candidate = _candidate()
  _bump(candidate, 'dev-lib', old, new, 'minor')

  eligible, _ = evaluate_candidate(candidate)

  assert not eligible  # noqa: SCS108


@pytest.mark.parametrize('name', ['runtime-lib', 'dev-lib', 'shared-lib'])
def test_rejects_unreported_direct_update(name: str) -> None:
  """Require metadata for every direct dependency that changes version."""
  candidate = _candidate()
  _reset_to_unchanged(candidate)
  _bump(candidate, 'deep-lib', '1.0.0', '1.0.1', 'patch', 'indirect')
  _package(candidate['head_lock'], name)['version'] = '1.0.1'

  assert evaluate_candidate(candidate) == (  # noqa: SCS108
    False, 'unreported_direct_update',
  )


@pytest.mark.parametrize(
  ('group', 'name', 'value'),
  [
    ('main', 'python', '3.12.0'),
    ('main', 'added-lib', '^1.0'),
    ('dev', 'added-lib', '^1.0'),
    ('main', 'runtime-lib', {'version': '^2.0', 'extras': ['all']}),
    ('dev', 'dev-lib', {'git': 'https://example.invalid/repo'}),
  ],
)
def test_rejects_other_manifest_edits(
  group: str,
  name: str,
  value: object,
) -> None:
  """Reject python, dependency set, source and extra changes."""
  candidate = _candidate()
  _reset_to_unchanged(candidate)
  _bump(candidate, 'runtime-lib', '1.0.0', '2.0.0', 'major',
        'direct:production')
  _change_manifest(candidate, group, name, value)

  eligible, _ = evaluate_candidate(candidate)

  assert not eligible  # noqa: SCS108


@pytest.mark.parametrize(
  'change',
  [
    'mixed', 'author', 'stale_head', 'unverified', 'two_commits',
    'dependency_type', 'update_type', 'lock_source', 'lock_format',
    'lock_hash', 'opt_in', 'other_manifest',
  ],
)
def test_rejects_ineligible_candidate(change: str) -> None:
  """Keep untrusted, stale, mixed-scope or odd candidates manual."""
  candidate = _candidate()
  _BREAKERS[change](candidate)

  eligible, _ = evaluate_candidate(candidate)

  assert not eligible  # noqa: SCS108


def _add_file(candidate: dict) -> None:
  candidate['files'].append({'filename': 'Makefile', 'status': 'modified'})
  candidate['pr']['changed_files'] = 2


def _add_source(candidate: dict) -> None:
  _package(candidate['head_lock'], 'deep-lib')['source'] = {'type': 'git'}


def _change_other_manifest(candidate: dict) -> None:
  candidate['head_pyproject'] = deepcopy(candidate['head_pyproject'])
  candidate['head_pyproject']['project'] = {'name': 'other'}
  candidate['files'].append(
    {'filename': 'pyproject.toml', 'status': 'modified'},
  )
  candidate['pr']['changed_files'] = 2


_BREAKERS = {
  'mixed': _add_file,
  'author': lambda c: c['pr']['user'].update(login='maintainer'),
  'stale_head': lambda c: c['pr']['head'].update(sha='b' * 40),
  'unverified': lambda c: c['commits'][0]['commit'].update(
    verification={'verified': False},
  ),
  'two_commits': lambda c: c['pr'].update(commits=2),
  'dependency_type': lambda c: c['metadata'][0].update(
    dependencyType='unknown',
  ),
  'update_type': lambda c: c['metadata'][0].update(
    updateType='version-update:semver-patch',
  ),
  'lock_source': _add_source,
  'lock_format': lambda c: c['head_lock']['metadata'].update(
    {'lock-version': '3.0'},
  ),
  'lock_hash': lambda c: c['head_lock']['metadata'].update(
    {'content-hash': 'other'},
  ),
  'opt_in': lambda c: c.update(enabled=False),
  'other_manifest': _change_other_manifest,
}


def _reset_to_unchanged(candidate: dict) -> None:
  candidate['metadata'] = []
  _package(candidate['head_lock'], 'dev-lib')['version'] = '1.0.0'
  _package(candidate['base_lock'], 'dev-lib')['version'] = '1.0.0'


def _bump(
  candidate: dict,
  name: str,
  old: str,
  new: str,
  update: str,
  kind: str = 'direct:development',
) -> None:
  _package(candidate['base_lock'], name)['version'] = old
  _package(candidate['head_lock'], name)['version'] = new
  template = _dependency_fixture()['metadata'][0]
  others = [
    item for item in candidate['metadata'] if item['dependencyName'] != name
  ]
  entry = {
    **template,
    'dependencyName': name,
    'dependencyType': kind,
    'updateType': f'version-update:semver-{update}',
    'prevVersion': old,
    'newVersion': new,
  }
  candidate['metadata'] = [*others, entry]


def _package(lock: dict, name: str) -> dict:
  return next(item for item in lock['package'] if item['name'] == name)


def _change_manifest(
  candidate: dict,
  group: str,
  name: str,
  value: object,
) -> None:
  head = deepcopy(candidate['head_pyproject'])
  poetry = head['tool']['poetry']
  if group == 'dev':
    poetry = poetry['group']['dev']
  poetry['dependencies'][name] = value
  candidate['head_pyproject'] = head
  candidate['head_lock']['metadata']['content-hash'] = 'new-hash'
  candidate['files'].append(
    {'filename': 'pyproject.toml', 'status': 'modified'},
  )
  candidate['pr']['changed_files'] = 2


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
        'dependencies': {
          'python': '3.11.5',
          'runtime-lib': '^1.0',
          'shared-lib': '^1.0',
        },
        'group': {
          'dev': {
            'dependencies': {
              'dev-lib': '^2.5',
              'shared-lib': '^1.0',
            },
          },
        },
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
    _package_fixture('shared-lib', '1.0.0', ['main', 'dev']),
    _package_fixture('deep-lib', '1.0.0', ['main']),
  ]
  return {'metadata': metadata, 'package': packages}


def _package_fixture(name: str, version: str, groups: list[str]) -> dict:
  return {
    'name': name,
    'version': version,
    'groups': groups,
    'dependencies': {},
  }


@pytest.mark.parametrize(
  'applies_to', ['version-updates', 'security-updates'],
)
def test_each_update_kind_has_one_catch_all_group(applies_to: str) -> None:
  """Use a single group so PRs do not race each other on poetry.lock."""
  config = yaml.safe_load((ROOT / '.github/dependabot.yml').read_text())
  pip_updates = [
    update for update in config['updates']
    if update['package-ecosystem'] == 'pip'
    and update['directory'] == '/'
  ]

  assert len(pip_updates) == 1  # noqa: SCS108
  groups = [
    group for group in pip_updates[0]['groups'].values()
    if group.get('applies-to') == applies_to
  ]

  assert len(groups) == 1  # noqa: SCS108
  assert 'dependency-type' not in groups[0]  # noqa: SCS108
  assert groups[0]['patterns'] == ['*']  # noqa: SCS108
  assert set(groups[0]['update-types']) == {  # noqa: SCS108
    'major', 'minor', 'patch',
  }
