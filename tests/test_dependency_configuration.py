"""Regression coverage for published dependency declarations."""

from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_tradeo_is_a_published_exact_dependency() -> None:
  """Require the canonical manifest to use the exact public release."""
  pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text())
  tradeo = pyproject['tool']['poetry']['dependencies']['tradeo']

  assert tradeo == '==0.27.0'  # noqa: SCS108


def test_production_requirements_pin_tradeo_without_local_sources() -> None:
  """Keep exported requirements independent from local package paths."""
  lines = (ROOT / 'requirements.txt').read_text().splitlines()
  tradeo_lines = [line for line in lines if line.lower().startswith('tradeo')]

  assert len(tradeo_lines) == 1  # noqa: SCS108
  assert tradeo_lines[0].startswith('tradeo==0.27.0')  # noqa: SCS108
  assert not any(line.startswith('-e ') for line in lines)  # noqa: SCS108
  assert not any('file://' in line for line in lines)  # noqa: SCS108


def test_production_requirements_match_main_poetry_lock_group() -> None:
  """Keep the committed production export aligned with the lock pins."""
  lock = tomllib.loads((ROOT / 'poetry.lock').read_text())
  main_pins = {
    (_canonical_name(package['name']), str(package['version']))
    for package in lock['package']
    if 'main' in package.get('groups', [])
  }

  assert _requirement_pins('requirements.txt') == main_pins  # noqa: SCS108


def _canonical_name(name: str) -> str:
  return re.sub(r'[-_.]+', '-', name).lower()


def _requirement_pins(path: str) -> set[tuple[str, str]]:
  lines = [
    line.strip()
    for line in (ROOT / path).read_text().splitlines()
    if line.strip() and not line.lstrip().startswith(('#', '-'))
  ]
  pins = set()

  for line in lines:
    match = re.match(
      r'^([A-Za-z0-9][A-Za-z0-9_.-]*)(?:\[[^]]+\])?==([^;\s]+)',
      line,
    )
    assert match is not None, (  # noqa: SCS108
      f'Expected an exact requirement pin: {line}'
    )
    pins.add((_canonical_name(match.group(1)), match.group(2)))

  assert len(pins) == len(lines), (  # noqa: SCS108
    'Expected unique production requirement pins'
  )
  return pins
