"""Regression coverage for published dependency declarations."""

from pathlib import Path
import re
import tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_tradeo_is_a_published_exact_dependency() -> None:
  """Require the canonical manifest to pin an exact public release."""
  pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text())
  tradeo = pyproject['tool']['poetry']['dependencies']['tradeo']

  assert isinstance(tradeo, str)  # noqa: SCS108
  assert re.fullmatch(r'==\d+\.\d+\.\d+', tradeo)  # noqa: SCS108
