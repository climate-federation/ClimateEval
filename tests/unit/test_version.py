"""Test that the version is the same everywhere."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).parents[2]


def test_versions_agree() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    citation = yaml.safe_load((REPO_ROOT / "CITATION.cff").read_text("utf-8"))

    assert citation["version"] == pyproject["project"]["version"]
