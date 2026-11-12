"""Tests for ``python -m climateeval`` (:mod:`climateeval.__main__`)."""

from __future__ import annotations

import importlib
import runpy
import sys

import pytest

from climateeval import _cli


def test_main_module_exposes_the_cli_entry_point() -> None:
    # Importing must not run the CLI (no SystemExit for the missing command)
    module = importlib.import_module("climateeval.__main__")
    assert module.main is _cli.main


def test_python_m_climateeval_runs_the_cli(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["climateeval", "suites", "list", "Tier3_ecs"])
    monkeypatch.delitem(sys.modules, "climateeval.__main__", raising=False)

    runpy.run_module("climateeval", run_name="__main__")

    out = capsys.readouterr().out
    assert "Tier3_ecs  (1 diagnostic, 0 variables)" in out
    assert "Tier2_atmosphere_monthly" not in out


def test_python_m_climateeval_without_command_exits_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["climateeval"])
    monkeypatch.delitem(sys.modules, "climateeval.__main__", raising=False)

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_module("climateeval", run_name="__main__")

    assert excinfo.value.code == 2
    assert "usage: climateeval" in capsys.readouterr().err
