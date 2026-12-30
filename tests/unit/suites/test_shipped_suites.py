"""Structural checks applied to every suite shipped with ClimateEval.

The suites are discovered by glob, so a new ``src/climateeval/suites/*.yml``
is covered automatically.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from climateeval import Variable, VerticalLevel
from climateeval._utils import str_to_object
from climateeval._variable import VARIABLES
from climateeval.data import DataSource, DataSourceGenerator
from climateeval.data._esmvaltool_intake import ESMValToolIntakeDataSourceGenerator
from climateeval.diags._base import Diagnostic
from climateeval.diags.complex import ComplexDiagnostic
from climateeval.diags.simple import SimpleDiagnostic
from climateeval.suites import Suite

if TYPE_CHECKING:
    from collections.abc import Generator

SUITES_DIR = Path(str(resources.files("climateeval.suites")))
SUITE_FILES = sorted(SUITES_DIR.glob("*.yml"))

all_suites = pytest.mark.parametrize("suite_file", SUITE_FILES, ids=lambda p: p.stem)


@pytest.fixture(autouse=True)
def no_intake_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep building a suite from discovering CMIP6 data on the test machine."""

    def generate(_self: Any, _variable: Variable) -> Generator[DataSource]:
        yield from ()

    monkeypatch.setattr(ESMValToolIntakeDataSourceGenerator, "generate", generate)


def _definition(suite_file: Path) -> list[dict[str, Any]]:
    return yaml.safe_load(suite_file.read_text(encoding="utf-8"))


def _variable_entries(suite_file: Path) -> list[tuple[str, dict[str, Any]]]:
    """All ``(diagnostic name, variable entry)`` pairs of a suite."""
    return [
        (diagnostic["name"], entry)
        for diagnostic in _definition(suite_file)
        for entry in diagnostic.get("variables", [])
    ]


def test_suites_are_discovered() -> None:
    names = {path.stem for path in SUITE_FILES}
    # One suite of each tier; guards against the glob silently finding nothing.
    assert {"Tier1_sanity_checks", "Tier2_atmosphere_monthly", "Tier3_ecs"} <= names


@all_suites
def test_suite_loads_by_name(suite_file: Path) -> None:
    suite = Suite(suite_file.stem)
    assert suite.name == suite_file.stem
    assert suite._suite_definition_file == suite_file
    assert isinstance(suite._suite_definition, list)
    assert suite._suite_definition, "a shipped suite must define diagnostics"


@all_suites
def test_diagnostic_names_are_unique(suite_file: Path) -> None:
    names = [diagnostic["name"] for diagnostic in _definition(suite_file)]
    assert all(isinstance(name, str) and name for name in names)
    assert len(set(names)) == len(names)


@all_suites
def test_diagnostic_classes_resolve(suite_file: Path) -> None:
    for diagnostic in _definition(suite_file):
        diagnostic_cls = str_to_object(diagnostic["diagnostic"])
        assert isinstance(diagnostic_cls, type), diagnostic["name"]
        assert issubclass(diagnostic_cls, Diagnostic), diagnostic["name"]
        # The key each kind of diagnostic is configured with
        if issubclass(diagnostic_cls, SimpleDiagnostic):
            assert diagnostic.get("variables"), diagnostic["name"]
        else:
            assert issubclass(diagnostic_cls, ComplexDiagnostic)
            assert "additional_diagnostic_kwargs" in diagnostic, diagnostic["name"]


@all_suites
def test_variables_resolve(suite_file: Path) -> None:
    for diag_name, entry in _variable_entries(suite_file):
        kwargs = {
            key: value
            for key, value in entry.items()
            if key not in ("reference_data", "other_data")
        }
        if "vertical_level" in kwargs:
            kwargs["vertical_level"] = VerticalLevel(**kwargs["vertical_level"])
        if "ar6_regions_mask" in kwargs:
            kwargs["ar6_regions_mask"] = tuple(kwargs["ar6_regions_mask"])
        assert entry["var_name"] in VARIABLES, (diag_name, entry["id"])
        variable = Variable(**kwargs)
        assert variable.id == entry["id"]
        assert variable.var_name == entry["var_name"]
        assert variable.units, (diag_name, entry["id"])


@all_suites
def test_variable_ids_are_unique_per_diagnostic(suite_file: Path) -> None:
    for diagnostic in _definition(suite_file):
        ids = [entry["id"] for entry in diagnostic.get("variables", [])]
        assert len(set(ids)) == len(ids), diagnostic["name"]


@all_suites
def test_data_sources_resolve(suite_file: Path) -> None:
    for diag_name, entry in _variable_entries(suite_file):
        if "reference_data" in entry:
            reference_cls = str_to_object(entry["reference_data"])
            assert isinstance(reference_cls, type), (diag_name, entry["id"])
            assert issubclass(reference_cls, DataSource), (diag_name, entry["id"])
        for other in entry.get("other_data", []):
            other_cls = str_to_object(other)
            assert isinstance(other_cls, type), (diag_name, other)
            assert issubclass(other_cls, (DataSource, DataSourceGenerator)), (
                diag_name,
                other,
            )


@all_suites
def test_suite_builds_its_diagnostics(suite_file: Path, tmp_path: Path) -> None:
    definition = _definition(suite_file)
    suite = Suite(
        suite_file.stem,
        diagnostic_kwargs={"data_root_dir": tmp_path, "download_missing_data": False},
    )
    diagnostics = suite._get_diagnostics()

    assert list(diagnostics) == [d["name"] for d in definition]
    for diag_definition in definition:
        diagnostic = diagnostics[diag_definition["name"]]
        assert type(diagnostic) is str_to_object(diag_definition["diagnostic"])
        assert diagnostic.name == diag_definition["name"]
        assert diagnostic.data_root_dir == tmp_path
        if isinstance(diagnostic, SimpleDiagnostic):
            assert sorted(v.id for v in diagnostic._variables) == sorted(
                entry["id"] for entry in diag_definition["variables"]
            )
            references = {
                variable.id: type(source)
                for variable, source in diagnostic._reference_data.items()
            }
            assert references == {
                entry["id"]: str_to_object(entry["reference_data"])
                for entry in diag_definition["variables"]
                if "reference_data" in entry
            }
