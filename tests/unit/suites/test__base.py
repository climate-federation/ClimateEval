from __future__ import annotations

import re
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Self, cast

import ibis
import pandas as pd
import pytest
import yaml

from climateeval.diags._base import Diagnostic, DiagnosticOutput
from climateeval.suites import Suite
from climateeval.suites._base import resolve_suite_definition_file

if TYPE_CHECKING:
    from climateeval.data import DataSourceInformation

SUITES_YML_DIR: Path = Path(str(resources.files("tests.unit.suites"))) / "suites_yml"


def test_empty_suite() -> None:
    suite = Suite(SUITES_YML_DIR / "empty_suite.yml")
    assert suite.name == "empty_suite"
    assert suite._suite_definition_file == SUITES_YML_DIR / "empty_suite.yml"
    assert suite._suite_definition == []
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    assert suite._get_diagnostics() == {}


def test_missing_name_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "missing_name.yml")
    assert suite.name == "missing_name"
    assert suite._suite_definition_file == SUITES_YML_DIR / "missing_name.yml"
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Expected key 'name' in diagnostic located at index 0 in suite "
        r"'missing_name'"
    )
    with pytest.raises(KeyError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_missing_diagnostic_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "missing_diagnostic.yml")
    assert suite.name == "missing_diagnostic"
    assert suite._suite_definition_file == SUITES_YML_DIR / "missing_diagnostic.yml"
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Expected key 'diagnostic' in diagnostic located at index 0 in suite "
        r"'missing_diagnostic'"
    )
    with pytest.raises(KeyError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_missing_variables_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "missing_variables.yml")
    assert suite.name == "missing_variables"
    assert suite._suite_definition_file == SUITES_YML_DIR / "missing_variables.yml"
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Expected key 'variables' in suite definition of simple diagnostic "
        r"'annual_cycle'"
    )
    with pytest.raises(KeyError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_missing_additional_diagnostic_kwargs_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "missing_additional_diagnostic_kwargs.yml")
    assert suite.name == "missing_additional_diagnostic_kwargs"
    assert suite._suite_definition_file == (
        SUITES_YML_DIR / "missing_additional_diagnostic_kwargs.yml"
    )
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Expected key 'additional_diagnostic_kwargs' in suite definition of "
        r"complex diagnostic 'ecs'"
    )
    with pytest.raises(KeyError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_invalid_diagnostic_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "invalid_diagnostic.yml")
    assert suite.name == "invalid_diagnostic"
    assert suite._suite_definition_file == SUITES_YML_DIR / "invalid_diagnostic.yml"
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Diagnostic 'invalid_diagnostic' is not a valid diagnostic; should be "
        r"a subclass of climateeval.diags.simple.SimpleDiagnostic or "
        r"climateeval.diags.copmlex.ComplexDiagnostic"
    )
    with pytest.raises(TypeError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_non_unique_diagnostic_names_fail() -> None:
    suite = Suite(SUITES_YML_DIR / "non_unique_diagnostic_names.yml")
    assert suite.name == "non_unique_diagnostic_names"
    assert suite._suite_definition_file == (
        SUITES_YML_DIR / "non_unique_diagnostic_names.yml"
    )
    assert suite._diagnostic_kwargs == {}
    assert suite._variable_kwargs == {}
    msg = (
        r"Diagnostic names must be unique for suite 'non_unique_diagnostic_names', "
        r"got multiple diagnostics named 'annual_cycle'"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        suite._get_diagnostics()


def test_grid_in_suite_entries() -> None:
    diagnostics = Suite(SUITES_YML_DIR / "grid.yml")._get_diagnostics()
    assert diagnostics["map_default"]._target_grid == "2x2"
    assert diagnostics["map_fine"]._target_grid == "1x1"
    assert diagnostics["sea_ice"]._target_grid == "1x1"  # sea-ice default
    assert diagnostics["ecs"]._target_grid == "2.5x2.5"
    assert diagnostics["ecs_default"]._target_grid == "2x2"


def test_grid_through_suite_diagnostic_kwargs() -> None:
    suite = Suite(SUITES_YML_DIR / "grid.yml", diagnostic_kwargs={"grid": "1.5x1.5"})
    diagnostics = suite._get_diagnostics()
    # Suite-level kwargs override the entries, like all diagnostic kwargs
    assert {d._target_grid for d in diagnostics.values()} == {"1.5x1.5"}


def test_diagnostic_kwargs_grid_reaches_every_shipped_suite_diagnostic() -> None:
    from climateeval.suites import resolve_suite_definition_file  # noqa: PLC0415

    # No diagnostic of the shipped suites rejects a suite-wide 'grid'
    for name in ("Tier2_sea_ice_monthly", "Tier1_control_consistency"):
        suite = Suite(
            resolve_suite_definition_file(name),
            diagnostic_kwargs={"grid": "1x1"},
        )
        assert {d._target_grid for d in suite._get_diagnostics().values()} == {"1x1"}


# --- Suite definition files ---------------------------------------------------


def test_resolve_shipped_suite_by_name_and_file_name() -> None:
    shipped = Path(str(resources.files("climateeval.suites"))) / "Tier3_ecs.yml"
    assert resolve_suite_definition_file("Tier3_ecs") == shipped
    assert resolve_suite_definition_file("Tier3_ecs.yml") == shipped


def test_resolve_custom_suite_path() -> None:
    path = SUITES_YML_DIR / "empty_suite.yml"
    assert resolve_suite_definition_file(path) == path
    assert resolve_suite_definition_file(str(path)) == path


def test_missing_suite_definition_file_fail(tmp_path: Path) -> None:
    missing = tmp_path / "no_such_suite.yml"
    msg = f"Suite definition file {missing} does not exist"
    with pytest.raises(FileNotFoundError, match=re.escape(msg)):
        resolve_suite_definition_file(missing)
    with pytest.raises(FileNotFoundError, match=re.escape(msg)):
        Suite(str(missing))
    with pytest.raises(FileNotFoundError, match="No_Such_Shipped_Suite"):
        Suite("No_Such_Shipped_Suite")


def test_suite_keeps_kwargs() -> None:
    suite = Suite(
        SUITES_YML_DIR / "empty_suite.yml",
        diagnostic_kwargs={"fail_on_missing_data": True},
        variable_kwargs={"timerange": "20000101/20011231"},
    )
    assert suite._diagnostic_kwargs == {"fail_on_missing_data": True}
    assert suite._variable_kwargs == {"timerange": "20000101/20011231"}


# --- Database -----------------------------------------------------------------


class _StubDiagnostic(Diagnostic):
    """Diagnostic writing fixed tables, recording what it is run with."""

    calls: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, name: str, settings: dict[str, Any], **kwargs: Any) -> None:
        self._name = name
        self._settings = settings
        self._init_kwargs = kwargs

    @classmethod
    def from_suite_dict(
        cls,
        name: str,
        suite_settings: dict[str, Any],
        additional_variable_kwargs: dict[str, Any],
        **additional_diagnostic_kwargs: Any,
    ) -> Self:
        return cls(
            name,
            suite_settings,
            variable_kwargs=additional_variable_kwargs,
            **additional_diagnostic_kwargs,
        )

    def get_output(self, data: Any, data_information: Any) -> DiagnosticOutput:
        self.calls.append(
            {
                "name": self.name,
                "data": data,
                "data_information": data_information,
                "init_kwargs": self._init_kwargs,
            },
        )
        value = float(self._settings["value"])
        return DiagnosticOutput(
            raw_output=ibis.memtable(
                pd.DataFrame({"data_id": [data_information], "x": [value]}),
            ),
            metrics=None,
            variables=ibis.memtable(pd.DataFrame({"var_id": [self.name]})),
            data_sources=ibis.memtable(pd.DataFrame({"id": [data_information]})),
        )


# The stub diagnostic only passes the data information on, so a string will do
MODEL_A = cast("DataSourceInformation", "model_a")
MODEL_B = cast("DataSourceInformation", "model_b")


@pytest.fixture
def stub_suite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Suite:
    monkeypatch.setattr(_StubDiagnostic, "calls", [])
    diagnostic = f"{__name__}._StubDiagnostic"
    suite_file = tmp_path / "stub_suite.yml"
    suite_file.write_text(
        yaml.safe_dump(
            [
                {"name": "first", "diagnostic": diagnostic, "value": 1.0},
                {"name": "second", "diagnostic": diagnostic, "value": 2.0},
            ],
        ),
        encoding="utf-8",
    )
    return Suite(
        suite_file,
        diagnostic_kwargs={"flag": True},
        variable_kwargs={"timerange": "20000101/20011231"},
    )


def test_get_diagnostics_passes_settings_and_kwargs(stub_suite: Suite) -> None:
    diagnostics = stub_suite._get_diagnostics()
    assert list(diagnostics) == ["first", "second"]
    first = diagnostics["first"]
    assert isinstance(first, _StubDiagnostic)
    assert first.name == "first"
    # `name` and `diagnostic` are consumed; the rest is the diagnostic's own
    assert first._settings == {"value": 1.0}
    assert first._init_kwargs == {
        "variable_kwargs": {"timerange": "20000101/20011231"},
        "flag": True,
    }


def test_get_database_writes_one_database_per_diagnostic(stub_suite: Suite) -> None:
    connection = stub_suite.get_database("the data", MODEL_A)

    assert {"first", "second"} <= set(connection.list_databases())
    for name, value in (("first", 1.0), ("second", 2.0)):
        # Tables a diagnostic does not provide (metrics is None) are omitted
        assert sorted(connection.list_tables(database=name)) == [
            "data_sources",
            "raw_output",
            "variables",
        ]
        raw_output = connection.table("raw_output", database=name).to_pandas()
        assert raw_output.to_dict("records") == [{"data_id": "model_a", "x": value}]
        variables = connection.table("variables", database=name).to_pandas()
        assert variables["var_id"].tolist() == [name]
    # Every diagnostic gets the same data and data information
    calls = [
        (call["name"], call["data"], call["data_information"])
        for call in _StubDiagnostic.calls
    ]
    assert calls == [
        ("first", "the data", "model_a"),
        ("second", "the data", "model_a"),
    ]


def test_get_database_append_accumulates_rows(
    stub_suite: Suite,
    tmp_path: Path,
) -> None:
    resource = f"duckdb://{tmp_path / 'out.ddb'}"
    stub_suite.get_database("data", MODEL_A, database_resource=resource).disconnect()

    connection = stub_suite.get_database(
        "data",
        MODEL_B,
        database_resource=resource,
        append=True,
    )

    for name in ("first", "second"):
        raw_output = connection.table("raw_output", database=name).to_pandas()
        assert sorted(raw_output["data_id"]) == ["model_a", "model_b"]
        data_sources = connection.table("data_sources", database=name).to_pandas()
        assert sorted(data_sources["id"]) == ["model_a", "model_b"]
    connection.disconnect()


def test_get_database_append_creates_missing_databases(
    stub_suite: Suite,
    tmp_path: Path,
) -> None:
    """append=True on a fresh file behaves like a first run."""
    resource = f"duckdb://{tmp_path / 'fresh.ddb'}"
    connection = stub_suite.get_database(
        "data",
        MODEL_A,
        database_resource=resource,
        append=True,
    )
    raw_output = connection.table("raw_output", database="second").to_pandas()
    assert raw_output.to_dict("records") == [{"data_id": "model_a", "x": 2.0}]
    connection.disconnect()


def test_get_database_without_append_fails_on_existing_database(
    stub_suite: Suite,
    tmp_path: Path,
) -> None:
    resource = f"duckdb://{tmp_path / 'out.ddb'}"
    stub_suite.get_database("data", MODEL_A, database_resource=resource).disconnect()
    with pytest.raises(Exception, match="first"):
        stub_suite.get_database("data", MODEL_B, database_resource=resource)
