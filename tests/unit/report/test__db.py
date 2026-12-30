from __future__ import annotations

from typing import TYPE_CHECKING, Any

import ibis
import pandas as pd
import pytest

from climateeval.report import _db
from climateeval.report._db import (
    detect_diag_type,
    get_density_cols,
    get_var_cols,
    read_database,
)
from tests.unit.report._report_test_data import demo_diagnostics, write_database

if TYPE_CHECKING:
    from pathlib import Path


def test_read_database_returns_every_table_of_every_diagnostic(
    tmp_path: Path,
) -> None:
    diagnostics = demo_diagnostics()
    db_path = write_database(tmp_path / "Tier2_demo.ddb", diagnostics)

    result = read_database(db_path)

    assert set(result) == set(diagnostics)
    assert not set(result) & _db._SKIP_DBS
    for diag_name, tables in diagnostics.items():
        assert set(result[diag_name]) == set(tables)
        for table_name, expected in tables.items():
            pd.testing.assert_frame_equal(
                result[diag_name][table_name],
                expected,
                check_dtype=False,
            )
    assert "raw_output" not in result["performance_metrics"]


def test_read_database_skips_diagnostics_without_tables(tmp_path: Path) -> None:
    connection = ibis.connect(f"duckdb://{tmp_path / 'out.ddb'}")
    connection.create_database("no_tables")
    connection.create_database("map")
    connection.create_table(
        "metrics",
        pd.DataFrame({"var_id": ["tas"]}),
        database="map",
    )
    connection.disconnect()

    result = read_database(tmp_path / "out.ddb")

    assert list(result) == ["map"]
    assert result["map"]["metrics"]["var_id"].tolist() == ["tas"]


def test_read_database_of_empty_file_is_empty(tmp_path: Path) -> None:
    ibis.connect(f"duckdb://{tmp_path / 'empty.ddb'}").disconnect()

    assert read_database(tmp_path / "empty.ddb") == {}


def test_read_database_opens_the_file_read_only(tmp_path: Path) -> None:
    db_path = write_database(
        tmp_path / "out.ddb",
        {"map": {"metrics": pd.DataFrame({"var_id": ["tas"]})}},
    )
    before = db_path.read_bytes()

    read_database(db_path)

    assert db_path.read_bytes() == before


def test_read_database_skips_a_diagnostic_that_cannot_be_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_path = write_database(
        tmp_path / "out.ddb",
        {
            "broken": {"metrics": pd.DataFrame({"var_id": ["tas"]})},
            "map": {"metrics": pd.DataFrame({"var_id": ["pr"]})},
        },
    )
    real_connect = ibis.duckdb.connect

    class _FailingConnection:
        def __init__(self, connection: Any) -> None:
            self._connection = connection

        def __getattr__(self, name: str) -> Any:
            return getattr(self._connection, name)

        def table(self, name: str, database: str) -> Any:
            if database == "broken":
                msg = "corrupt table"
                raise RuntimeError(msg)
            return self._connection.table(name, database=database)

    monkeypatch.setattr(
        ibis.duckdb,
        "connect",
        lambda *args, **kwargs: _FailingConnection(real_connect(*args, **kwargs)),
    )

    result = read_database(db_path)

    assert list(result) == ["map"]
    assert result["map"]["metrics"]["var_id"].tolist() == ["pr"]


def test_get_var_cols_drops_coordinates_and_metadata() -> None:
    data_df = pd.DataFrame(
        columns=[
            "data_id",
            "data_type",
            "latitude",
            "longitude",
            "time",
            "air_pressure",
            "month_number",
            "hour",
            "tas",
            "density_tas",
            "pr",
        ],
    )

    assert get_var_cols(data_df) == ["tas", "density_tas", "pr"]
    assert get_var_cols(pd.DataFrame(columns=["data_id", "data_type"])) == []


def test_get_density_cols() -> None:
    data_df = pd.DataFrame(columns=["data_id", "pr", "density_pr", "density_tas"])

    assert get_density_cols(data_df) == ["density_pr", "density_tas"]
    assert get_density_cols(pd.DataFrame(columns=["data_id", "pr"])) == []


@pytest.mark.parametrize(
    ("coords", "expected"),
    [
        (["latitude", "longitude"], "Map"),
        (["air_pressure", "latitude"], "ZonalProfile"),
        (["time", "longitude"], "Hovmoller"),
        (["time", "air_pressure"], "QBO"),
        (["latitude"], "ZonalLine"),
        (["time"], "TimeSeries"),
        (["month_number"], "AnnualCycle"),
        (["hour"], "DiurnalCycle"),
        (["density_tas"], "Histogram"),
        ([], "Scalar"),
        # precedence when several coordinates are present
        (["month_number", "latitude", "longitude"], "Map"),
        (["time", "latitude", "longitude"], "Map"),
        (["time", "air_pressure", "latitude"], "ZonalProfile"),
        (["time", "latitude"], "ZonalLine"),
        (["time", "month_number"], "TimeSeries"),
        (["month_number", "hour"], "AnnualCycle"),
        (["hour", "density_tas"], "DiurnalCycle"),
        # coordinate sets no figure type knows
        (["longitude"], "Unknown"),
        (["air_pressure"], "Unknown"),
        (["air_pressure", "longitude"], "Unknown"),
    ],
)
def test_detect_diag_type(coords: list[str], expected: str) -> None:
    columns = ["data_id", "data_type", *coords, "tas"]

    assert detect_diag_type(columns) == expected


def test_detect_diag_type_of_demo_database(tmp_path: Path) -> None:
    db_data = read_database(write_database(tmp_path / "out.ddb", demo_diagnostics()))

    types = {
        name: detect_diag_type(tables["raw_output"].columns.tolist())
        for name, tables in db_data.items()
        if "raw_output" in tables
    }

    assert types == {
        "map": "Map",
        "annual_cycle": "AnnualCycle",
        "histogram": "Histogram",
        "lonely": "Unknown",
        "all_nan": "AnnualCycle",
    }
