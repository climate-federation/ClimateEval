"""Offline end-to-end run of the ``climateeval`` command-line interface.

Synthetic CMOR files are benchmarked with a small suite that needs no
reference data; the resulting database and HTML report are then inspected and
fed to the ``report`` subcommand.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import ibis
import iris
import numpy as np
import pytest
from cf_units import Unit
from iris.coords import DimCoord
from iris.cube import Cube

from climateeval._cli import main

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

MODEL = "TestESM"
TIMERANGE = "20000101/20011231"
DATA_ID = f"model_{MODEL}_historical_r1i1p1f1"

SUITE = """\
- name: annual_cycle
  diagnostic: climateeval.diags.simple.AnnualCycle
  variables:
    - id: tas
      var_name: tas
      frequency: mon
    - id: asr
      var_name: asr
      frequency: mon

- name: annual_mean_timeseries
  diagnostic: climateeval.diags.simple.AnnualMeanTimeSeries
  variables:
    - id: tas
      var_name: tas
      frequency: mon

- name: map
  diagnostic: climateeval.diags.simple.Map
  variables:
    - id: tas_celsius
      var_name: tas
      frequency: mon
      units: degC
"""

DIAGNOSTICS = ("annual_cycle", "annual_mean_timeseries", "map")

#: Absorbed solar radiation of the synthetic model (rsdt - rsut).
RSDT = 340.0
RSUT = 100.0


def _monthly_cube(
    var_name: str,
    standard_name: str,
    units: str,
    values: np.ndarray,
) -> Cube:
    """Two years (2000-2001) of monthly, spatially uniform data."""
    time_unit = Unit("days since 2000-01-01", calendar="360_day")
    time = DimCoord(
        np.arange(24) * 30.0 + 15.0,
        bounds=np.stack([np.arange(24) * 30.0, np.arange(1, 25) * 30.0], axis=1),
        standard_name="time",
        var_name="time",
        units=time_unit,
    )
    lat = DimCoord(
        np.array([-67.5, -22.5, 22.5, 67.5]),
        bounds=np.array([[-90.0, -45.0], [-45.0, 0.0], [0.0, 45.0], [45.0, 90.0]]),
        standard_name="latitude",
        var_name="lat",
        units="degrees_north",
    )
    lon = DimCoord(
        np.array([45.0, 135.0, 225.0, 315.0]),
        bounds=np.array([[0.0, 90.0], [90.0, 180.0], [180.0, 270.0], [270.0, 360.0]]),
        standard_name="longitude",
        var_name="lon",
        units="degrees_east",
    )
    data = np.broadcast_to(values[:, None, None], (24, 4, 4)).astype(np.float32)
    return Cube(
        data,
        var_name=var_name,
        standard_name=standard_name,
        units=units,
        dim_coords_and_dims=[(time, 0), (lat, 1), (lon, 2)],
    )


#: Near-surface air temperature: 281 K in January ... 292 K in December, the
#: second year 1 K warmer than the first.
TAS = 280.0 + np.tile(np.arange(1.0, 13.0), 2) + np.repeat([0.0, 1.0], 12)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write the model output and the suite, then run ``benchmark`` once."""
    root = tmp_path_factory.mktemp("cli_end_to_end")
    model_dir = root / "model" / "Amon"
    model_dir.mkdir(parents=True)
    cubes = [
        _monthly_cube("tas", "air_temperature", "K", TAS),
        _monthly_cube(
            "rsdt",
            "toa_incoming_shortwave_flux",
            "W m-2",
            np.full(24, RSDT),
        ),
        _monthly_cube(
            "rsut",
            "toa_outgoing_shortwave_flux",
            "W m-2",
            np.full(24, RSUT),
        ),
    ]
    for cube in cubes:
        fname = f"{cube.var_name}_Amon_{MODEL}_historical_r1i1p1f1_gn_200001-200112.nc"
        iris.save(cube, str(model_dir / fname))
    suite_file = root / "offline_suite.yml"
    suite_file.write_text(SUITE, encoding="utf-8")

    main(
        [
            "benchmark",
            str(model_dir),
            "--suite",
            str(suite_file),
            "--timerange",
            TIMERANGE,
            "--out",
            str(root / "out"),
            "--data-root",
            str(root / "references"),
            "--institute",
            "Test Institute",
            "--exp",
            "historical",
            "--variant",
            "r1i1p1f1",
        ],
    )
    return root


@pytest.fixture(scope="module")
def database(run_dir: Path) -> Path:
    return run_dir / "out" / "offline_suite.ddb"


@pytest.fixture
def connection(database: Path) -> Iterator[ibis.BaseBackend]:
    connection = ibis.connect(f"duckdb://{database}", read_only=True)
    yield connection
    connection.disconnect()


def test_benchmark_writes_database_and_report_only(run_dir: Path) -> None:
    # Named after the suite file and the model name inferred from the files
    assert sorted(path.name for path in (run_dir / "out").iterdir()) == [
        f"{MODEL}_report.html",
        "offline_suite.ddb",
    ]
    # Nothing was downloaded into the reference data directory
    references = run_dir / "references"
    assert not references.exists() or not any(references.rglob("*.nc"))


def test_database_has_one_database_per_diagnostic(
    connection: ibis.BaseBackend,
) -> None:
    assert set(DIAGNOSTICS) <= set(connection.list_databases())
    for diagnostic in DIAGNOSTICS:
        # No reference data, hence no metrics table
        assert sorted(connection.list_tables(database=diagnostic)) == [
            "data_sources",
            "raw_output",
            "variables",
        ]


@pytest.mark.parametrize("diagnostic", DIAGNOSTICS)
def test_data_sources_table(diagnostic: str, connection: ibis.BaseBackend) -> None:
    data_sources = connection.table("data_sources", database=diagnostic).to_pandas()
    assert data_sources.to_dict("records") == [
        {
            "id": DATA_ID,
            "name": MODEL,
            "category": "model",
            "institute": "Test Institute",
            "exp": "historical",
            "variant": "r1i1p1f1",
            "references": "",
        },
    ]


def test_variables_tables(connection: ibis.BaseBackend) -> None:
    variables = {
        diagnostic: connection.table("variables", database=diagnostic)
        .to_pandas()
        .set_index("id")
        for diagnostic in DIAGNOSTICS
    }
    assert sorted(variables["annual_cycle"].index) == ["asr", "tas"]
    assert list(variables["annual_mean_timeseries"].index) == ["tas"]
    assert list(variables["map"].index) == ["tas_celsius"]

    tas = variables["annual_cycle"].loc["tas"]
    assert tas["var_name"] == "tas"
    assert tas["units"] == "K"
    assert tas["frequency"] == "mon"
    assert tas["standard_name"] == "air_temperature"
    assert not tas["derived"]
    # asr is not in the input: it is derived from rsdt and rsut
    asr = variables["annual_cycle"].loc["asr"]
    assert asr["derived"]
    assert asr["units"] == "W m-2"
    # The suite's unit override and the --timerange option reach the variables
    assert variables["map"].loc["tas_celsius", "units"] == "degC"
    for table in variables.values():
        assert set(table["timerange"]) == {TIMERANGE}


def test_annual_cycle_output(connection: ibis.BaseBackend) -> None:
    raw_output = (
        connection.table("raw_output", database="annual_cycle")
        .to_pandas()
        .sort_values("month_number")
    )
    assert set(raw_output["data_id"]) == {DATA_ID}
    assert set(raw_output["data_type"]) == {"to_benchmark"}
    assert raw_output["month_number"].tolist() == list(range(1, 13))
    # Mean over the two years of each calendar month of the global mean
    expected_tas = TAS.reshape(2, 12).mean(axis=0)
    np.testing.assert_allclose(raw_output["tas"], expected_tas, rtol=1e-5)
    np.testing.assert_allclose(raw_output["asr"], RSDT - RSUT, rtol=1e-5)


def test_annual_mean_timeseries_output(connection: ibis.BaseBackend) -> None:
    raw_output = (
        connection.table("raw_output", database="annual_mean_timeseries")
        .to_pandas()
        .sort_values("time")
    )
    assert [time.year for time in raw_output["time"]] == [2000, 2001]
    np.testing.assert_allclose(
        raw_output["tas"],
        TAS.reshape(2, 12).mean(axis=1),
        rtol=1e-5,
    )


def test_map_output(connection: ibis.BaseBackend) -> None:
    raw_output = connection.table("raw_output", database="map").to_pandas()
    assert list(raw_output.columns) == [
        "data_id",
        "data_type",
        "latitude",
        "longitude",
        "tas_celsius",
    ]
    # A map: many grid cells, each of them once
    assert len(raw_output) > 1000
    assert not raw_output.duplicated(["latitude", "longitude"]).any()
    assert raw_output["latitude"].between(-90.0, 90.0).all()
    assert raw_output["longitude"].between(0.0, 360.0).all()
    # The time mean of the spatially uniform field, converted from K to degC
    np.testing.assert_allclose(
        raw_output["tas_celsius"],
        TAS.mean() - 273.15,
        rtol=1e-4,
    )


def test_benchmark_report(run_dir: Path) -> None:
    html = (run_dir / "out" / f"{MODEL}_report.html").read_text(encoding="utf-8")
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert html.rstrip().endswith("</html>")
    assert MODEL in html
    # Run information and the content of the database
    assert TIMERANGE in html
    assert "offline_suite" in html
    assert "Test Institute" in html
    for name in (*DIAGNOSTICS, "tas_celsius", "Near-Surface Air Temperature"):
        assert name in html


def test_report_subcommand_exports_html(
    database: Path,
    tmp_path: Path,
) -> None:
    html_path = tmp_path / "exported.html"

    main(
        [
            "report",
            str(database),
            "--model",
            "RenamedModel",
            "--html",
            str(html_path),
            "--no-browser",
        ],
    )

    html = html_path.read_text(encoding="utf-8")
    assert html.lstrip().startswith("<!DOCTYPE html>")
    assert "RenamedModel" in html
    for name in (*DIAGNOSTICS, "tas_celsius", "Near-Surface Air Temperature"):
        assert name in html
    # The report is read-only: the database is still intact afterwards
    connection = ibis.connect(f"duckdb://{database}", read_only=True)
    try:
        assert (
            connection.table("raw_output", database="annual_cycle").count().execute()
            == 12
        )
    finally:
        connection.disconnect()


def test_check_subcommand_accepts_the_model_output(
    run_dir: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        [
            "check",
            str(run_dir / "model" / "Amon"),
            "--suite",
            str(run_dir / "offline_suite.yml"),
            "--timerange",
            TIMERANGE,
            "--json",
        ],
    )
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True
    assert report["n_cubes"] == 3
    assert {v["var_name"]: v["status"] for v in report["variables"]} == {
        "asr": "pass",
        "tas": "pass",
    }
    assert report["extra_var_names"] == []
