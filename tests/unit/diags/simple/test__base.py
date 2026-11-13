from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import ibis
import iris.analysis
import numpy as np
import pandas as pd
import pytest
from iris.cube import CubeList
from loguru import logger

from climateeval import Coordinate, Variable, VerticalLevel
from climateeval.data import (
    MERRA2,
    DataSource,
    DataSourceInformation,
    ERA5Monthly,
    HadCRUT5,
)
from climateeval.diags.simple import (
    SimpleDiagnostic,
    SimpleDiagnosticInputData,
)
from climateeval.exceptions import DownloadError, MetricError, MissingDataError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from iris.cube import Cube


class MockDiagnostic(SimpleDiagnostic):
    _final_coordinates = (Coordinate("lat"),)

    def _preprocess(self, cube: Cube, _variable: Variable) -> Cube:
        """Preprocess cube."""
        return cube


@pytest.fixture
def diagnostic(
    variables_and_data_2d_with_other: dict[Variable, SimpleDiagnosticInputData],
) -> MockDiagnostic:
    return MockDiagnostic("mock_diagnostic", variables_and_data_2d_with_other)


def test___init__(diagnostic: MockDiagnostic, temporary_data_root_dir: Path) -> None:
    assert diagnostic.data_root_dir == temporary_data_root_dir
    assert diagnostic._final_coordinate_names == ("latitude",)
    assert diagnostic.name == "mock_diagnostic"

    expected_variable = Variable("my_tas", "tas", "mon")
    assert diagnostic._variables == (expected_variable,)
    assert len(diagnostic._reference_data) == 1
    assert expected_variable in diagnostic._reference_data
    assert isinstance(diagnostic._reference_data[expected_variable], HadCRUT5)
    assert len(diagnostic._other_data) == 1
    assert expected_variable in diagnostic._other_data
    assert len(diagnostic._other_data[expected_variable]) == 2
    assert isinstance(diagnostic._other_data[expected_variable][0], ERA5Monthly)
    assert isinstance(diagnostic._other_data[expected_variable][1], MERRA2)


def test_non_unique_variables_fail() -> None:
    var_1 = Variable("tas", "tas", "mon")
    var_2 = Variable("tas", "tas", "day")
    data = SimpleDiagnosticInputData(reference=HadCRUT5)
    variables_and_data = {var_1: data, var_2: data}
    msg = (
        r"Variable IDs must be unique for diagnostic 'mock_diagnostic', got "
        r"['tas', 'tas']"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        MockDiagnostic("mock_diagnostic", variables_and_data)


# ----------------------------------------------------------------------------
# Suite definition
# ----------------------------------------------------------------------------


def test_no_variables_fail() -> None:
    with pytest.raises(ValueError, match="At least a single variable must be given"):
        MockDiagnostic("mock_diagnostic", {})


@pytest.mark.parametrize(
    ("calculate_metrics", "expected"),
    [(None, True), (True, True), (False, False)],
)
def test_calculate_metrics_option(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
    calculate_metrics: bool | None,
    expected: bool,
) -> None:
    diagnostic = MockDiagnostic(
        "mock_diagnostic",
        variables_and_data_2d,
        calculate_metrics=calculate_metrics,
    )

    assert diagnostic._calculate_metrics is expected


def test_calculate_metrics_defaults_to_output_metrics_table(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
) -> None:
    diagnostic = NoMetricsDiagnostic("mock_diagnostic", variables_and_data_2d)

    assert diagnostic._calculate_metrics is False


def test_from_suite_dict_without_variables_fails() -> None:
    msg = "Expected key 'variables' in suite definition of simple diagnostic 'diag'"
    with pytest.raises(KeyError, match=msg):
        MockDiagnostic.from_suite_dict("diag", {"diagnostic_kwargs": {}}, {})


def test_from_suite_dict(tmp_path: Path) -> None:
    suite_settings = {
        "variables": [
            {
                "id": "ta850",
                "var_name": "ta",
                "frequency": "mon",
                "reference_data": "climateeval.data.ERA5Monthly",
                "other_data": ["climateeval.data.MERRA2"],
                "vertical_level": {
                    "coordinate_name": "air_pressure",
                    "units": "hPa",
                    "value": 850.0,
                },
                "ar6_regions_mask": ["N.Europe", "Mediterranean"],
            },
            {"id": "tas", "var_name": "tas", "frequency": "mon"},
        ],
        "diagnostic_kwargs": {
            "fail_on_missing_data": True,
            "download_missing_data": True,
        },
    }

    diagnostic = MockDiagnostic.from_suite_dict(
        "diag",
        suite_settings,
        {"timerange": "2000/2001"},
        download_missing_data=False,
        data_root_dir=tmp_path / "root",
    )

    assert diagnostic.name == "diag"
    assert diagnostic.data_root_dir == tmp_path / "root"
    assert (tmp_path / "root").is_dir()
    assert diagnostic._fail_on_missing_data is True  # from the suite
    assert diagnostic._download_missing_data is False  # overridden by the caller
    ta850, tas = diagnostic._variables
    assert ta850 == Variable(
        "ta850",
        "ta",
        "mon",
        vertical_level=VerticalLevel("air_pressure", "hPa", 850.0),
        ar6_regions_mask=("N.Europe", "Mediterranean"),
        timerange="2000/2001",
    )
    assert tas == Variable("tas", "tas", "mon", timerange="2000/2001")
    assert isinstance(diagnostic._reference_data[ta850], ERA5Monthly)
    assert tas not in diagnostic._reference_data
    assert [type(o) for o in diagnostic._other_data[ta850]] == [MERRA2]
    assert diagnostic._other_data[tas] == ()
    # The suite definition is not modified
    assert "reference_data" in suite_settings["variables"][0]  # type: ignore[index]


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------


class ZonalMean(SimpleDiagnostic):
    """Time and zonal mean (unweighted, so the result can be calculated by hand)."""

    _final_coordinates = (Coordinate("lat"),)

    def _preprocess(self, cube: Cube, _variable: Variable) -> Cube:
        """Preprocess cube."""
        return cube.collapsed(["time", "longitude"], iris.analysis.MEAN)


class ZonalMeanMetricsOnly(ZonalMean):
    _output_data_table = False


class NoMetricsDiagnostic(MockDiagnostic):
    _output_metrics_table = False


#: Time and zonal mean of the sample cube (``get_simple_2d_cube``)
ZONAL_MEAN = [6.5, 8.5, 10.5]

MODEL_INFORMATION = DataSourceInformation(name="Model", category="model")


def _source(name: str, cube: Cube | None) -> type[DataSource]:
    """Get a data source that provides ``cube`` (or no data at all)."""

    class FakeSource(DataSource):
        _information = DataSourceInformation(name=name, category="observation")

        def download(self, _variable: Variable, _data_root_dir: Path | str) -> Any:
            raise NotImplementedError

        def get_cube(
            self,
            _data_root_dir: Path | str,
            variable: Variable,
            *,
            download_missing_data: bool = True,  # noqa: ARG002
        ) -> Cube:
            if cube is None:
                msg = f"no {variable.var_name} for {name}"
                raise DownloadError(msg)
            return cube.copy()

    return FakeSource


@pytest.fixture
def log_messages() -> Iterator[list[str]]:
    messages: list[str] = []
    handle = logger.add(lambda message: messages.append(str(message)), level="WARNING")
    yield messages
    logger.remove(handle)


def _raw(output_table: ibis.Table | None, data_id: str, column: str) -> list[float]:
    assert output_table is not None
    df = output_table.to_pandas()
    df = df[df["data_id"] == data_id].sort_values("latitude")
    return df[column].tolist()


def test_get_output(cube_2d: Cube, variable_tas: Variable) -> None:
    diagnostic = ZonalMean(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(
                reference=_source("Ref", cube_2d + 1.0),
                other=(_source("Other", cube_2d * 2.0),),
            ),
        },
    )

    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    assert output.raw_output is not None
    assert output.raw_output.columns == ("data_id", "data_type", "latitude", "my_tas")
    raw = output.raw_output.to_pandas()
    assert len(raw) == 9
    assert sorted(set(zip(raw["data_id"], raw["data_type"], strict=True))) == [
        ("model_Model", "to_benchmark"),
        ("observation_Other", "other"),
        ("observation_Ref", "reference"),
    ]
    assert sorted(raw["latitude"].unique()) == [-30.0, 0.0, 30.0]
    assert _raw(output.raw_output, "model_Model", "my_tas") == ZONAL_MEAN
    assert _raw(output.raw_output, "observation_Ref", "my_tas") == [7.5, 9.5, 11.5]
    assert _raw(output.raw_output, "observation_Other", "my_tas") == [13.0, 17.0, 21.0]

    assert output.metrics is not None
    metrics = output.metrics.to_pandas().set_index("data_id")
    assert sorted(metrics.index) == ["model_Model", "observation_Other"]
    assert set(metrics["reference_data_id"]) == {"observation_Ref"}
    assert set(metrics["var_id"]) == {"my_tas"}
    # The model is the reference minus 1 K everywhere
    np.testing.assert_allclose(metrics.loc["model_Model", "weighted_rmse"], 1.0)
    np.testing.assert_allclose(metrics.loc["model_Model", "weighted_pearsonr"], 1.0)
    # 2 x - (x + 1) = x - 1 with x = (6.5, 8.5, 10.5), weighted by the areas of
    # the latitude bands (sin(lat) differences)
    weights = np.diff(np.sin(np.deg2rad([[-45, -15], [-15, 15], [15, 45]]))).ravel()
    expected_rmse = np.sqrt(
        np.average((np.array(ZONAL_MEAN) - 1.0) ** 2, weights=weights),
    )
    np.testing.assert_allclose(
        metrics.loc["observation_Other", "weighted_rmse"],
        expected_rmse,
        rtol=1e-6,
    )

    variables = output.variables.to_pandas()
    assert variables["id"].tolist() == ["my_tas"]
    assert variables["units"].tolist() == ["K"]
    assert sorted(output.data_sources.to_pandas()["id"]) == [
        "model_Model",
        "observation_Other",
        "observation_Ref",
    ]


def test_get_output_without_reference(
    cube_2d: Cube,
    variable_tas: Variable,
    log_messages: list[str],
) -> None:
    diagnostic = ZonalMean(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(
                reference=None,
                other=(_source("Other", cube_2d * 2.0),),
            ),
        },
    )

    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    assert output.metrics is None
    assert _raw(output.raw_output, "model_Model", "my_tas") == ZONAL_MEAN
    assert _raw(output.raw_output, "observation_Other", "my_tas") == [13.0, 17.0, 21.0]
    assert sorted(output.data_sources.to_pandas()["id"]) == [
        "model_Model",
        "observation_Other",
    ]
    assert any("No reference data available for" in m for m in log_messages)


def test_get_output_without_metrics(cube_2d: Cube, variable_tas: Variable) -> None:
    diagnostic = ZonalMean(
        "diag",
        {variable_tas: SimpleDiagnosticInputData(reference=_source("Ref", cube_2d))},
        calculate_metrics=False,
    )

    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    assert output.metrics is None
    assert _raw(output.raw_output, "observation_Ref", "my_tas") == ZONAL_MEAN


def test_get_output_metrics_only(cube_2d: Cube, variable_tas: Variable) -> None:
    diagnostic = ZonalMeanMetricsOnly(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(
                reference=_source("Ref", cube_2d + 1.0),
                other=(_source("Other", cube_2d + 3.0),),
            ),
        },
    )

    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    assert output.raw_output is None
    assert output.metrics is not None
    metrics = output.metrics.to_pandas().set_index("data_id")
    np.testing.assert_allclose(metrics.loc["model_Model", "weighted_rmse"], 1.0)
    np.testing.assert_allclose(metrics.loc["observation_Other", "weighted_rmse"], 2.0)


def test_get_output_no_data_at_all(
    cube_2d: Cube,
    variable_pr: Variable,
    log_messages: list[str],
) -> None:
    diagnostic = ZonalMean(
        "diag",
        {
            variable_pr: SimpleDiagnosticInputData(
                reference=_source("Ref", None),
                other=(_source("Other", None),),
            ),
        },
    )

    # The data to benchmark only provides tas
    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    assert output.raw_output is None
    assert output.metrics is None
    assert output.variables.to_pandas()["id"].tolist() == ["my_pr"]
    for data_id in ("model_Model", "observation_Ref", "observation_Other"):
        assert any(f"Failed to get data {data_id} for" in m for m in log_messages)


def test_get_output_partially_missing_data(
    cube_2d: Cube,
    variable_tas: Variable,
    variable_pr: Variable,
) -> None:
    diagnostic = ZonalMean(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(reference=_source("Ref", cube_2d)),
            variable_pr: SimpleDiagnosticInputData(reference=_source("Ref", None)),
        },
    )

    output = diagnostic.get_output(CubeList([cube_2d]), MODEL_INFORMATION)

    # A variable without any data still gets its (empty) column
    assert output.raw_output is not None
    assert output.raw_output.columns == (
        "data_id",
        "data_type",
        "latitude",
        "my_pr",
        "my_tas",
    )
    raw = output.raw_output.to_pandas()
    assert raw["my_pr"].isna().all()
    assert _raw(output.raw_output, "model_Model", "my_tas") == ZONAL_MEAN
    assert output.metrics is not None
    assert output.metrics.to_pandas()["var_id"].tolist() == ["my_tas"]


@pytest.mark.parametrize(
    ("reference", "other", "data_id"),
    [
        (None, None, "model_Model"),
        ("missing", None, "observation_Ref"),
        ("present", "missing", "observation_Other"),
    ],
)
def test_get_output_fail_on_missing_data(
    cube_2d: Cube,
    variable_pr: Variable,
    reference: str | None,
    other: str | None,
    data_id: str,
) -> None:
    pr_cube = cube_2d.copy()
    pr_cube.var_name = "pr"
    pr_cube.standard_name = "precipitation_flux"
    pr_cube.units = "kg m-2 s-1"
    # The data to benchmark lacks pr unless the reference/other data is tested
    data = CubeList([cube_2d] if reference is None else [pr_cube])
    cubes = {None: None, "missing": None, "present": pr_cube}
    diagnostic = ZonalMean(
        "diag",
        {
            variable_pr: SimpleDiagnosticInputData(
                reference=None
                if reference is None
                else _source("Ref", cubes[reference]),
                other=() if other is None else (_source("Other", cubes[other]),),
            ),
        },
        fail_on_missing_data=True,
    )

    with pytest.raises(MissingDataError, match=f"Failed to get data {data_id} for"):
        diagnostic.get_output(data, MODEL_INFORMATION)


def _cube_on_other_grid(cube_2d: Cube) -> Cube:
    """Get a cube whose latitudes differ from those of the sample cube."""
    cube = cube_2d[:, :2, :]
    cube.coord("latitude").points = [-20.0, 20.0]
    cube.coord("latitude").bounds = [[-40.0, 0.0], [0.0, 40.0]]
    return cube


@pytest.mark.parametrize("failing", ["to_benchmark", "other"])
def test_get_output_fail_on_metric_error(
    cube_2d: Cube,
    variable_tas: Variable,
    failing: str,
) -> None:
    other_grid = _cube_on_other_grid(cube_2d)
    data = other_grid if failing == "to_benchmark" else cube_2d
    other = other_grid if failing == "other" else cube_2d
    diagnostic = ZonalMean(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(
                reference=_source("Ref", cube_2d),
                other=(_source("Other", other),),
            ),
        },
    )
    data_id = {"to_benchmark": "model_Model", "other": "observation_Other"}[failing]

    msg = (
        rf"Failed to calculate metrics for .* of {data_id}: Calculation of metric "
        rf"'weighted_rmse' of diagnostic 'diag' for cube .* failed: "
    )
    with pytest.raises(MetricError, match=msg):
        diagnostic.get_output(CubeList([data]), MODEL_INFORMATION)


def test_get_output_ignore_metric_error(
    cube_2d: Cube,
    variable_tas: Variable,
    log_messages: list[str],
) -> None:
    other_grid = _cube_on_other_grid(cube_2d)
    diagnostic = ZonalMean(
        "diag",
        {
            variable_tas: SimpleDiagnosticInputData(
                reference=_source("Ref", cube_2d),
                other=(_source("Other", other_grid), _source("Good", cube_2d + 2.0)),
            ),
        },
        fail_on_metric_error=False,
    )

    output = diagnostic.get_output(CubeList([other_grid]), MODEL_INFORMATION)

    # Only the dataset on the grid of the reference gets metrics
    assert output.metrics is not None
    metrics = output.metrics.to_pandas().set_index("data_id")
    assert metrics.index.tolist() == ["observation_Good"]
    np.testing.assert_allclose(metrics.loc["observation_Good", "weighted_rmse"], 2.0)
    # ... but the raw output of all datasets is kept
    assert output.raw_output is not None
    assert set(output.raw_output.to_pandas()["data_id"]) == {
        "model_Model",
        "observation_Good",
        "observation_Other",
        "observation_Ref",
    }
    for data_id in ("model_Model", "observation_Other"):
        assert any(
            "Failed to calculate metrics for" in m and f"of {data_id}: " in m
            for m in log_messages
        )


def _table_without_pr() -> ibis.Table:
    return ibis.memtable(
        pd.DataFrame(
            {
                "my_tas": [1.0],
                "latitude": [0.0],
                "data_type": ["to_benchmark"],
                "data_id": ["model_Model"],
            },
        ),
    )


def test__sort_raw_output_columns(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
) -> None:
    diagnostic = MockDiagnostic("diag", variables_and_data_2d)

    table = diagnostic._sort_raw_output_columns(_table_without_pr())

    assert table.columns == ("data_id", "data_type", "latitude", "my_tas")


def test__sort_raw_output_columns_fail_on_missing_data(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
) -> None:
    diagnostic = MockDiagnostic(
        "diag",
        variables_and_data_2d,
        fail_on_missing_data=True,
    )

    msg = r"Missing variable columns in raw output: ['my_pr']"
    with pytest.raises(MissingDataError, match=re.escape(msg)):
        diagnostic._sort_raw_output_columns(_table_without_pr())
