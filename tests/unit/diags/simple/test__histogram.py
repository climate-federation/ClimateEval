from __future__ import annotations

from typing import TYPE_CHECKING

import iris.analysis
import numpy as np
import pytest
from iris.cube import CubeList

from climateeval import Variable
from climateeval.data import DataSourceInformation
from climateeval.diags.simple import Histogram, SimpleDiagnosticInputData
from climateeval.exceptions import CoordinateError
from tests.sample_data.create_sample_data_sources import get_simple_2d_cube

if TYPE_CHECKING:
    from iris.cube import Cube


@pytest.fixture
def diagnostic(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
) -> Histogram:
    return Histogram("diagnostic", variables_and_data_2d)


def test_name(diagnostic: Histogram) -> None:
    assert diagnostic.name == "diagnostic"


def test__safely_preprocess(
    diagnostic: Histogram,
    cube_2d: Cube,
    variable_tas: Variable,
) -> None:
    diagnostic._safely_preprocess(cube_2d, variable_tas)


def test_missing_bin_range_fails() -> None:
    variable = Variable("tas", "tas", "mon", diagnostic_kwargs={"bins": 10})
    msg = (
        r"Expected diagnostic keyword argument 'bin_range' for Variable\(id='tas'\) "
        r"\(required by diagnostic 'diagnostic'\)"
    )
    with pytest.raises(ValueError, match=msg):
        Histogram("diagnostic", {variable: SimpleDiagnosticInputData(reference=None)})


def _uniform_cube(var_name: str, values: list[float]) -> Cube:
    """Get a sample cube that is spatially uniform in each of its 3 time steps."""
    kwargs = {
        "tas": {"standard_name": "air_temperature", "units": "K"},
        "pr": {"standard_name": "precipitation_flux", "units": "kg m-2 s-1"},
    }[var_name]
    cube = get_simple_2d_cube(var_name=var_name, **kwargs)
    cube.data = np.broadcast_to(
        np.array(values, dtype=np.float32)[:, None, None],
        cube.shape,
    ).copy()
    return cube


def test__safely_preprocess_values() -> None:
    variable = Variable(
        "tas",
        "tas",
        "mon",
        diagnostic_kwargs={"bins": 4, "bin_range": (270.0, 290.0)},
    )
    diagnostic = Histogram(
        "diagnostic",
        {variable: SimpleDiagnosticInputData(reference=None)},
    )

    cube = diagnostic._safely_preprocess(
        _uniform_cube("tas", [271.0, 276.0, 279.0]),
        variable,
    )

    assert cube.shape == (4,)
    np.testing.assert_allclose(
        cube.coord("air_temperature").points,
        [272.5, 277.5, 282.5, 287.5],
    )
    # 1/3 of the data in the first and 2/3 in the second 5 K wide bin
    np.testing.assert_allclose(cube.data, [1 / 15, 2 / 15, 0.0, 0.0], rtol=1e-4)
    assert cube.units == "K-1"


def test_default_number_of_bins(
    diagnostic: Histogram,
    cube_2d: Cube,
    variable_tas: Variable,
) -> None:
    cube = diagnostic._safely_preprocess(cube_2d, variable_tas)

    assert cube.shape == (150,)
    assert cube.coord("air_temperature").bounds[[0, -1], [0, 1]].tolist() == [
        250.0,
        350.0,
    ]


def test_get_output() -> None:
    variable_tas = Variable(
        "my_tas",
        "tas",
        "mon",
        diagnostic_kwargs={"bins": 2, "bin_range": (270.0, 290.0)},
    )
    variable_pr = Variable(
        "my_pr",
        "pr",
        "mon",
        units="kg m-2 s-1",
        diagnostic_kwargs={"bins": 2, "bin_range": (0.0, 4.0)},
    )
    diagnostic = Histogram(
        "diagnostic",
        {
            variable_tas: SimpleDiagnosticInputData(reference=None),
            variable_pr: SimpleDiagnosticInputData(reference=None),
        },
    )
    data = CubeList(
        [
            _uniform_cube("tas", [271.0, 276.0, 285.0]),
            _uniform_cube("pr", [1.0, 3.0, 3.5]),
        ],
    )

    output = diagnostic.get_output(
        data,
        DataSourceInformation(name="Model", category="model"),
    )

    assert output.metrics is None
    assert output.raw_output is not None
    assert output.raw_output.columns == (
        "data_id",
        "data_type",
        "my_pr",
        "density_my_pr",
        "my_tas",
        "density_my_tas",
    )
    raw = output.raw_output.to_pandas()
    assert set(raw["data_id"]) == {"model_Model"}
    assert set(raw["data_type"]) == {"to_benchmark"}
    # Bin centres and densities (fraction of the data per bin width)
    tas = raw.dropna(subset="my_tas").sort_values("my_tas")
    assert tas["my_tas"].tolist() == [275.0, 285.0]
    np.testing.assert_allclose(tas["density_my_tas"], [2 / 30, 1 / 30], rtol=1e-4)
    assert tas["my_pr"].isna().all()
    pr = raw.dropna(subset="my_pr").sort_values("my_pr")
    assert pr["my_pr"].tolist() == [1.0, 3.0]
    np.testing.assert_allclose(pr["density_my_pr"], [1 / 6, 2 / 6], rtol=1e-4)


def test_get_output_without_data(variable_pr: Variable, cube_2d: Cube) -> None:
    diagnostic = Histogram(
        "diagnostic",
        {variable_pr: SimpleDiagnosticInputData(reference=None)},
    )

    # The data to benchmark only provides tas
    output = diagnostic.get_output(
        CubeList([cube_2d]),
        DataSourceInformation(name="Model", category="model"),
    )

    assert output.raw_output is None
    assert output.metrics is None


class NoHistogram(Histogram):
    """Histogram diagnostic whose preprocessing keeps the latitudes."""

    def _preprocess(self, cube: Cube, _variable: Variable) -> Cube:
        return cube.collapsed(["time", "longitude"], iris.analysis.MEAN)


class TimeMeanOnly(Histogram):
    """Histogram diagnostic whose preprocessing does not reduce to 1D."""

    def _preprocess(self, cube: Cube, _variable: Variable) -> Cube:
        return cube.collapsed("time", iris.analysis.MEAN)


def test__safely_preprocess_wrong_rank(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
    cube_2d: Cube,
    variable_tas: Variable,
) -> None:
    diagnostic = TimeMeanOnly("diagnostic", variables_and_data_2d)

    msg = (
        r"Expected 1D data with a single dimensional coordinate after "
        r"preprocessing Variable\(id='my_tas'\) in diagnostic 'diagnostic', got "
        r"2D cube"
    )
    with pytest.raises(CoordinateError, match=msg):
        diagnostic._safely_preprocess(cube_2d, variable_tas)


def test__safely_preprocess_wrong_coordinate(
    variables_and_data_2d: dict[Variable, SimpleDiagnosticInputData],
    cube_2d: Cube,
    variable_tas: Variable,
) -> None:
    diagnostic = NoHistogram("diagnostic", variables_and_data_2d)

    msg = (
        r"Expected single dimensional coordinate 'tas' in cube after "
        r"preprocessing Variable\(id='my_tas'\) in diagnostic 'diagnostic', got "
        r"coordinate 'lat'"
    )
    with pytest.raises(CoordinateError, match=msg):
        diagnostic._safely_preprocess(cube_2d, variable_tas)
