from __future__ import annotations

import cf_units
import numpy as np
import pytest
from iris.coords import DimCoord
from iris.cube import Cube

from climateeval import Variable
from climateeval.diags.simple import QBO, SimpleDiagnosticInputData
from climateeval.diags.simple._qbo import _QBO_PLEV_LEVELS

#: Levels of the input data: 1000 hPa and the stratospheric levels but 20 hPa,
#: which needs to be interpolated
PLEV = [100000.0, 10000.0, 7000.0, 5000.0, 3000.0, 1000.0, 500.0, 100.0]


@pytest.fixture
def variable_ua() -> Variable:
    return Variable("ua", "ua", "mon")


@pytest.fixture
def diagnostic(variable_ua: Variable) -> QBO:
    return QBO("qbo", {variable_ua: SimpleDiagnosticInputData(reference=None)})


def _ua_cube(wind_of_year: np.ndarray) -> Cube:
    """Get ua = wind_of_year + p / 1000 Pa (+ 10 m s-1 poleward of 20 degrees).

    One time step per year. The field is linear in pressure, so the linear
    interpolation to the QBO levels is exact.
    """
    n_time = len(wind_of_year)
    time = DimCoord(
        365.0 * np.arange(n_time) + 182.0,
        standard_name="time",
        var_name="time",
        units=cf_units.Unit("days since 2000-01-01", calendar="365_day"),
    )
    plev = DimCoord(
        PLEV,
        standard_name="air_pressure",
        var_name="plev",
        units="Pa",
        attributes={"positive": "down"},
    )
    lat = DimCoord(
        np.arange(-85.0, 90.0, 10.0),
        standard_name="latitude",
        var_name="lat",
        units="degrees_north",
    )
    lon = DimCoord(
        np.arange(15.0, 360.0, 30.0),
        standard_name="longitude",
        var_name="lon",
        units="degrees_east",
    )
    for coord in (time, lat, lon):
        coord.guess_bounds()
    data = (
        wind_of_year[:, None, None, None]
        + np.array(PLEV)[None, :, None, None] / 1000.0
        + np.where(np.abs(lat.points) > 20.0, 10.0, 0.0)[None, None, :, None]
        + np.zeros((1, 1, 1, lon.shape[0]))
    )
    return Cube(
        data,
        standard_name="eastward_wind",
        var_name="ua",
        units="m s-1",
        dim_coords_and_dims=[(time, 0), (plev, 1), (lat, 2), (lon, 3)],
    )


def test__safely_preprocess(diagnostic: QBO, variable_ua: Variable) -> None:
    wind_of_year = np.array([20.0, -15.0, 10.0, -5.0, 0.0, 5.0, -10.0])
    cube = _ua_cube(wind_of_year)

    result = diagnostic._safely_preprocess(cube, variable_ua)

    assert [c.name() for c in result.coords(dim_coords=True)] == [
        "time",
        "air_pressure",
    ]
    np.testing.assert_allclose(
        result.coord("time").points,
        cube.coord("time").points,
    )
    np.testing.assert_allclose(result.coord("air_pressure").points, _QBO_PLEV_LEVELS)
    assert result.units == "m s-1"
    # Only the equatorial band (5S-5N) contributes: no trace of the 10 m s-1
    # added poleward of 20 degrees
    expected = wind_of_year[:, None] + np.array(_QBO_PLEV_LEVELS)[None, :] / 1000.0
    np.testing.assert_allclose(result.data, expected, rtol=1e-6, atol=1e-6)


def test_run_shorter_than_five_years_fails(
    diagnostic: QBO,
    variable_ua: Variable,
) -> None:
    # Time steps in the middle of 5 years span 4 years only
    cube = _ua_cube(np.zeros(5))

    msg = r"QBO diagnostic requires ≥5 years of data; this dataset spans 4\.0 years"
    with pytest.raises(ValueError, match=msg):
        diagnostic._safely_preprocess(cube, variable_ua)
