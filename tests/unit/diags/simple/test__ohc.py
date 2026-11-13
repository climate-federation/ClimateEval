from __future__ import annotations

import cf_units
import numpy as np
import pytest
from iris.analysis.cartography import DEFAULT_SPHERICAL_EARTH_RADIUS
from iris.coords import DimCoord
from iris.cube import Cube

from climateeval import Variable
from climateeval.diags.simple import (
    OceanHeatContentTimeSeries,
    SimpleDiagnosticInputData,
)

YEARS = np.arange(1979, 1991)


@pytest.fixture
def variable_ohc() -> Variable:
    return Variable("ohc", "phcint", "mon")


@pytest.fixture
def diagnostic(variable_ohc: Variable) -> OceanHeatContentTimeSeries:
    return OceanHeatContentTimeSeries(
        "ohc",
        {variable_ohc: SimpleDiagnosticInputData(reference=None)},
    )


def _phcint_cube(heat_content: np.ndarray) -> Cube:
    """Get a globally uniform heat content per layer (J m-2) of two layers.

    The upper layer holds ``heat_content`` and the lower one twice as much;
    there are two time steps per year (the first half of the year is
    1e6 J m-2 below, the second half 1e6 J m-2 above the annual mean).
    """
    unit = cf_units.Unit("days since 1979-01-01", calendar="365_day")
    starts = 365.0 * np.repeat(np.arange(len(YEARS)), 2) + np.tile([0.0, 182.5], 12)
    time = DimCoord(
        starts + 91.25,
        bounds=np.stack([starts, starts + 182.5], axis=1),
        standard_name="time",
        var_name="time",
        units=unit,
    )
    depth = DimCoord(
        [50.0, 1050.0],
        bounds=[[0.0, 100.0], [100.0, 2000.0]],
        standard_name="depth",
        var_name="lev",
        units="m",
        attributes={"positive": "down"},
    )
    lat = DimCoord(
        np.arange(-90.0, 91.0, 20.0),
        standard_name="latitude",
        var_name="lat",
        units="degrees_north",
    )
    # Longitudes are circular, as for data loaded from a file
    lon = DimCoord(
        np.arange(20.0, 360.0, 40.0),
        standard_name="longitude",
        var_name="lon",
        units="degrees_east",
        circular=True,
    )
    in_time = np.repeat(heat_content, 2) + np.tile([-1.0e6, 1.0e6], len(YEARS))
    data = (
        in_time[:, None, None, None]
        * np.array([1.0, 2.0])[None, :, None, None]
        * np.ones((1, 1, lat.shape[0], lon.shape[0]))
    )
    return Cube(
        data,
        var_name="phcint",
        units="J m-2",
        dim_coords_and_dims=[(time, 0), (depth, 1), (lat, 2), (lon, 3)],
    )


def test__safely_preprocess(
    diagnostic: OceanHeatContentTimeSeries,
    variable_ohc: Variable,
) -> None:
    # 1e9 J m-2 per layer plus a warming of 1e7 J m-2 per year
    heat_content = 1.0e9 + 1.0e7 * (YEARS - 1979)

    result = diagnostic._safely_preprocess(_phcint_cube(heat_content), variable_ohc)

    assert result.shape == (12,)
    assert result.units == "ZJ"
    time = result.coord("time")
    assert time.units == cf_units.Unit(
        "days since 1970-01-01 00:00:00",
        calendar="standard",
    )
    dates = time.units.num2date(time.points)
    assert [d.year for d in dates] == YEARS.tolist()
    assert {(d.month, d.day) for d in dates} == {(7, 1)}
    # Column (3 x the upper layer) times the area of the Earth, relative to
    # the mean of 1979-1988 (the 4.5th year of the linear warming)
    area = 4.0 * np.pi * DEFAULT_SPHERICAL_EARTH_RADIUS**2
    expected = 3.0 * 1.0e7 * (YEARS - 1979 - 4.5) * area / 1.0e21
    np.testing.assert_allclose(result.data, expected, rtol=1e-5)
    # -68.8 ZJ in 1979 (4.5 years before), +99.4 ZJ in 1990 (6.5 years after)
    np.testing.assert_allclose(result.data[[0, -1]], [-68.78, 99.35], rtol=1e-3)
