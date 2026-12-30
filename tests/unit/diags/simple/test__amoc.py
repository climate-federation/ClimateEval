from __future__ import annotations

import cf_units
import numpy as np
import pytest
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube, CubeList

from climateeval import Variable
from climateeval.data import DataSourceInformation
from climateeval.diags.simple import AMOCTimeSeries, SimpleDiagnosticInputData

REGIONS = ["global_ocean", "atlantic_arctic_ocean", "indian_pacific_ocean"]


@pytest.fixture
def variable_amoc() -> Variable:
    return Variable("amoc", "amoc", "mon")


@pytest.fixture
def diagnostic(variable_amoc: Variable) -> AMOCTimeSeries:
    return AMOCTimeSeries(
        "amoc",
        {variable_amoc: SimpleDiagnosticInputData(reference=None)},
    )


def _monthly_time(n_years: int) -> DimCoord:
    starts = 30.0 * np.arange(12 * n_years)
    return DimCoord(
        starts + 15.0,
        bounds=np.stack([starts, starts + 30.0], axis=1),
        standard_name="time",
        var_name="time",
        units=cf_units.Unit("days since 2000-01-01", calendar="360_day"),
    )


def test__safely_preprocess(
    diagnostic: AMOCTimeSeries,
    variable_amoc: Variable,
) -> None:
    # 16 and 18 Sv on average in the two years, with a seasonal cycle
    seasonal_cycle = 2.0e9 * np.cos(2.0 * np.pi * np.arange(24) / 12.0)
    data = np.repeat([16.0e9, 18.0e9], 12) + seasonal_cycle
    cube = Cube(
        data,
        var_name="amoc",
        units="kg s-1",
        dim_coords_and_dims=[(_monthly_time(2), 0)],
    )

    result = diagnostic._safely_preprocess(cube, variable_amoc)

    assert result.units == "Tg s-1"
    np.testing.assert_allclose(result.data, [16.0, 18.0])
    time = result.coord("time")
    assert time.units == cf_units.Unit(
        "days since 1970-01-01 00:00:00",
        calendar="standard",
    )
    dates = time.units.num2date(time.points)
    assert [(d.year, d.month, d.day) for d in dates] == [(2000, 7, 1), (2001, 7, 1)]


def _msftmz_cube() -> Cube:
    """Get the overturning streamfunction of two years.

    In the Atlantic, the streamfunction at 25N (the latitude closest to the
    RAPID array at 26.5N) peaks with 17 Sv (first year) and 15 Sv (second
    year) at 1000 m. It is larger above 500 m (wind-driven), at the other
    latitudes and in the other basins, none of which may be picked up.
    """
    depth = DimCoord(
        [100.0, 1000.0, 3000.0],
        bounds=[[0.0, 200.0], [200.0, 2000.0], [2000.0, 4000.0]],
        standard_name="depth",
        var_name="lev",
        units="m",
        attributes={"positive": "down"},
    )
    lat = DimCoord(
        [5.0, 25.0, 45.0],
        bounds=[[-5.0, 15.0], [15.0, 35.0], [35.0, 55.0]],
        standard_name="latitude",
        var_name="lat",
        units="degrees_north",
    )
    data = np.full((24, 3, 3, 3), 40.0e9)
    data[:12, 1, 1:, 1] = [17.0e9, 5.0e9]
    data[12:, 1, 1:, 1] = [15.0e9, 5.0e9]
    return Cube(
        data,
        standard_name="ocean_meridional_overturning_mass_streamfunction",
        var_name="msftmz",
        units="kg s-1",
        dim_coords_and_dims=[(_monthly_time(2), 0), (depth, 2), (lat, 3)],
        aux_coords_and_dims=[
            (AuxCoord(REGIONS, standard_name="region", var_name="sector"), 1),
        ],
    )


def test_get_output_from_streamfunction(diagnostic: AMOCTimeSeries) -> None:
    output = diagnostic.get_output(
        CubeList([_msftmz_cube()]),
        DataSourceInformation(name="Model", category="model"),
    )

    assert output.metrics is None
    assert output.raw_output is not None
    raw = output.raw_output.to_pandas().sort_values("time")
    assert raw["data_id"].tolist() == ["model_Model"] * 2
    assert raw["data_type"].tolist() == ["to_benchmark"] * 2
    assert raw["time"].dt.year.tolist() == [2000, 2001]
    np.testing.assert_allclose(raw["amoc"], [17.0, 15.0])
    # the table names the units of the output, not those of the input
    assert output.variables is not None
    assert output.variables.to_pandas()["units"].tolist() == ["Tg s-1"]
