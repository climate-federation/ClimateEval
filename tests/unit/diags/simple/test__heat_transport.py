from __future__ import annotations

import numpy as np
import pytest
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube

from climateeval import Variable
from climateeval.diags.simple import (
    OceanHeatTransportProfile,
    SimpleDiagnosticInputData,
)
from tests.sample_data.create_sample_data_sources import (
    get_lat_coord,
    get_time_coord,
)

REGIONS = ["global_ocean", "atlantic_arctic_ocean", "indian_pacific_ocean"]


@pytest.fixture
def variable_hfbasin() -> Variable:
    return Variable("hfbasin", "hfbasin", "mon")


@pytest.fixture
def diagnostic(variable_hfbasin: Variable) -> OceanHeatTransportProfile:
    return OceanHeatTransportProfile(
        "oht",
        {variable_hfbasin: SimpleDiagnosticInputData(reference=None)},
    )


def _hfbasin_cube(*, basin_dim_coord: bool) -> Cube:
    """Get hfbasin(time, basin, lat) in W.

    The Atlantic transports are (-1, 1, 2) PW, (-2, 2, 4) PW and (-3, 3, 6) PW
    in the three time steps (of 31, 31 and 29 days); those of the other basins
    are 10 times larger.
    """
    atlantic = np.array([-1.0e15, 1.0e15, 2.0e15])
    data = (
        np.array([1.0, 2.0, 3.0])[:, None, None]
        * np.array([10.0, 1.0, 10.0])[None, :, None]
        * atlantic[None, None, :]
    )
    cube = Cube(
        data,
        standard_name="northward_ocean_heat_transport",
        var_name="hfbasin",
        units="W",
        dim_coords_and_dims=[(get_time_coord(), 0), (get_lat_coord(), 2)],
        aux_coords_and_dims=[
            (AuxCoord(REGIONS, standard_name="region", var_name="sector"), 1),
        ],
    )
    if basin_dim_coord:
        cube.add_dim_coord(DimCoord([0, 1, 2], long_name="basin", units="1"), 1)
    return cube


@pytest.mark.parametrize("basin_dim_coord", [False, True])
def test__safely_preprocess(
    diagnostic: OceanHeatTransportProfile,
    variable_hfbasin: Variable,
    basin_dim_coord: bool,
) -> None:
    cube = _hfbasin_cube(basin_dim_coord=basin_dim_coord)

    result = diagnostic._safely_preprocess(cube, variable_hfbasin)

    assert result.units == "PW"
    assert result.long_name == "Climatological_Northward_Ocean_Heat_Transport_Basin"
    assert not result.coords("basin")
    assert [c.name() for c in result.coords(dim_coords=True)] == ["latitude"]
    assert result.coord("region").points.tolist() == ["atlantic_arctic_ocean"]
    # Time mean of the Atlantic transport (weighted by the lengths of the time
    # steps): southward (negative) at 30S
    factor = (31.0 * 1.0 + 31.0 * 2.0 + 29.0 * 3.0) / 91.0
    np.testing.assert_allclose(result.data, factor * np.array([-1.0, 1.0, 2.0]))
    # The input data is not modified
    assert cube.units == "W"
