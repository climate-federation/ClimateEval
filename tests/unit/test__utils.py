from __future__ import annotations

import re
from typing import TYPE_CHECKING

import iris
import numpy as np
import pytest
import xarray as xr
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube, CubeList
from iris.exceptions import ConstraintMismatchError

import climateeval._utils
from climateeval import Coordinate, Variable, VerticalLevel
from climateeval._utils import (
    _apply_masks,
    _check_data,
    _extract_level,
    _extract_time_and_region,
    _get_derived_cube,
    _run_additional_preprocessors,
    _set_lon_to_0_360,
    check_coordinates,
    get_prepared_cube,
    load_cubes,
)
from climateeval.exceptions import CoordinateError, MissingDataError
from tests._utils import assert_masked_array_allclose
from tests.sample_data.create_sample_data_sources import (
    get_air_pressure_coord,
    get_simple_3d_cube,
)

if TYPE_CHECKING:
    from pathlib import Path

    from pytest_mock import MockerFixture


@pytest.fixture
def time_coord() -> DimCoord:
    return DimCoord([0.0], standard_name="time")


@pytest.fixture
def lat_coord_1d() -> DimCoord:
    return DimCoord([0.0], standard_name="latitude")


@pytest.fixture
def lat_coord_2d() -> AuxCoord:
    return AuxCoord([[0.0]], standard_name="latitude")


@pytest.fixture
def lon_coord_1d() -> DimCoord:
    return DimCoord([0.0], standard_name="longitude")


@pytest.fixture
def lon_coord_2d() -> AuxCoord:
    return AuxCoord([[0.0]], standard_name="longitude")


@pytest.fixture(params=[("plev", "air_pressure"), ("alt", "altitude")])
def alevel_coord_1d(request: pytest.FixtureRequest) -> DimCoord:
    return DimCoord([0.0], var_name=request.param[0], standard_name=request.param[1])


@pytest.fixture(params=[("plev", "air_pressure"), ("alt", "altitude")])
def alevel_coord_2d(request: pytest.FixtureRequest) -> AuxCoord:
    return AuxCoord([[0.0]], var_name=request.param[0], standard_name=request.param[1])


@pytest.fixture
def cubes(cube_2d: Cube, cube_3d: Cube) -> CubeList:
    return CubeList([cube_2d, cube_3d])


@pytest.fixture
def xarray_ds() -> xr.Dataset:
    return xr.Dataset(
        data_vars={
            "tas": xr.Variable(
                ("time", "lat", "lon"),
                np.arange(3 * 3 * 2, dtype=np.float32).reshape(3, 3, 2),
                attrs={
                    "standard_name": "air_temperature",
                    "long_name": "Near-Surface Air Temperature",
                    "units": "K",
                },
            ),
            "ta": xr.Variable(
                ("time", "plev", "lat", "lon"),
                np.arange(3 * 2 * 3 * 2, dtype=np.float32).reshape(3, 2, 3, 2),
                attrs={
                    "standard_name": "air_temperature",
                    "long_name": "Air Temperature",
                    "units": "K",
                },
            ),
        },
        coords={
            "time": xr.Variable(
                "time",
                [15.0, 380.0, 779.0],
                attrs={
                    "standard_name": "time",
                    "long_name": "Time Intervals",
                    "units": "days since 1970-01-01 00:00:00",
                },
            ),
            "plev": xr.Variable(
                "plev",
                [100000.0, 80000.0],
                attrs={
                    "standard_name": "air_pressure",
                    "long_name": "Pressure Levels",
                    "units": "Pa",
                    "positive": "down",
                },
            ),
            "lat": xr.Variable(
                "lat",
                [-30.0, 0.0, 30.0],
                attrs={
                    "standard_name": "lat",
                    "long_name": "Latitude",
                    "units": "degrees_north",
                },
            ),
            "lon": xr.Variable(
                "lon",
                [50.0, 100.0],
                attrs={
                    "standard_name": "lon",
                    "long_name": "Longitude",
                    "units": "degrees_east",
                },
            ),
        },
        attrs={"test": 1.0},
    )


def test_check_coordinates_1d(
    time_coord: DimCoord,
    lat_coord_1d: DimCoord,
    lon_coord_1d: DimCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0), (lat_coord_1d, 1), (lon_coord_1d, 2)],
    )

    cube = check_coordinates(
        cube,
        [Coordinate("time"), Coordinate("lat"), Coordinate("lon")],
    )

    for name in ("var_name", "standard_name", "long_name"):
        assert getattr(cube.coord("time"), name) == getattr(Coordinate("time"), name)
        assert getattr(cube.coord("latitude"), name) == getattr(Coordinate("lat"), name)
        assert getattr(cube.coord("longitude"), name) == getattr(
            Coordinate("lon"),
            name,
        )


def test_check_coordinates_1d_fail(
    time_coord: DimCoord,
    lat_coord_1d: DimCoord,
    lon_coord_1d: DimCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0), (lat_coord_1d, 1), (lon_coord_1d, 2)],
    )
    msg = (
        r"Expected coordinates [Coordinate(var_name='time'), "
        r"Coordinate(var_name='lat')] do not cover all dimensions of cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(cube, [Coordinate("time"), Coordinate("lat")])


def test_check_coordinates_2d(
    time_coord: DimCoord,
    lat_coord_2d: AuxCoord,
    lon_coord_2d: AuxCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0)],
        aux_coords_and_dims=[(lat_coord_2d, (1, 2)), (lon_coord_2d, (1, 2))],
    )

    cube = check_coordinates(
        cube,
        [Coordinate("time"), Coordinate("lat"), Coordinate("lon")],
    )

    for name in ("var_name", "standard_name", "long_name"):
        assert getattr(cube.coord("time"), name) == getattr(Coordinate("time"), name)
        assert getattr(cube.coord("latitude"), name) == getattr(Coordinate("lat"), name)
        assert getattr(cube.coord("longitude"), name) == getattr(
            Coordinate("lon"),
            name,
        )


def test_check_coordinates_2d_fail(
    time_coord: DimCoord,
    lat_coord_2d: AuxCoord,
    lon_coord_2d: AuxCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0)],
        aux_coords_and_dims=[(lat_coord_2d, (1, 2)), (lon_coord_2d, (1, 2))],
    )
    msg = (
        r"Expected coordinates [Coordinate(var_name='lat'), "
        r"Coordinate(var_name='lon')] do not cover all dimensions of cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(cube, [Coordinate("lat"), Coordinate("lon")])


def test_check_coordinates_missing_coord_fail(time_coord: DimCoord) -> None:
    cube = Cube([0.0], dim_coords_and_dims=[(time_coord, 0)])
    msg = (
        r"Expected coordinate Coordinate(var_name='lat') with name 'latitude' "
        r"missing in cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(
            cube,
            [Coordinate("time"), Coordinate("lat"), Coordinate("lon")],
        )


def test_check_coordinates_general_coord_1d(
    time_coord: DimCoord,
    alevel_coord_1d: DimCoord,
) -> None:
    cube = Cube([[0.0]], dim_coords_and_dims=[(time_coord, 0), (alevel_coord_1d, 1)])

    cube = check_coordinates(cube, [Coordinate("time"), Coordinate("alevel")])

    for name in ("var_name", "standard_name", "long_name"):
        assert getattr(cube.coord("time"), name) == getattr(Coordinate("time"), name)
        assert getattr(cube.coord(alevel_coord_1d.name()), name) == getattr(
            Coordinate(alevel_coord_1d.var_name),
            name,
        )


def test_check_coordinates_general_coord_1d_fail(
    time_coord: DimCoord,
    alevel_coord_1d: DimCoord,
) -> None:
    cube = Cube([[0.0]], dim_coords_and_dims=[(time_coord, 0), (alevel_coord_1d, 1)])
    msg = (
        r"Expected coordinates [Coordinate(var_name='alevel')] do not cover "
        r"all dimensions of cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(cube, [Coordinate("alevel")])


def test_check_coordinates_general_coord_2d(
    time_coord: DimCoord,
    alevel_coord_2d: AuxCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0)],
        aux_coords_and_dims=[(alevel_coord_2d, (1, 2))],
    )

    cube = check_coordinates(cube, [Coordinate("time"), Coordinate("alevel")])

    for name in ("var_name", "standard_name", "long_name"):
        assert getattr(cube.coord("time"), name) == getattr(Coordinate("time"), name)
        assert getattr(cube.coord(alevel_coord_2d.name()), name) == getattr(
            Coordinate(alevel_coord_2d.var_name),
            name,
        )


def test_check_coordinates_general_coord_2d_fail(
    time_coord: DimCoord,
    alevel_coord_2d: AuxCoord,
) -> None:
    cube = Cube(
        [[[0.0]]],
        dim_coords_and_dims=[(time_coord, 0)],
        aux_coords_and_dims=[(alevel_coord_2d, (1, 2))],
    )
    msg = (
        r"Expected coordinates [Coordinate(var_name='alevel')] do not cover "
        r"all dimensions of cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(cube, [Coordinate("alevel")])


def test_check_coordinates_missing_general_coord_fail(time_coord: DimCoord) -> None:
    cube = Cube([0.0], dim_coords_and_dims=[(time_coord, 0)])
    msg = (
        r"Expected general coordinate Coordinate(var_name='alevel') with "
        r"allowed coordinates (Coordinate(var_name='alt'), "
        r"Coordinate(var_name='plev')) missing in cube"
    )
    with pytest.raises(CoordinateError, match=re.escape(msg)):
        check_coordinates(
            cube,
            [Coordinate("time"), Coordinate("alevel")],
        )


def test__run_additional_preprocessors(cube_2d: Cube) -> None:
    variable = Variable(
        "my_tas",
        "tas",
        "mon",
        additional_preprocessors={
            "esmvalcore.preprocessor.area_statistics": {"operator": "mean"},
        },
    )
    cube = _run_additional_preprocessors(cube_2d, variable)
    assert [c.name() for c in cube.coords(dim_coords=True)] == ["time"]
    assert cube.shape == (3,)


def test__run_additional_preprocessors_invalid_func_fail(cube_2d: Cube) -> None:
    variable = Variable(
        "my_tas",
        "tas",
        "mon",
        additional_preprocessors={"invalid.func": {"test": "1"}},
    )
    msg = r"Failed to load Python object 'invalid.func': No module named 'invalid'"
    with pytest.raises(ValueError, match=re.escape(msg)):
        _run_additional_preprocessors(cube_2d, variable)


def test__run_additional_preprocessors_calculation_error_fail(cube_2d: Cube) -> None:
    variable = Variable(
        "my_tas",
        "tas",
        "mon",
        additional_preprocessors={"tests.unit.raise_value_error": {"test": "1"}},
    )
    msg = (
        r"Failed to run preprocessor function 'tests.unit.raise_value_error' with "
        r"settings {'test': '1'} on Variable(id='my_tas'): value error"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        _run_additional_preprocessors(cube_2d, variable)


def test_get_prepared_cube_landsea_mask(cubes: CubeList) -> None:
    variable = Variable("tas", "tas", "mon", landsea_mask="land_only")
    cube = get_prepared_cube(cubes, variable)
    expected_data = np.ma.masked_invalid(
        [
            [[np.nan, np.nan], [np.nan, 3.0], [np.nan, 5.0]],
            [[np.nan, np.nan], [np.nan, 9.0], [np.nan, 11.0]],
            [[np.nan, np.nan], [np.nan, 15.0], [np.nan, 17.0]],
        ],
    )
    assert_masked_array_allclose(cube.data, expected_data)


def test_get_prepared_cube_ar6_regions_mask(cubes: CubeList) -> None:
    variable = Variable("tas", "tas", "mon", ar6_regions_mask=("E.Asia",))
    cube = get_prepared_cube(cubes, variable)
    expected_data = np.ma.masked_invalid(
        [
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, 5.0]],
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, 11.0]],
            [[np.nan, np.nan], [np.nan, np.nan], [np.nan, 17.0]],
        ],
    )
    assert_masked_array_allclose(cube.data, expected_data)


def test_get_prepared_cube_cubes(cubes: CubeList, variable_tas: Variable) -> None:
    cube = get_prepared_cube(cubes, variable_tas)
    assert cube.var_name == "tas"
    assert cube.shape == (3, 3, 2)


def test_get_prepared_cube_xarray_dataset(
    xarray_ds: xr.Dataset,
    variable_tas: Variable,
) -> None:
    cube = get_prepared_cube(xarray_ds, variable_tas)
    assert cube.var_name == "tas"
    assert cube.shape == (3, 3, 2)


def test_get_prepared_cube_no_data_fail(cubes: CubeList) -> None:
    variable = Variable("tauu", "tauu", "mon")
    msg = r"Got 0 cubes for constraint NameConstraint(var_name='tauu'), expecting 1."
    with pytest.raises(ConstraintMismatchError, match=re.escape(msg)):
        get_prepared_cube(cubes, variable)


def test__apply_masks_invalid_landsea_mask_fail(
    cube_2d: Cube,
) -> None:
    variable = Variable("tas", "tas", "mon", landsea_mask="invalid")
    msg = (
        r"Expected one of ('*', 'land_only', 'sea_only') for option 'landsea_mask' "
        r"of variable Variable(id='tas'), got 'invalid'"
    )
    with pytest.raises(ValueError, match=re.escape(msg)):
        _apply_masks(cube_2d, variable)


def test_check_data_scalar() -> None:
    cube = Cube(0, var_name="ecs")
    variable = Variable("ecs", "ecs", "fx")
    new_cube = _check_data(cube, variable)
    assert new_cube == cube


def test_check_data_invalid_min_year_fail(cube_2d: Cube) -> None:
    variable = Variable("tas", "tas", "mon", timerange="19600101/19710101")
    msg = (
        r"Selected timerange is 19600101/19710101, but data starts in year 1970 "
        r"for Variable(id='tas')"
    )
    with pytest.raises(MissingDataError, match=re.escape(msg)):
        _check_data(cube_2d, variable)


def test_check_data_invalid_max_year_fail(cube_2d: Cube) -> None:
    variable = Variable("tas", "tas", "mon", timerange="19700101/19800101")
    msg = (
        r"Selected timerange is 19700101/19800101, but data ends in year 1972 "
        r"for Variable(id='tas')"
    )
    with pytest.raises(MissingDataError, match=re.escape(msg)):
        _check_data(cube_2d, variable)


def test__extract_level_squeeze_cube(cube_3d: Cube, mocker: MockerFixture) -> None:
    cube_3d = cube_3d[:, [0], ...]
    z_coord = cube_3d.coord(axis="Z")
    mocker.patch.object(
        climateeval._utils,
        "extract_levels",
        autospec=True,
        return_value=cube_3d,
    )
    vertical_level = VerticalLevel(z_coord.name(), z_coord.units, z_coord.points[0])

    cube = _extract_level(cube_3d, vertical_level)

    assert cube.shape == (3, 3, 2)
    assert not cube.coords(z_coord.name(), dim_coords=True)
    assert cube.coords(z_coord.name(), dim_coords=False)


def test__extract_time_and_region_special_region_extraction(
    cube_2d: Cube,
    mocker: MockerFixture,
) -> None:
    mocker.patch.object(
        climateeval._utils,
        "extract_region",
        autospec=True,
        side_effect=ValueError("error"),
    )
    variable = Variable(
        "tas",
        "tas",
        "mon",
        min_lat=-10.0,
        max_lat=10.0,
        min_lon=40.0,
        max_lon=60.0,
    )

    new_cube = _extract_time_and_region(cube_2d, variable)

    assert new_cube != cube_2d
    assert new_cube.shape == (3,)
    lat = new_cube.coord("latitude")
    lon = new_cube.coord("longitude")
    assert lat.shape == (1,)
    assert lon.shape == (1,)
    np.testing.assert_allclose(lat.points, [0.0])
    np.testing.assert_allclose(lat.bounds, [[-15.0, 15.0]])
    np.testing.assert_allclose(lon.points, [50.0])
    np.testing.assert_allclose(lon.bounds, [[25.0, 75.0]])


def test__set_lon_to_0_360_curvilinear_grid() -> None:
    lon_coord = AuxCoord(
        [[-10.0, 10.0, 380.0]],
        standard_name="longitude",
        units="degrees_east",
    )
    cube = Cube([[1.0, 2.0, 3.0]], aux_coords_and_dims=[(lon_coord, (0, 1))])

    new_cube = _set_lon_to_0_360(cube)

    assert new_cube is not cube

    expected_lon_coord = AuxCoord(
        [[350.0, 10.0, 20.0]],
        standard_name="longitude",
        units="degrees_east",
    )
    assert new_cube.coord("longitude") == expected_lon_coord
    assert cube.coord("longitude") == lon_coord


def test__set_lon_to_0_360_1_bound() -> None:
    lon_coord = AuxCoord(
        [-10.0, 10.0, 380.0],
        bounds=[[-5.0], [15.0], [385.0]],
        standard_name="longitude",
        units="degrees_east",
    )
    cube = Cube([1.0, 2.0, 3.0], aux_coords_and_dims=[(lon_coord, 0)])

    new_cube = _set_lon_to_0_360(cube)

    assert new_cube is not cube

    expected_lon_coord = AuxCoord(
        [350.0, 10.0, 20.0],
        bounds=[[355.0], [15.0], [25.0]],
        standard_name="longitude",
        units="degrees_east",
    )
    assert new_cube.coord("longitude") == expected_lon_coord
    assert cube.coord("longitude") == lon_coord


def _named_cube(var_name: str) -> Cube:
    return Cube(np.array([1.0]), var_name=var_name)


def test_get_derived_cube_skips_missing_optional_input(
    mocker: MockerFixture,
) -> None:
    """Optional derivation inputs that are absent are skipped, not raised on."""
    sentinel = _named_cube("amoc")
    derive_mock = mocker.patch.object(
        climateeval._utils,
        "derive",
        return_value=sentinel,
    )

    # amoc derives from msftmz OR msftyz, both optional; supply only msftmz.
    amoc = Variable("amoc", "amoc", "mon")
    result = _get_derived_cube(CubeList([_named_cube("msftmz")]), amoc)

    assert result is sentinel
    # The absent optional input (msftyz) was skipped; derive received msftmz.
    (derivation_cubes,) = derive_mock.call_args.args
    assert [cube.var_name for cube in derivation_cubes] == ["msftmz"]
    assert derive_mock.call_args.kwargs["short_name"] == "amoc"


def test_get_derived_cube_raises_on_missing_required_input(
    mocker: MockerFixture,
) -> None:
    """A missing non-optional derivation input still raises."""
    mocker.patch.object(climateeval._utils, "derive")

    # lwcre derives from rlut and rlutcs, both required; omit rlut.
    lwcre = Variable("lwcre", "lwcre", "mon")
    with pytest.raises(ConstraintMismatchError):
        _get_derived_cube(CubeList([_named_cube("rlutcs")]), lwcre)


def test_load_cubes_reconciles_split_files_from_a_generator(
    tmp_path: Path,
    cube_2d: Cube,
) -> None:
    """Files that only differ in a per-file coordinate attribute load as one cube.

    `load_cubes` reads the URIs a second time for the reconciling reload, so a
    generator of paths must work too.
    """
    paths = []
    for year, attribute in ((2000, "a"), (2001, "b")):
        cube = cube_2d.copy()
        time = cube.coord("time")
        shift = (year - 2000) * 36500.0  # well past the first file's record
        time.points = time.points + shift
        if time.has_bounds():
            time.bounds = time.bounds + shift
        time.attributes["time_origin"] = attribute
        path = tmp_path / f"tas_{year}.nc"
        iris.save(cube, str(path))
        paths.append(path)
    assert len(iris.load([str(p) for p in paths])) == 2

    cubes = load_cubes(p for p in paths)

    assert len(cubes) == 1
    assert cubes[0].shape[0] == 2 * cube_2d.shape[0]


def test__has_split_variables_ignores_timeless_fields(cube_2d: Cube) -> None:
    timeless = cube_2d[0]
    timeless.remove_coord("time")
    assert not climateeval._utils._has_split_variables(
        CubeList([timeless, timeless.copy()]),
    )
    assert climateeval._utils._has_split_variables(CubeList([cube_2d, cube_2d.copy()]))


def test_get_prepared_cube_clips_to_timerange(cubes: CubeList) -> None:
    # The sample data holds one month in each of 1970, 1971 and 1972
    variable = Variable("tas", "tas", "mon", timerange="19700101/19711231")
    cube = get_prepared_cube(cubes, variable)
    assert cube.shape == (2, 3, 2)
    years = [
        d.year for d in cube.coord("time").units.num2date(cube.coord("time").points)
    ]
    assert years == [1970, 1971]
    np.testing.assert_allclose(cube.data, cubes[0].data[:2])
    # The input data is not modified
    assert cubes[0].shape == (3, 3, 2)


def test_get_prepared_cube_extracts_vertical_level() -> None:
    ta = get_simple_3d_cube(
        get_air_pressure_coord(),  # 1000 and 800 hPa
        var_name="ta",
        standard_name="air_temperature",
        units="K",
    )
    variable = Variable(
        "ta900",
        "ta",
        "mon",
        vertical_level=VerticalLevel("air_pressure", "hPa", 900.0),
    )

    cube = get_prepared_cube(CubeList([ta]), variable)

    # The level dimension is gone and the values are interpolated half way
    assert cube.shape == (3, 3, 2)
    assert not cube.coords("air_pressure", dim_coords=True)
    assert cube.coord("air_pressure").points == pytest.approx([900.0])
    assert cube.coord("air_pressure").units == "hPa"
    np.testing.assert_allclose(cube.data, ta.data.mean(axis=1))
    assert cube.units == "K"
    # The input data is not modified
    assert ta.coord("air_pressure").units == "Pa"


def test_get_prepared_cube_derives_missing_variable(cube_2d: Cube) -> None:
    rlut = cube_2d.copy()
    rlut.var_name = "rlut"
    rlut.standard_name = "toa_outgoing_longwave_flux"
    rlut.units = "W m-2"
    rlutcs = rlut.copy(rlut.core_data() + 30.0)
    rlutcs.var_name = "rlutcs"
    rlutcs.standard_name = "toa_outgoing_longwave_flux_assuming_clear_sky"
    lwcre = Variable("lwcre", "lwcre", "mon")
    assert lwcre.derived

    cube = get_prepared_cube(CubeList([rlut, rlutcs]), lwcre)

    # Longwave cloud radiative effect: clear-sky minus all-sky outgoing flux
    assert cube.shape == cube_2d.shape
    assert cube.units == "W m-2"
    np.testing.assert_allclose(cube.data, 30.0)


def test_get_prepared_cube_missing_derived_input_fail(cube_2d: Cube) -> None:
    rlut = cube_2d.copy()
    rlut.var_name = "rlut"
    with pytest.raises(ConstraintMismatchError):
        get_prepared_cube(CubeList([rlut]), Variable("lwcre", "lwcre", "mon"))
