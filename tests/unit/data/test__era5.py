from __future__ import annotations

import calendar
import re
from datetime import datetime
from typing import TYPE_CHECKING, Any

import iris
import numpy as np
import pytest
from cf_units import Unit
from iris.coords import AuxCoord, DimCoord
from iris.cube import Cube

from climateeval import Coordinate, Variable
from climateeval.data import (
    DataSourceInformation,
    ERA5Daily,
    ERA5Hourly,
    ERA5Monthly,
    _era5,
)
from climateeval.data._era5 import VARIABLE_MAPPING
from tests.sample_data.create_sample_data_sources import (
    get_air_pressure_coord,
    get_simple_2d_cube,
    get_simple_3d_cube,
)

if TYPE_CHECKING:
    from pathlib import Path

    from climateeval.data._era5 import ERA5

SECONDS_PER_HOUR = 3600.0
WATER_DENSITY = 1000.0
STANDARD_GRAVITY = 9.80665


@pytest.fixture(params=["monthly", "hourly"])
def data_source(request: pytest.FixtureRequest) -> ERA5:
    if request.param == "monthly":
        return ERA5Monthly()
    return ERA5Hourly()


def test_data_source(data_source: ERA5Monthly) -> None:
    assert data_source.name == "ERA5"
    assert data_source.information == DataSourceInformation(
        name="ERA5",
        category="reanalysis",
        institute="ECMWF",
        references=(
            "https://doi.org/10.24381/cds.f17050d7",
            "https://doi.org/10.24381/cds.6860a573",
            "https://doi.org/10.24381/cds.adbb2d47",
        ),
    )


@pytest.mark.parametrize("var_name", sorted(VARIABLE_MAPPING))
def test_variable_mapping_keys_are_known_variables(var_name: str) -> None:
    assert Variable(var_name, var_name, "mon").var_name == var_name


@pytest.mark.parametrize(
    ("var_name", "cds_name"),
    [
        ("ts", "skin_temperature"),
        ("zg", "geopotential"),
        ("psl", "mean_sea_level_pressure"),
        ("rsdt", "toa_incident_solar_radiation"),
        ("rsut", "top_net_solar_radiation"),
        ("rsutcs", "top_net_solar_radiation_clear_sky"),
    ],
)
def test_variable_mapping(var_name: str, cds_name: str) -> None:
    assert VARIABLE_MAPPING[var_name] == cds_name


@pytest.mark.parametrize(
    ("var_name", "monthly_dataset", "hourly_dataset", "on_pressure_levels"),
    [
        (
            "ts",
            "reanalysis-era5-single-levels-monthly-means",
            "reanalysis-era5-single-levels",
            False,
        ),
        (
            "zg",
            "reanalysis-era5-pressure-levels-monthly-means",
            "reanalysis-era5-pressure-levels",
            True,
        ),
    ],
)
def test_get_cds_client_retrieve_kwargs(
    data_source: ERA5,
    var_name: str,
    monthly_dataset: str,
    hourly_dataset: str,
    on_pressure_levels: bool,
) -> None:
    variable = Variable(var_name, var_name, "mon")

    (dataset, request) = data_source._get_cds_client_retrieve_kwargs(variable)

    if isinstance(data_source, ERA5Monthly):
        assert dataset == monthly_dataset
    else:
        assert dataset == hourly_dataset
    assert ("pressure_level" in request) is on_pressure_levels


@pytest.mark.parametrize("var_name", ["ts", "zg"])
def test_get_esmvaltool_facets(data_source: ERA5, var_name: str) -> None:
    variable = Variable(var_name, var_name, "mon")

    facets = data_source._get_esmvaltool_facets(variable)

    assert facets["short_name"] == var_name
    assert facets["project"] == "native6"
    assert facets["dataset"] == "ERA5"


@pytest.mark.parametrize("var_name", ["ts", "zg"])
def test_download_requests_correct_cds_variable(
    data_source: ERA5,
    var_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the CDS request without actually contacting the CDS."""
    retrieve_calls: list[tuple[str, dict[str, Any]]] = []
    formatted = tmp_path / f"{var_name}.nc"

    class MockResult:
        def download(self, _target: Path) -> None:
            """Pretend the CDS delivered a file (``format`` is mocked, too)."""

    class MockClient:
        def retrieve(self, dataset: str, request: dict[str, Any]) -> MockResult:
            retrieve_calls.append((dataset, request))
            return MockResult()

    monkeypatch.setattr("climateeval.data._era5.cdsapi.Client", MockClient)
    monkeypatch.setattr(
        type(data_source),
        "format",
        lambda *_args, **_kwargs: formatted,
    )

    paths = data_source.download(Variable(var_name, var_name, "mon"), tmp_path)

    assert paths == [formatted]
    assert len(retrieve_calls) == 1
    (_dataset, request) = retrieve_calls[0]
    assert request["variable"] == [VARIABLE_MAPPING[var_name]]
    assert request["data_format"] == "netcdf"


def test_download_unsupported_variable(data_source: ERA5, tmp_path: Path) -> None:
    variable = Variable("tos", "tos", "mon")

    with pytest.raises(NotImplementedError, match="is not supported for ERA5"):
        data_source.download(variable, tmp_path)


def test_download_unsupported_dimensions(
    data_source: ERA5,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only 3D (surface) and 4D (pressure level) fields can be requested."""

    def no_client() -> None:
        msg = "the CDS must not be contacted"
        raise AssertionError(msg)

    monkeypatch.setattr("climateeval.data._era5.cdsapi.Client", no_client)
    variable = Variable(
        "tas",
        "tas",
        "mon",
        coordinates=(Coordinate("lat"), Coordinate("lon")),
    )

    msg = "2D data (variable 'tas') is not supported for ERA5"
    with pytest.raises(ValueError, match=re.escape(msg)):
        data_source.download(variable, tmp_path)

    assert not list(tmp_path.rglob("*.nc"))


def _save_raw_cube(cube: Cube, tmp_path: Path) -> Path:
    """Save a mock raw (i.e., not yet CMORized) ERA5 file."""
    path = tmp_path / "raw.nc"
    iris.save(cube, path)
    return path


def test_format_ts(tmp_path: Path) -> None:
    """ERA5 skin temperature is CMORized to the surface temperature ``ts``."""
    raw_cube = get_simple_2d_cube(var_name="skt", units="K")
    raw_cube.data = raw_cube.core_data() + 250.0
    raw_path = _save_raw_cube(raw_cube, tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable("ts", "ts", "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "ts"
    assert cube.standard_name == "surface_temperature"
    assert cube.units == "K"
    np.testing.assert_allclose(
        np.sort(cube.data.ravel()),
        np.sort(raw_cube.data.ravel()),
        rtol=1e-6,
    )


def test_format_removes_expver(tmp_path: Path) -> None:
    """The ERA5/ERA5T experiment version of recent data is not CMOR."""
    raw_cube = get_simple_2d_cube(var_name="skt", units="K")
    raw_cube.add_aux_coord(AuxCoord(1, var_name="expver", long_name="expver"))
    raw_path = _save_raw_cube(raw_cube, tmp_path)
    assert iris.load_cube(raw_path).coords("expver")

    target = ERA5Monthly().format(
        raw_path,
        Variable("ts", "ts", "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "ts"
    assert not cube.coords("expver")
    assert target.parent == tmp_path / "data" / "reanalysis_ERA5" / "mon" / "ts"
    assert target.name == "ts_native6_ERA5_Amon_mon_19700131120000-19720304120000.nc"


def test_format_zg_converts_geopotential_to_height(tmp_path: Path) -> None:
    """ERA5 geopotential is divided by the standard gravity to give ``zg``."""
    raw_cube = get_simple_3d_cube(
        get_air_pressure_coord(),
        var_name="z",
        units="m2 s-2",
    )
    raw_cube.data = raw_cube.core_data() + 50000.0
    raw_path = _save_raw_cube(raw_cube, tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable("zg", "zg", "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "zg"
    assert cube.standard_name == "geopotential_height"
    assert cube.units == "m"
    np.testing.assert_allclose(
        np.sort(cube.data.ravel()),
        np.sort(raw_cube.data.ravel() / STANDARD_GRAVITY),
        rtol=1e-6,
    )


SECONDS_PER_DAY = 86400.0


def _save_raw_cubes(cubes: list[Cube], tmp_path: Path) -> Path:
    """Save several mock raw ERA5 variables into one file (as the CDS does)."""
    path = tmp_path / "raw.nc"
    iris.save(cubes, path)
    return path


def _raw_accumulation(var_name: str, value: float) -> Cube:
    """Get a raw monthly mean ERA5 accumulation (J m-2 per day) of ``value`` W m-2."""
    cube = get_simple_2d_cube(var_name=var_name, units="J m**-2")
    cube.data = np.full(cube.shape, value * SECONDS_PER_DAY, dtype=np.float32)
    return cube


def test_format_psl(tmp_path: Path) -> None:
    raw_cube = get_simple_2d_cube(var_name="msl", units="Pa")
    raw_cube.data = raw_cube.core_data() + 100000.0
    raw_path = _save_raw_cube(raw_cube, tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable("psl", "psl", "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "psl"
    assert cube.standard_name == "air_pressure_at_mean_sea_level"
    assert cube.units == "Pa"
    np.testing.assert_allclose(
        np.sort(cube.data.ravel()),
        np.sort(raw_cube.data.ravel()),
        rtol=1e-6,
    )


def test_format_rsdt(tmp_path: Path) -> None:
    raw_path = _save_raw_cubes([_raw_accumulation("tisr", 340.0)], tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable("rsdt", "rsdt", "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "rsdt"
    assert cube.standard_name == "toa_incoming_shortwave_flux"
    assert cube.units == "W m-2"
    np.testing.assert_allclose(cube.data, 340.0, rtol=1e-6)


@pytest.mark.parametrize(
    ("var_name", "net_name", "standard_name"),
    [
        ("rsut", "tsr", "toa_outgoing_shortwave_flux"),
        ("rsutcs", "tsrc", "toa_outgoing_shortwave_flux_assuming_clear_sky"),
    ],
)
def test_format_rsut_is_incident_minus_net(
    tmp_path: Path,
    var_name: str,
    net_name: str,
    standard_name: str,
) -> None:
    """Upward SW at the TOA is incident minus net downward, in W m-2."""
    incident = _raw_accumulation("tisr", 340.0)
    net = _raw_accumulation(net_name, 240.0)
    # Vary the net flux in space so that a mix-up of the fields would show
    net.data = net.core_data() + np.arange(net.data.size).reshape(net.shape) * 1e4
    raw_path = _save_raw_cubes([incident, net], tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable(var_name, var_name, "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == var_name
    assert cube.standard_name == standard_name
    assert cube.units == "W m-2"
    assert cube.attributes["positive"] == "up"
    expected = (incident.data - net.data) / SECONDS_PER_DAY
    np.testing.assert_allclose(cube.data, expected, rtol=1e-4)


def test_format_rsut_needs_incident_radiation(tmp_path: Path) -> None:
    raw_path = _save_raw_cubes([_raw_accumulation("tsr", 240.0)], tmp_path)

    with pytest.raises(ValueError, match=r"missing variable\(s\) \['tisr'\]"):
        ERA5Monthly().format(
            raw_path,
            Variable("rsut", "rsut", "mon"),
            data_root_dir=tmp_path / "data",
        )


@pytest.mark.parametrize(
    ("var_name", "raw_name"),
    [("rlut", "ttr"), ("rlutcs", "ttrc")],
)
def test_format_rlut_is_upward_flux(
    tmp_path: Path,
    var_name: str,
    raw_name: str,
) -> None:
    """ERA5 thermal radiation is downward (negative); CMOR ``rlut`` is upward."""
    raw_path = _save_raw_cubes([_raw_accumulation(raw_name, -240.0)], tmp_path)

    target = ERA5Monthly().format(
        raw_path,
        Variable(var_name, var_name, "mon"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == var_name
    assert cube.units == "W m-2"
    assert cube.attributes["positive"] == "up"
    np.testing.assert_allclose(cube.data, 240.0, rtol=1e-6)


@pytest.mark.parametrize("var_name", ["rsut", "rsutcs"])
def test_download_derived_variable_requests_incident_radiation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    var_name: str,
) -> None:
    retrieve_calls: list[tuple[str, dict[str, Any]]] = []

    class MockResult:
        def download(self, _target: Path) -> None:
            """Pretend the CDS delivered a file (``format`` is mocked, too)."""

    class MockClient:
        def retrieve(self, dataset: str, request: dict[str, Any]) -> MockResult:
            retrieve_calls.append((dataset, request))
            return MockResult()

    monkeypatch.setattr("climateeval.data._era5.cdsapi.Client", MockClient)
    monkeypatch.setattr(
        ERA5Monthly,
        "format",
        lambda *_args, **_kwargs: tmp_path / "x.nc",
    )

    ERA5Monthly().download(Variable(var_name, var_name, "mon"), tmp_path)

    assert retrieve_calls[0][1]["variable"] == [
        VARIABLE_MAPPING[var_name],
        "toa_incident_solar_radiation",
    ]


@pytest.mark.parametrize("var_name", ["rsut", "rsutcs"])
def test_daily_derived_variable_not_supported(
    tmp_path: Path,
    var_name: str,
) -> None:
    variable = Variable(var_name, var_name, "day", timerange="1990/1991")

    with pytest.raises(NotImplementedError, match="is not supported for daily ERA5"):
        ERA5Daily().download(variable, tmp_path)


# ERA5Daily


@pytest.fixture
def daily_data_source() -> ERA5Daily:
    return ERA5Daily()


def _save_raw_hourly_file(
    path: Path,
    var_name: str,
    units: str,
    *,
    year: int,
    n_days: int = 3,
) -> Cube:
    """Save a mock raw (i.e., not yet CMORized) hourly ERA5 file.

    Returns the cube that was saved so that tests can compare the daily
    statistics against the hourly input data.
    """
    n_times = 24 * n_days
    rng = np.random.default_rng(n_times + year)
    time = DimCoord(
        np.arange(n_times, dtype=np.float64),
        var_name="time",
        standard_name="time",
        units=f"hours since {year}-01-01 00:00:00",
    )
    lat = DimCoord(
        [-30.0, 30.0],
        var_name="lat",
        standard_name="latitude",
        units="degrees_north",
    )
    lon = DimCoord(
        [0.0, 90.0],
        var_name="lon",
        standard_name="longitude",
        units="degrees_east",
    )
    cube = Cube(
        rng.random((n_times, 2, 2), dtype=np.float32),
        var_name=var_name,
        units=units,
        dim_coords_and_dims=[(time, 0), (lat, 1), (lon, 2)],
    )
    iris.save(cube, path)
    return cube


def test_daily_data_source(daily_data_source: ERA5Daily) -> None:
    assert daily_data_source.name == "ERA5"
    assert daily_data_source.information == DataSourceInformation(
        name="ERA5",
        category="reanalysis",
        institute="ECMWF",
        references=(
            "https://doi.org/10.24381/cds.f17050d7",
            "https://doi.org/10.24381/cds.6860a573",
            "https://doi.org/10.24381/cds.adbb2d47",
        ),
    )


@pytest.mark.parametrize(
    ("var_name", "source_var_name"),
    [("pr", "pr"), ("tas", "tas"), ("tasmax", "tas"), ("tasmin", "tas")],
)
def test_daily_source_var_name(
    daily_data_source: ERA5Daily,
    var_name: str,
    source_var_name: str,
) -> None:
    """The daily temperature extremes are aggregated from hourly ``tas``."""
    variable = Variable(var_name, var_name, "day")

    assert daily_data_source._get_source_var_name(variable) == source_var_name
    assert (
        daily_data_source._get_hourly_esmvaltool_facets(variable)["short_name"]
        == source_var_name
    )


@pytest.mark.parametrize(
    ("timerange", "years"),
    [
        ("1990/1990", [1990]),
        ("1990/1992", [1990, 1991, 1992]),
        ("19900101/19911231", [1990, 1991]),
    ],
)
def test_daily_get_years(
    daily_data_source: ERA5Daily,
    timerange: str,
    years: list[int],
) -> None:
    variable = Variable("tas", "tas", "day", timerange=timerange)

    assert daily_data_source._get_years(variable) == years


@pytest.mark.parametrize("timerange", ["*", "1990", "1990/*", "P5Y/1990"])
def test_daily_get_years_needs_explicit_timerange(
    daily_data_source: ERA5Daily,
    timerange: str,
) -> None:
    variable = Variable("tas", "tas", "day", timerange=timerange)

    with pytest.raises(ValueError, match="needs an explicit timerange"):
        daily_data_source._get_years(variable)


def test_daily_get_years_reversed_timerange(daily_data_source: ERA5Daily) -> None:
    variable = Variable("tas", "tas", "day", timerange="1992/1990")

    with pytest.raises(ValueError, match="must not be later than end year"):
        daily_data_source._get_years(variable)


def test_daily_get_cds_client_retrieve_kwargs(daily_data_source: ERA5Daily) -> None:
    variable = Variable("tasmax", "tasmax", "day", timerange="1990/1991")

    (dataset, request) = daily_data_source._get_cds_client_retrieve_kwargs(variable)

    assert dataset == "reanalysis-era5-single-levels"
    assert request["product_type"] == "reanalysis"
    assert request["year"] == ["1990", "1991"]
    assert len(request["month"]) == 12
    assert len(request["day"]) == 31
    assert len(request["time"]) == 24
    assert "pressure_level" not in request


def test_daily_get_cds_client_retrieve_kwargs_4d(
    daily_data_source: ERA5Daily,
) -> None:
    """Pressure level data cannot be aggregated to daily data (yet)."""
    variable = Variable("ta", "ta", "day", timerange="1990/1991")

    with pytest.raises(ValueError, match="is not supported for daily ERA5"):
        daily_data_source._get_cds_client_retrieve_kwargs(variable)


def test_daily_download_unsupported_variable(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
) -> None:
    variable = Variable("tos", "tos", "day", timerange="1990/1991")

    with pytest.raises(NotImplementedError, match="is not supported for daily ERA5"):
        daily_data_source.download(variable, tmp_path)


def test_daily_download_requests_one_year_at_a_time(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check the CDS requests without actually contacting the CDS."""
    retrieve_calls: list[tuple[str, dict[str, Any]]] = []
    format_calls: list[list[Path]] = []
    formatted = tmp_path / "tasmax.nc"

    class MockResult:
        def download(self, _target: Path) -> None:
            """Pretend the CDS delivered a file (``format`` is mocked, too)."""

    class MockClient:
        def retrieve(self, dataset: str, request: dict[str, Any]) -> MockResult:
            retrieve_calls.append((dataset, request))
            return MockResult()

    def mock_format(
        _self: ERA5Daily,
        input_file: list[Path],
        _variable: Variable,
        **_kwargs: Any,
    ) -> Path:
        format_calls.append(input_file)
        return formatted

    monkeypatch.setattr("climateeval.data._era5.cdsapi.Client", MockClient)
    monkeypatch.setattr(ERA5Daily, "format", mock_format)

    variable = Variable("tasmax", "tasmax", "day", timerange="1990/1992")
    paths = daily_data_source.download(variable, tmp_path)

    assert paths == [formatted]
    assert [request["year"] for (_dataset, request) in retrieve_calls] == [
        ["1990"],
        ["1991"],
        ["1992"],
    ]
    # ERA5 does not serve daily temperature extremes, they are aggregated from
    # the hourly 2m temperature
    for _dataset, request in retrieve_calls:
        assert request["variable"] == ["2m_temperature"]
        assert request["data_format"] == "netcdf"
    assert len(format_calls) == 1
    assert len(format_calls[0]) == 3


@pytest.fixture
def era5_pool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a small ERA5 pool with the daily precipitation of 1999 and 2000.

    The amount is 8.64 mm on the first day of the first month and increases by
    0.0864 mm (1e-6 kg m-2 s-1) per day.
    """
    pool = tmp_path / "pool"
    lats = np.arange(-80.0, 81.0, 20.0)
    lons = np.arange(0.0, 360.0, 30.0)
    lat, lon = (grid.ravel() for grid in np.meshgrid(lats, lons))
    units = Unit("hours since 1970-01-01", calendar="standard")
    n_days = 0
    for year in (1999, 2000):
        for month in range(1, 13):
            days = calendar.monthrange(year, month)[1]
            time = DimCoord(
                [
                    units.date2num(datetime(year, month, day, 12, 30))  # noqa: DTZ001
                    for day in range(1, days + 1)
                ],
                standard_name="time",
                units=units,
            )
            amount = 8.64e-3 + 8.64e-5 * np.arange(n_days, n_days + days)
            n_days += days
            cube = Cube(
                np.broadcast_to(amount[:, None], (days, lat.size)).copy(),
                long_name="unknown",
                dim_coords_and_dims=[(time, 0)],
                aux_coords_and_dims=[
                    (AuxCoord(lat, standard_name="latitude", units="degrees"), 1),
                    (AuxCoord(lon, standard_name="longitude", units="degrees"), 1),
                ],
                attributes={"month": str(month)},
            )
            path = pool / _era5.DAILY_POOL_FILES["pr"].format(year=year, month=month)
            path.parent.mkdir(parents=True, exist_ok=True)
            netcdf = path.with_suffix(".nc")
            iris.save(cube, netcdf)
            netcdf.rename(path)
    monkeypatch.setenv("CLIMATEEVAL_ERA5_POOL_DIR", str(pool))
    # The outermost latitudes are poleward of all points, as for the real data
    monkeypatch.setattr(_era5, "_POOL_TARGET_GRID", "10x10")
    return pool


def test_daily_precipitation_is_read_from_the_pool(
    daily_data_source: ERA5Daily,
    era5_pool: Path,
    tmp_path: Path,
) -> None:
    variable = Variable("pr", "pr", "day", timerange="1999/2000")

    paths = daily_data_source.download(variable, tmp_path)

    assert len(paths) == 2
    cube = iris.load_cube(paths[1])
    assert cube.shape == (366, 18, 36)
    assert cube.dtype == np.float32
    assert cube.units == "kg m-2 s-1"
    assert cube.standard_name == "precipitation_flux"
    assert not np.ma.is_masked(cube.data)
    # 1999 has 365 days
    np.testing.assert_allclose(cube.data[0], 1.0e-4 + 365 * 1.0e-6, rtol=1e-5)
    time = cube.coord("time")
    bounds = time.units.num2date(time.bounds[0])
    assert [str(bound) for bound in bounds] == [
        "2000-01-01 00:00:00",
        "2000-01-02 00:00:00",
    ]

    # The formatted files are found again
    prepared = daily_data_source.get_cube(
        tmp_path,
        variable,
        download_missing_data=False,
    )
    assert prepared.shape[0] == 365 + 366


@pytest.mark.parametrize(
    ("var_name", "timerange", "pool_dir"),
    [
        ("pr", "2000/2001", None),  # 2001 is not in the pool
        ("tas", "1999/2000", None),  # not available
        ("pr", "1999/2000", ""),  # switched off
    ],
)
def test_daily_data_not_in_the_pool(
    era5_pool: Path,
    monkeypatch: pytest.MonkeyPatch,
    var_name: str,
    timerange: str,
    pool_dir: str | None,
) -> None:
    if pool_dir is not None:
        monkeypatch.setenv("CLIMATEEVAL_ERA5_POOL_DIR", pool_dir)
    variable = Variable(var_name, var_name, "day", timerange=timerange)
    assert ERA5Daily()._get_pool_files(variable) == []


@pytest.mark.parametrize(
    ("var_name", "operator", "cell_method"),
    [
        ("tas", "mean", "mean"),
        ("tasmax", "max", "maximum"),
        ("tasmin", "min", "minimum"),
    ],
)
def test_daily_format_temperature(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
    var_name: str,
    operator: str,
    cell_method: str,
) -> None:
    """Hourly 2m temperature is aggregated to the daily statistics."""
    raw_path = tmp_path / "raw.nc"
    raw_cube = _save_raw_hourly_file(raw_path, "t2m", "K", year=1990, n_days=3)

    target = daily_data_source.format(
        raw_path,
        Variable(var_name, var_name, "day", timerange="1990/1990"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == var_name
    assert cube.standard_name == "air_temperature"
    assert cube.units == "K"
    assert cube.coord("height").points == [2.0]
    assert [c.method for c in cube.cell_methods] == [cell_method]
    assert cube.shape == (3, 2, 2)
    expected = getattr(raw_cube.data.reshape(3, 24, 2, 2), operator)(axis=1)
    np.testing.assert_allclose(cube.data, expected, rtol=1e-6)


def test_daily_format_removes_expver(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
) -> None:
    """The ERA5/ERA5T experiment version of recent data is not CMOR."""
    raw_path = tmp_path / "raw.nc"
    raw_cube = _save_raw_hourly_file(raw_path, "t2m", "K", year=1990, n_days=2)
    raw_cube.add_aux_coord(AuxCoord(1, var_name="expver", long_name="expver"))
    iris.save(raw_cube, raw_path)
    assert iris.load_cube(raw_path).coords("expver")

    target = daily_data_source.format(
        raw_path,
        Variable("tas", "tas", "day", timerange="1990/1990"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "tas"
    assert not cube.coords("expver")
    expected = raw_cube.data.reshape(2, 24, 2, 2).mean(axis=1)
    np.testing.assert_allclose(cube.data, expected, rtol=1e-6)


def test_daily_format_pr(daily_data_source: ERA5Daily, tmp_path: Path) -> None:
    """Accumulated hourly precipitation becomes a daily mean flux."""
    raw_path = tmp_path / "raw.nc"
    raw_cube = _save_raw_hourly_file(raw_path, "tp", "m", year=1990, n_days=3)

    target = daily_data_source.format(
        raw_path,
        Variable("pr", "pr", "day", timerange="1990/1990"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.var_name == "pr"
    assert cube.standard_name == "precipitation_flux"
    assert cube.units == "kg m-2 s-1"
    assert [c.method for c in cube.cell_methods] == ["mean"]
    # The hourly accumulations (m) are converted to fluxes before the
    # aggregation, so the daily mean flux is the daily total divided by the
    # length of a day
    hourly_flux = raw_cube.data * WATER_DENSITY / SECONDS_PER_HOUR
    # The accumulated field is shifted back by 30 minutes, so the raw 00:00
    # step belongs to the previous day (which is dropped by the timerange) and
    # the first day of the requested year runs from 00:30 to 23:30
    assert cube.shape == (3, 2, 2)
    np.testing.assert_allclose(
        cube.data[0],
        hourly_flux[1:25].mean(axis=0),
        rtol=1e-6,
    )


def test_daily_format_concatenates_years(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
) -> None:
    """The raw files of all requested years are aggregated together."""
    raw_paths = [tmp_path / f"raw_{year}.nc" for year in (1990, 1991)]
    for path, year in zip(raw_paths, (1990, 1991), strict=True):
        _save_raw_hourly_file(path, "t2m", "K", year=year, n_days=2)

    target = daily_data_source.format(
        raw_paths,
        Variable("tasmax", "tasmax", "day", timerange="1990/1991"),
        data_root_dir=tmp_path / "data",
    )

    cube = iris.load_cube(target)
    assert cube.shape == (4, 2, 2)


def test_daily_format_output_dir(
    daily_data_source: ERA5Daily,
    tmp_path: Path,
) -> None:
    """Daily data is stored next to, not on top of, other frequencies."""
    raw_path = tmp_path / "raw.nc"
    _save_raw_hourly_file(raw_path, "t2m", "K", year=1990, n_days=2)

    target = daily_data_source.format(
        raw_path,
        Variable("tas", "tas", "day", timerange="1990/1990"),
        data_root_dir=tmp_path / "data",
    )

    assert target.parent == tmp_path / "data" / "reanalysis_ERA5" / "day" / "tas"
    assert target.name.startswith("tas_native6_ERA5_day_day_")
