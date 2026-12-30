from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from climateeval import (
    NO_LEVEL,
    Coordinate,
    Variable,
    VerticalLevel,
)
from climateeval._variable import (
    COORDINATES,
    VARIABLES,
    _read_coordinates,
    _read_variables,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_variables() -> None:
    assert VARIABLES


def test_external_variables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    var_file = tmp_path / "variables.yml"
    var_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLIMATEEVAL_VARIABLES_FILE", str(var_file))
    variables = _read_variables()
    assert variables == {}


def test_coordinates() -> None:
    assert COORDINATES


def test_external_coordinates(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    coord_file = tmp_path / "coordinates.yml"
    coord_file.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("CLIMATEEVAL_COORDINATES_FILE", str(coord_file))
    coordinates = _read_coordinates()
    assert coordinates == {}


def test_lat() -> None:
    coord = Coordinate("lat")

    assert coord.var_name == "lat"
    assert coord.long_name == "Latitude"
    assert coord.standard_name == "latitude"
    assert coord.units == "degrees_north"
    assert coord.allowed_coordinates == ()


def test_alevel() -> None:
    coord = Coordinate("alevel")

    assert coord.var_name == "alevel"
    assert coord.long_name == ""
    assert coord.standard_name == ""
    assert coord.units == ""
    assert coord.allowed_coordinates == (Coordinate("alt"), Coordinate("plev"))


def test_custom_coordinate() -> None:
    coord = Coordinate(
        "lat",
        long_name="LAT",
        standard_name="longitude",
        units="kg",
        allowed_coordinates=(Coordinate("time"),),
    )

    assert coord.var_name == "lat"
    assert coord.long_name == "LAT"
    assert coord.standard_name == "longitude"
    assert coord.units == "kg"
    assert coord.allowed_coordinates == (Coordinate("time"),)


@pytest.mark.parametrize(
    ("coord", "name"),
    [
        ("alt", "altitude"),
        ("hour", "hour"),
        ("plev", "air_pressure"),
    ],
)
def test_coordinate_name(coord: str, name: str) -> None:
    assert Coordinate(coord).name() == name


def test_coordinate_name_long_name() -> None:
    coord = Coordinate("lat")
    # Remove standard_name (see
    # https://docs.python.org/3/library/dataclasses.html#frozen-instances)
    object.__setattr__(coord, "standard_name", "")
    assert coord.name() == "Latitude"


def test_coordinate_name_var_name() -> None:
    coord = Coordinate("lat")
    # Remove standard_name and long_name (see
    # https://docs.python.org/3/library/dataclasses.html#frozen-instances)
    object.__setattr__(coord, "standard_name", "")
    object.__setattr__(coord, "long_name", "")
    assert coord.name() == "lat"


def test_invalid_coordinate() -> None:
    msg = r"Coordinate 'invalid_coordinate' not supported yet"
    with pytest.raises(NotImplementedError, match=re.escape(msg)):
        Coordinate("invalid_coordinate")


def test_tas() -> None:
    var = Variable("my_tas", "tas", "mon")

    assert var.id == "my_tas"
    assert var.var_name == "tas"
    assert var.frequency == "mon"

    settings = {
        "vertical_level": NO_LEVEL,
        "min_lat": -90.0,
        "max_lat": 90.0,
        "min_lon": 0.0,
        "max_lon": 360.0,
        "landsea_mask": "*",
        "ar6_regions_mask": (),
        "timerange": "*",
        "units": "K",
        "diagnostic_kwargs": {},
        "additional_preprocessors": {},
    }
    assert var.get_preprocessing_settings() == settings
    for key, val in settings.items():
        assert getattr(var, key) == val

    assert np.isnan(var.reasonable_min)
    assert np.isnan(var.reasonable_max)

    assert var.coordinates == (
        Coordinate("time"),
        Coordinate("lat"),
        Coordinate("lon"),
    )
    assert var.derived is False
    assert var.long_name == "Near-Surface Air Temperature"
    assert var.realm == "atmos"
    assert var.standard_name == "air_temperature"
    assert var.cmip6_table_id == "Amon"
    assert var.ndim == 3


def test_tas_custom_metadata() -> None:
    var = Variable(
        "my_tas",
        "tas",
        "mon",
        long_name="TAS",
        units="degC",
        cmip6_table_id="AERmon",
        coordinates=(Coordinate("time"),),
    )

    assert var.id == "my_tas"
    assert var.var_name == "tas"
    assert var.frequency == "mon"

    settings = {
        "vertical_level": NO_LEVEL,
        "min_lat": -90.0,
        "max_lat": 90.0,
        "min_lon": 0.0,
        "max_lon": 360.0,
        "landsea_mask": "*",
        "ar6_regions_mask": (),
        "timerange": "*",
        "units": "degC",
        "diagnostic_kwargs": {},
        "additional_preprocessors": {},
    }
    assert var.get_preprocessing_settings() == settings
    for key, val in settings.items():
        assert getattr(var, key) == val

    assert np.isnan(var.reasonable_min)
    assert np.isnan(var.reasonable_max)

    assert var.coordinates == (Coordinate("time"),)
    assert var.derived is False
    assert var.long_name == "TAS"
    assert var.realm == "atmos"
    assert var.standard_name == "air_temperature"
    assert var.cmip6_table_id == "AERmon"
    assert var.ndim == 1


def test_ta() -> None:
    var = Variable("my_ta", "ta", "mon")

    assert var.id == "my_ta"
    assert var.var_name == "ta"
    assert var.frequency == "mon"

    settings = {
        "vertical_level": NO_LEVEL,
        "min_lat": -90.0,
        "max_lat": 90.0,
        "min_lon": 0.0,
        "max_lon": 360.0,
        "landsea_mask": "*",
        "ar6_regions_mask": (),
        "timerange": "*",
        "units": "K",
        "diagnostic_kwargs": {},
        "additional_preprocessors": {},
    }
    assert var.get_preprocessing_settings() == settings
    for key, val in settings.items():
        assert getattr(var, key) == val

    assert np.isnan(var.reasonable_min)
    assert np.isnan(var.reasonable_max)

    assert var.coordinates == (
        Coordinate("time"),
        Coordinate("alevel"),
        Coordinate("lat"),
        Coordinate("lon"),
    )
    assert var.derived is False
    assert var.long_name == "Air Temperature"
    assert var.realm == "atmos"
    assert var.standard_name == "air_temperature"
    assert var.cmip6_table_id == "Amon"
    assert var.ndim == 4


def test_lwcre() -> None:
    var = Variable("my_lwcre", "lwcre", "mon", min_lat=0.0, max_lon=180.0)

    assert var.id == "my_lwcre"
    assert var.var_name == "lwcre"
    assert var.frequency == "mon"

    settings = {
        "vertical_level": NO_LEVEL,
        "min_lat": 0.0,
        "max_lat": 90.0,
        "min_lon": 0.0,
        "max_lon": 180.0,
        "landsea_mask": "*",
        "ar6_regions_mask": (),
        "timerange": "*",
        "units": "W m-2",
        "diagnostic_kwargs": {},
        "additional_preprocessors": {},
    }
    assert var.get_preprocessing_settings() == settings
    for key, val in settings.items():
        assert getattr(var, key) == val

    assert np.isnan(var.reasonable_min)
    assert np.isnan(var.reasonable_max)

    assert var.coordinates == (
        Coordinate("time"),
        Coordinate("lat"),
        Coordinate("lon"),
    )
    assert var.derived is True
    assert var.long_name == "TOA Longwave Cloud Radiative Effect"
    assert var.realm == "atmos"
    assert var.standard_name == ""
    assert var.cmip6_table_id == "Amon"
    assert var.ndim == 3


def test_invalid_variable_fail() -> None:
    msg = r"Variable 'invalid_variable' not supported yet"
    with pytest.raises(NotImplementedError, match=re.escape(msg)):
        Variable("my_var", "invalid_variable", "mon")


@pytest.mark.parametrize(
    ("variable_kwargs", "expected_settings"),
    [
        (
            {"min_lat": 0.0, "max_lon": 180.0},
            {
                "vertical_level": NO_LEVEL,
                "min_lat": 0.0,
                "max_lat": 90.0,
                "min_lon": 0.0,
                "max_lon": 180.0,
                "landsea_mask": "*",
                "ar6_regions_mask": (),
                "timerange": "*",
                "units": "W m-2",
                "diagnostic_kwargs": {},
                "additional_preprocessors": {},
            },
        ),
        (
            {
                "units": "kW w-2",
                "landsea_mask": "land-only",
                "ar6_regions_mask": ("Caribbean", "E.Europe"),
                "diagnostic_kwargs": {"test": 1},
                "additional_preprocessors": {"func": {"kwarg": 1}},
            },
            {
                "vertical_level": NO_LEVEL,
                "min_lat": -90.0,
                "max_lat": 90.0,
                "min_lon": 0.0,
                "max_lon": 360.0,
                "landsea_mask": "land-only",
                "ar6_regions_mask": ("Caribbean", "E.Europe"),
                "timerange": "*",
                "units": "kW w-2",
                "diagnostic_kwargs": {"test": 1},
                "additional_preprocessors": {"func": {"kwarg": 1}},
            },
        ),
    ],
)
def test_settings(
    variable_kwargs: dict[str, Any],
    expected_settings: dict[str, Any],
) -> None:
    var = Variable("my_lwcre", "lwcre", "mon", **variable_kwargs)
    assert var.get_preprocessing_settings() == expected_settings


def test_get_required_variables_derived() -> None:
    var = Variable("my_lwcre", "lwcre", "mon", min_lat=0.0, max_lon=180.0)
    required_vars = var.get_required_variables()
    assert required_vars == (
        Variable("rlut", "rlut", "mon", min_lat=0.0, max_lon=180.0),
        Variable("rlutcs", "rlutcs", "mon", min_lat=0.0, max_lon=180.0),
    )


def test_get_required_variables_not_derived() -> None:
    var = Variable("my_tas", "tas", "mon")
    required_vars = var.get_required_variables()
    assert required_vars == (var,)


@pytest.mark.parametrize(
    ("var_name", "frequency", "cmip6_table_id"),
    [
        ("gpp", "mon", "Lmon"),
        ("pr", "yr", ""),
        ("pr", "mon", "Amon"),
        ("pr", "day", "day"),
        # CMIP6 defines daily ps (and e.g. rsut) only in the CFday table
        ("ps", "day", "CFday"),
        ("rsut", "day", "CFday"),
        ("ps", "mon", "Amon"),
        ("pr", "3hr", "3hr"),
        ("pr", "1hr", "E1hr"),
        ("tas", "yr", ""),
        ("tas", "mon", "Amon"),
        ("tas", "day", "day"),
        ("tas", "3hr", "3hr"),
        ("tas", "1hr", "AERhr"),
        ("tos", "yr", "Oyr"),
        ("tos", "mon", "Omon"),
        ("tos", "day", "Oday"),
        ("tos", "3hr", ""),
        ("tos", "1hr", ""),
    ],
)
def test_cmip6_table_id(var_name: str, frequency: str, cmip6_table_id: str) -> None:
    var = Variable(var_name, var_name, frequency)
    assert var.cmip6_table_id == cmip6_table_id


def test_vertical_level_str() -> None:
    vertical_level = VerticalLevel("air_pressure", "hPa", 850.0)
    assert str(vertical_level) == "air_pressure = 850.0 hPa"


@pytest.mark.parametrize(
    ("var_name", "units", "standard_name"),
    [
        # Not in the CMOR tables
        ("tlt", "K", ""),
        ("tmt", "K", ""),
        ("tls", "K", ""),
        ("eis", "K", ""),
        ("lts", "K", ""),
        # CMOR variables (AMIP-style comparisons)
        ("hurs", "%", "relative_humidity"),
        ("huss", "1", "specific_humidity"),
        ("prw", "kg m-2", "atmosphere_mass_content_of_water_vapor"),
        ("psl", "Pa", "air_pressure_at_mean_sea_level"),
        ("rsutcs", "W m-2", "toa_outgoing_shortwave_flux_assuming_clear_sky"),
        ("rsdt", "W m-2", "toa_incoming_shortwave_flux"),
        ("evspsbl", "kg m-2 s-1", "water_evapotranspiration_flux"),
        ("tasmax", "K", "air_temperature"),
        ("tasmin", "K", "air_temperature"),
        ("tos", "degC", "sea_surface_temperature"),
        ("siconc", "%", "sea_ice_area_fraction"),
    ],
)
def test_amip_comparison_variables(
    var_name: str,
    units: str,
    standard_name: str,
) -> None:
    variable = Variable(var_name, var_name, "mon")

    assert variable.units == units
    assert variable.standard_name == standard_name
    assert not variable.derived
    assert variable.ndim == 3
    assert [c.var_name for c in variable.coordinates] == ["time", "lat", "lon"]


@pytest.mark.parametrize(
    "var_name",
    ["tlt", "tmt", "tls", "eis", "lts", "hurs", "huss"],
)
def test_new_atmospheric_variables_use_amon(var_name: str) -> None:
    assert Variable(var_name, var_name, "mon").cmip6_table_id == "Amon"


def test_sftlf() -> None:
    variable = Variable("sftlf", "sftlf", "fx")

    assert variable.units == "%"
    assert variable.ndim == 2


def test_cmip6_table_id_without_cmip6_cmor_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the CMIP6 CMOR tables no daily variable is taken as CFday-only."""
    import types  # noqa: PLC0415

    import climateeval._variable  # noqa: PLC0415

    monkeypatch.setattr(
        climateeval._variable,
        "cmor_table",
        types.SimpleNamespace(CMOR_TABLES={}),
    )
    # With the tables, daily ps is CFday (see test_cmip6_table_id)
    assert Variable("ps", "ps", "day").cmip6_table_id == "day"
