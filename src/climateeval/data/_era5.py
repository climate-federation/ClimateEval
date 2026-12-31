"""Provide ERA5 data."""

from __future__ import annotations

import os
import tempfile
from abc import abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import cdsapi
import dask.array as da
import iris
import numpy as np
from esmvalcore.cmor._fixes.native6.era5 import (
    fix_accumulated_units,
    fix_hourly_time_coordinate,
)
from esmvalcore.cmor.fix import fix_data, fix_metadata
from esmvalcore.preprocessor import (
    clip_timerange,
    daily_statistics,
    regrid,
    regrid_time,
)
from iris.coords import CellMethod
from iris.cube import CubeList
from loguru import logger

from climateeval._config import setup_esmvaltool_config_and_logging
from climateeval._utils import load_cubes
from climateeval.data._base import DataSource
from climateeval.data._utils import DataSourceInformation

if TYPE_CHECKING:
    from collections.abc import Sequence

    from iris.cube import Cube

    from climateeval import Variable

ALL_DAYS = [f"{d:02d}" for d in range(1, 32)]
ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
ALL_TIMES = [f"{h:02d}:00" for h in range(24)]
PRESSURE_LEVELS = [
    "1",
    "2",
    "3",
    "5",
    "7",
    "10",
    "20",
    "30",
    "50",
    "70",
    "100",
    "125",
    "150",
    "175",
    "200",
    "225",
    "250",
    "300",
    "350",
    "400",
    "450",
    "500",
    "550",
    "600",
    "650",
    "700",
    "750",
    "775",
    "800",
    "825",
    "850",
    "875",
    "900",
    "925",
    "950",
    "975",
    "1000",
]

VARIABLE_MAPPING: dict[str, str] = {
    "clivi": "total_column_cloud_ice_water",
    "clt": "total_cloud_cover",
    "evspsbl": "evaporation",
    "hus": "specific_humidity",
    "lwp": "total_column_cloud_liquid_water",
    "pr": "total_precipitation",
    "prw": "total_column_water_vapour",
    "ps": "surface_pressure",
    "psl": "mean_sea_level_pressure",
    "rlut": "top_net_thermal_radiation",
    "rlutcs": "top_net_thermal_radiation_clear_sky",
    "rsdt": "toa_incident_solar_radiation",
    "rsut": "top_net_solar_radiation",
    "rsutcs": "top_net_solar_radiation_clear_sky",
    "ta": "temperature",
    "tas": "2m_temperature",
    "ts": "skin_temperature",
    "ua": "u_component_of_wind",
    "va": "v_component_of_wind",
    "zg": "geopotential",
}
"""Map CMOR variable names to CDS names of the corresponding ERA5 variables.

Note
----
The CDS serves some variables in non-CMOR units; these are converted by the
ESMValTool ``native6`` ERA5 fixes applied in :meth:`ERA5.format`. In
particular, ERA5 ``geopotential`` (m2 s-2) is divided by the standard gravity
to give the geopotential height ``zg`` (m), and ``skin_temperature`` provides
the surface temperature ``ts`` (which is distinct from the near-surface air
temperature ``tas``).

ERA5 provides the *net* (downward) shortwave radiation at the top of the
atmosphere, whereas CMOR ``rsut`` is the *upward* flux. ``rsut`` and ``rsutcs``
are therefore derived as incident minus net (see :data:`DERIVED_FROM_EXTRA`
and :meth:`ERA5._derive_outgoing_shortwave`); ``rlut`` and ``rlutcs`` only need
a sign change (``top_net_thermal_radiation`` is downward, i.e. negative).

"""

DERIVED_FROM_EXTRA: dict[str, str] = {
    "rsut": "toa_incident_solar_radiation",
    "rsutcs": "toa_incident_solar_radiation",
}
"""Map derived variables to the extra CDS variable needed to derive them.

The extra variable is requested together with the one in
:data:`VARIABLE_MAPPING` (``rsut = rsdt - net``, with ``rsdt`` being ERA5
``toa_incident_solar_radiation`` and ``net`` the top net (clear-sky) solar
radiation).

"""

_RAW_SHORT_NAMES: dict[str, str] = {
    "toa_incident_solar_radiation": "tisr",
    "top_net_solar_radiation": "tsr",
    "top_net_solar_radiation_clear_sky": "tsrc",
}
"""Map CDS names to the short names used as variable names in the CDS files."""

_ACCUMULATED_TOA_FLUXES = ("rlut", "rlutcs", "rsut", "rsutcs")
"""Variables whose raw ERA5 fields are accumulations (J m-2).

The ``native6`` fixes convert the accumulations of other fluxes (e.g. ``rsdt``)
to W m-2 but not those of ``rlut`` and ``rlutcs``; for the derived ``rsut`` and
``rsutcs`` there is no ``native6`` fix at all.

"""

DAILY_SOURCE_VARIABLES: dict[str, str] = {
    "tasmax": "tas",
    "tasmin": "tas",
}
"""Map daily variables to the hourly ERA5 variable they are aggregated from.

Daily variables that are not listed here are aggregated from the hourly ERA5
field of the same name (see :data:`VARIABLE_MAPPING`).

"""

DAILY_OPERATORS: dict[str, str] = {
    "tasmax": "max",
    "tasmin": "min",
}
"""Map daily variables to the operator used to aggregate the hourly data.

Daily variables that are not listed here are aggregated with the daily
``mean``. Note that the ESMValTool ``native6`` fixes convert accumulated ERA5
fields (e.g. total precipitation) to fluxes *before* the aggregation, so their
daily mean is the daily accumulation divided by the length of the day, i.e. the
daily precipitation rate in kg m-2 s-1.

"""

DAILY_POOL_FILES: dict[str, str] = {
    "pr": "sf/fc/1D/228/E5sf12_1D_{year}-{month:02d}_228.grb",
}
"""Files with daily data in the ERA5 pool of DKRZ, relative to its root.

The daily precipitation is the sum of the 24 hourly accumulations that end
between 01:00 of the day and 00:00 of the next one (in m), i.e. exactly the
precipitation of that day.

"""

_DEFAULT_POOL_DIR = "/pool/data/ERA5/E5"
_POOL_TARGET_GRID = "0.25x0.25"  # resolution of the data of the CDS
_SECONDS_PER_DAY = 86400.0
_WATER_DENSITY = 1000.0

_CELL_METHODS: dict[str, str] = {
    "mean": "mean",
    "max": "maximum",
    "min": "minimum",
}
"""Map the daily operators to the CF cell method they produce."""


class ERA5(DataSource):
    """Manage ERA5 data."""

    _information = DataSourceInformation(
        name="ERA5",
        category="reanalysis",
        institute="ECMWF",
        references=(
            "https://doi.org/10.24381/cds.f17050d7",
            "https://doi.org/10.24381/cds.6860a573",
            "https://doi.org/10.24381/cds.adbb2d47",
        ),
    )

    def download(self, variable: Variable, data_root_dir: Path | str) -> list[Path]:
        """Download data.

        Note
        ----
        This requires a valid API key in ``~/.cdsapirc``. See section "Setup
        the CDS Api key" at https://cds.climate.copernicus.eu/how-to-api for
        details.

        """
        data_root_dir = Path(data_root_dir)

        if variable.var_name not in VARIABLE_MAPPING:
            msg = f"Variable '{variable.var_name}' is not supported for ERA5"
            raise NotImplementedError(msg)

        if variable.ndim not in (3, 4):
            msg = (
                f"{variable.ndim}D data (variable '{variable.var_name}') is not "
                f"supported for ERA5"
            )
            raise ValueError(msg)

        # Raw downloaded data will be stored in temporary directory. Our "raw"
        # data will be the formatted data by ESMValTool.
        tmp_dir = Path(tempfile.TemporaryDirectory().name)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_target = tmp_dir / f"raw_{self.id}_{variable.var_name}.nc"

        # Download data
        dataset, request = self._get_cds_client_retrieve_kwargs(variable)
        request["variable"] = [VARIABLE_MAPPING[variable.var_name]]
        if variable.var_name in DERIVED_FROM_EXTRA:
            request["variable"].append(DERIVED_FROM_EXTRA[variable.var_name])
        request["data_format"] = "netcdf"
        request["download_format"] = "unarchived"
        cdsapi.Client().retrieve(dataset, request).download(tmp_target)

        # Reformat data with ESMValTool and save
        target = self.format(
            tmp_target,
            variable,
            data_root_dir=data_root_dir,
        )

        return [target]

    def format(
        self,
        input_file: Path | str,
        variable: Variable,
        *,
        data_root_dir: Path | str,
    ) -> Path:
        """Format ERA5 data."""
        data_root_dir = Path(data_root_dir)

        era5_facets = self._get_esmvaltool_facets(variable)
        cubes = load_cubes(input_file)
        if variable.var_name in DERIVED_FROM_EXTRA:
            cubes = CubeList([self._derive_outgoing_shortwave(cubes, variable)])
        if variable.var_name in _ACCUMULATED_TOA_FLUXES:
            for raw_cube in cubes:
                self._convert_accumulation_to_flux(raw_cube, era5_facets)
        with setup_esmvaltool_config_and_logging():
            cube = fix_metadata(cubes, **era5_facets)[0]
            cube = fix_data(cube, **era5_facets)
        if cube.coords("expver"):
            cube.remove_coord("expver")

        data_dir = self._get_data_dir(data_root_dir, variable)
        data_dir.mkdir(parents=True, exist_ok=True)
        target = data_dir / self._get_output_filename(cube, **era5_facets)
        iris.save(cube, target)

        return target

    @staticmethod
    def _convert_accumulation_to_flux(cube: Cube, facets: dict[str, Any]) -> None:
        """Convert an accumulation (J m-2) to a flux (W m-2), in place.

        Does nothing if the cube is not an accumulation any more (e.g. if a
        future ESMValCore version already fixes it), so it is safe to apply
        twice.
        """
        if not cube.units.is_convertible("J m-2"):
            return
        fix_hourly_time_coordinate(cube, facets["frequency"])
        fix_accumulated_units(cube, facets["frequency"])
        cube.convert_units("W m-2")

    @staticmethod
    def _derive_outgoing_shortwave(cubes: CubeList, variable: Variable) -> Cube:
        """Derive the upward shortwave flux at the top of the atmosphere.

        ERA5 provides the incident flux (``tisr``) and the net downward flux
        (``tsr`` or, for clear sky, ``tsrc``); the reflected (outgoing) flux,
        CMOR ``rsut`` or ``rsutcs``, is their difference. The result still is
        an accumulation (like the input), with ``positive: up``.
        """
        net_name = _RAW_SHORT_NAMES[VARIABLE_MAPPING[variable.var_name]]
        incident_name = _RAW_SHORT_NAMES[DERIVED_FROM_EXTRA[variable.var_name]]
        raw = {cube.var_name: cube for cube in cubes}
        missing = [n for n in (net_name, incident_name) if n not in raw]
        if missing:
            msg = (
                f"Cannot derive '{variable.var_name}' from ERA5: raw data "
                f"is missing variable(s) {missing} (found {sorted(raw)})"
            )
            raise ValueError(msg)

        net = raw[net_name]
        incident = raw[incident_name]
        incident_data = incident.core_data()
        net_data = net.core_data()
        if incident.units != net.units:
            net = net.copy()
            net.convert_units(incident.units)
            net_data = net.core_data()
        outgoing = incident.copy(incident_data - net_data)
        outgoing.var_name = variable.var_name
        outgoing.standard_name = None
        outgoing.long_name = variable.long_name
        outgoing.attributes = {}
        outgoing.attributes["positive"] = "up"
        return outgoing

    @abstractmethod
    def _get_cds_client_retrieve_kwargs(
        self,
        variable: Variable,
    ) -> tuple[str, dict[str, Any]]:
        """Get arguments for :meth:`cds.Client.retrieve`."""

    @abstractmethod
    def _get_esmvaltool_facets(self, variable: Variable) -> dict[str, Any]:
        """Get ESMValTool facets."""


class ERA5Monthly(ERA5):
    """Manage monthly ERA5 data."""

    def _get_cds_client_retrieve_kwargs(
        self,
        variable: Variable,
    ) -> tuple[str, dict[str, Any]]:
        """Get arguments for :meth:`cds.Client.retrieve`."""
        request: dict[str, Any] = {
            "product_type": "monthly_averaged_reanalysis",
            "year": [str(y) for y in range(1979, 2027)],
            "month": ALL_MONTHS,
            "time": ["00:00"],
        }

        if variable.ndim == 3:  # noqa: PLR2004
            dataset = "reanalysis-era5-single-levels-monthly-means"
        else:
            dataset = "reanalysis-era5-pressure-levels-monthly-means"
            request["pressure_level"] = PRESSURE_LEVELS

        return (dataset, request)

    def _get_esmvaltool_facets(self, variable: Variable) -> dict[str, Any]:
        """Get ESMValTool facets."""
        return {
            "short_name": variable.var_name,
            "project": "native6",
            "dataset": "ERA5",
            "mip": "Amon",  # so far, all supported variables are atmospheric
            "frequency": "mon",
        }


class ERA5Hourly(ERA5):
    """Manage hourly ERA5 data."""

    def _get_cds_client_retrieve_kwargs(
        self,
        variable: Variable,
    ) -> tuple[str, dict[str, Any]]:
        """Get arguments for :meth:`cds.Client.retrieve`."""
        request: dict[str, Any] = {
            "product_type": "reanalysis",
            "year": [str(y) for y in range(2000, 2001)],
            "month": ALL_MONTHS,
            "day": ALL_DAYS,
            "time": ALL_TIMES,
        }

        if variable.ndim == 3:  # noqa: PLR2004
            dataset = "reanalysis-era5-single-levels"
        else:
            dataset = "reanalysis-era5-pressure-levels"
            request["pressure_level"] = PRESSURE_LEVELS

        return (dataset, request)

    def _get_esmvaltool_facets(self, variable: Variable) -> dict[str, Any]:
        """Get ESMValTool facets."""
        return {
            "short_name": variable.var_name,
            "project": "native6",
            "dataset": "ERA5",
            "mip": "3hr",  # so far, all supported variables are atmospheric
            "frequency": "1hr",
        }


class ERA5Daily(ERA5):
    """Manage daily ERA5 data.

    Daily data are aggregated from the hourly ERA5 reanalysis: the hourly
    fields are downloaded one year at a time over the variable's
    :attr:`~climateeval.Variable.timerange`, CMORized with the ESMValTool
    ``native6`` hourly fixes, and then reduced to daily statistics with
    ESMValCore's :func:`~esmvalcore.preprocessor.daily_statistics` (see
    :data:`DAILY_OPERATORS`). This provides the daily temperature extremes
    ``tasmax``/``tasmin``, which the CDS does not serve as part of the hourly
    or monthly reanalysis.

    Note
    ----
    Hourly ERA5 is large, so - unlike for :class:`ERA5Monthly` and
    :class:`ERA5Hourly` - the variable's ``timerange`` must be set explicitly
    (e.g. ``timerange="1990/2014"``); it defines the years that are requested
    from the CDS.

    The ESMValTool ``native6`` fixes shift the time stamps of accumulated ERA5
    fields (e.g. ``pr``) back by 30 minutes so that they label the middle of
    the accumulation interval. Their last day therefore misses the step that
    the following year contributes and is aggregated from 23 instead of 24
    hourly steps; request one additional year if that endpoint matters.

    On DKRZ Levante, the daily precipitation is read from the ERA5 pool instead
    of the CDS (see :data:`DAILY_POOL_FILES`), which is much faster and includes
    the last day completely. Use the environment variable
    ``CLIMATEEVAL_ERA5_POOL_DIR`` to set another location of the pool, or set it
    to an empty string to always use the CDS.

    """

    def download(self, variable: Variable, data_root_dir: Path | str) -> list[Path]:
        """Download data.

        One request is sent to the CDS per year of the variable's timerange;
        the downloaded hourly data are aggregated to daily data by
        :meth:`format`.

        Note
        ----
        This requires a valid API key in ``~/.cdsapirc``. See section "Setup
        the CDS Api key" at https://cds.climate.copernicus.eu/how-to-api for
        details.

        """
        data_root_dir = Path(data_root_dir)

        source_var_name = self._get_source_var_name(variable)
        if (
            source_var_name not in VARIABLE_MAPPING
            or variable.var_name in DERIVED_FROM_EXTRA
        ):
            msg = f"Variable '{variable.var_name}' is not supported for daily ERA5"
            raise NotImplementedError(msg)

        pool_files = self._get_pool_files(variable)
        if pool_files:
            logger.debug(f"Reading {variable} of {self.id} from the ERA5 pool")
            return [
                self._format_pool_files(files, variable, data_root_dir=data_root_dir)
                for files in pool_files
            ]

        # Raw downloaded data will be stored in temporary directory. Our "raw"
        # data will be the formatted data by ESMValTool.
        tmp_dir = Path(tempfile.TemporaryDirectory().name)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        # Download data (one request per year)
        (dataset, request) = self._get_cds_client_retrieve_kwargs(variable)
        years = request.pop("year")
        request["variable"] = [VARIABLE_MAPPING[source_var_name]]
        request["data_format"] = "netcdf"
        request["download_format"] = "unarchived"

        client = cdsapi.Client()
        tmp_targets: list[Path] = []
        for year in years:
            tmp_target = tmp_dir / f"raw_{self.id}_{variable.var_name}_{year}.nc"
            client.retrieve(dataset, {**request, "year": [year]}).download(tmp_target)
            tmp_targets.append(tmp_target)

        # Aggregate to daily data, reformat with ESMValTool and save
        target = self.format(tmp_targets, variable, data_root_dir=data_root_dir)

        return [target]

    def format(
        self,
        input_file: Path | str | Sequence[Path | str],
        variable: Variable,
        *,
        data_root_dir: Path | str,
    ) -> Path:
        """Aggregate hourly ERA5 data to daily data and format it.

        Parameters
        ----------
        input_file:
            Raw hourly ERA5 file, or the raw hourly files of all requested
            years (they are concatenated before the aggregation so that no
            day is split across two files).
        variable:
            Daily variable to produce.
        data_root_dir:
            Root directory the formatted file is written to.

        Returns
        -------
        :
            Path of the formatted daily file.

        """
        data_root_dir = Path(data_root_dir)

        # The hourly data is CMORized with the hourly ESMValTool fixes; these
        # cannot be applied to the aggregated data, because ESMValCore does not
        # implement the unit fix of accumulated ERA5 fields for daily data (it
        # has already been applied to the hourly data here).
        hourly_facets = self._get_hourly_esmvaltool_facets(variable)
        cubes = load_cubes(self._as_uris(input_file))
        with setup_esmvaltool_config_and_logging():
            cube = fix_metadata(cubes, **hourly_facets)[0]
            cube = fix_data(cube, **hourly_facets)
            if cube.coords("expver"):
                cube.remove_coord("expver")
            operator = DAILY_OPERATORS.get(variable.var_name, "mean")
            cube = daily_statistics(cube, operator)

            # Drop the partial day the 30 minute shift of accumulated fields
            # adds in front of the requested timerange
            cube = clip_timerange(cube, variable.timerange)

        self._set_daily_metadata(cube, variable, operator)

        era5_facets = self._get_esmvaltool_facets(variable)
        data_dir = self._get_data_dir(data_root_dir, variable)
        data_dir.mkdir(parents=True, exist_ok=True)
        target = data_dir / self._get_output_filename(cube, **era5_facets)
        iris.save(cube, target)

        return target

    def _get_cds_client_retrieve_kwargs(
        self,
        variable: Variable,
    ) -> tuple[str, dict[str, Any]]:
        """Get arguments for :meth:`cds.Client.retrieve`.

        The returned ``year`` entry lists all years of the variable's
        timerange; :meth:`download` sends one request per year.

        """
        if variable.ndim != 3:  # noqa: PLR2004
            msg = (
                f"{variable.ndim}D data (variable '{variable.var_name}') is not "
                f"supported for daily ERA5"
            )
            raise ValueError(msg)

        request: dict[str, Any] = {
            "product_type": "reanalysis",
            "year": [str(y) for y in self._get_years(variable)],
            "month": ALL_MONTHS,
            "day": ALL_DAYS,
            "time": ALL_TIMES,
        }

        return ("reanalysis-era5-single-levels", request)

    def _get_esmvaltool_facets(self, variable: Variable) -> dict[str, Any]:
        """Get ESMValTool facets of the aggregated daily data."""
        return {
            "short_name": variable.var_name,
            "project": "native6",
            "dataset": "ERA5",
            "mip": "day",  # so far, all supported variables are atmospheric
            "frequency": "day",
        }

    def _get_hourly_esmvaltool_facets(self, variable: Variable) -> dict[str, Any]:
        """Get ESMValTool facets of the raw hourly data."""
        return {
            "short_name": self._get_source_var_name(variable),
            "project": "native6",
            "dataset": "ERA5",
            "mip": "3hr",  # so far, all supported variables are atmospheric
            "frequency": "1hr",
        }

    @staticmethod
    def _as_uris(input_file: Path | str | Sequence[Path | str]) -> list[str]:
        """Get a list of URIs from one or more input files."""
        if isinstance(input_file, (Path, str)):
            input_file = [input_file]
        return [str(f) for f in input_file]

    @staticmethod
    def _get_source_var_name(variable: Variable) -> str:
        """Get the hourly ERA5 variable a daily variable is aggregated from."""
        return DAILY_SOURCE_VARIABLES.get(variable.var_name, variable.var_name)

    @staticmethod
    def _get_years(variable: Variable) -> list[int]:
        """Get the years of a variable's timerange."""
        start_end = variable.timerange.split("/")
        expected_n_bounds = 2
        if len(start_end) != expected_n_bounds or not all(
            s[:4].isdigit() for s in start_end
        ):
            msg = (
                f"Daily ERA5 data is aggregated from the hourly reanalysis, which "
                f"is downloaded one year at a time, so {variable} needs an "
                f"explicit timerange of the form '<start>/<end>' (e.g. "
                f"'1990/2014' or '19900101/20141231'), got '{variable.timerange}'"
            )
            raise ValueError(msg)

        (start_year, end_year) = (int(s[:4]) for s in start_end)
        if end_year < start_year:
            msg = (
                f"Start year must not be later than end year, got timerange "
                f"'{variable.timerange}' for {variable}"
            )
            raise ValueError(msg)

        return list(range(start_year, end_year + 1))

    def _get_pool_files(self, variable: Variable) -> list[list[Path]]:
        """Get the pool files of each year (empty if one of them is missing)."""
        pool_dir = os.environ.get("CLIMATEEVAL_ERA5_POOL_DIR", _DEFAULT_POOL_DIR)
        if not pool_dir or variable.var_name not in DAILY_POOL_FILES:
            return []
        pattern = DAILY_POOL_FILES[variable.var_name]
        files = [
            [Path(pool_dir) / pattern.format(year=year, month=m) for m in range(1, 13)]
            for year in self._get_years(variable)
        ]
        missing = [
            path for year_files in files for path in year_files if not path.is_file()
        ]
        if missing:
            logger.debug(
                f"{len(missing)} file(s) of {self.id} are not in the ERA5 pool "
                f"(e.g. {missing[0]})",
            )
            return []
        return files

    def _format_pool_files(
        self,
        files: list[Path],
        variable: Variable,
        *,
        data_root_dir: Path,
    ) -> Path:
        """Format the daily accumulations of one year.

        The pool contains the original reduced Gaussian grid, which is
        interpolated to the regular 0.25 degree grid of the CDS.
        """
        cubes = load_cubes([str(path) for path in files])
        for cube in cubes:
            cube.attributes = {}
        cube = cubes.concatenate_cube()
        for coord in ("forecast_period", "originating_centre"):
            if cube.coords(coord):
                cube.remove_coord(coord)
        with setup_esmvaltool_config_and_logging():
            cube = regrid(cube, _POOL_TARGET_GRID, "linear", cache_weights=True)
            # The outermost latitudes are closer to the poles than any point of
            # the Gaussian grid; use the values of the neighbouring latitudes
            data = cube.core_data()
            data = da.concatenate(
                [data[:, 1:2], data[:, 1:-1], data[:, -2:-1]],
                axis=1,
            )
            # m per day -> kg m-2 s-1
            data = data * (_WATER_DENSITY / _SECONDS_PER_DAY)
            cube.data = data.astype(np.float32)
            cube.units = "kg m-2 s-1"
            # The time stamps of the pool are at 12:30
            cube = regrid_time(cube, "day")
        self._set_daily_metadata(cube, variable, "mean")

        data_dir = self._get_data_dir(data_root_dir, variable)
        data_dir.mkdir(parents=True, exist_ok=True)
        facets = self._get_esmvaltool_facets(variable)
        target = data_dir / self._get_output_filename(cube, **facets)
        iris.save(cube, target)

        return target

    @staticmethod
    def _set_daily_metadata(cube: Cube, variable: Variable, operator: str) -> None:
        """Set the metadata of the aggregated daily variable.

        Aggregating does not change the units, which have already been
        CMORized by the hourly ESMValTool fixes, so only the variable names and
        the cell method need to be updated here.
        """
        cube.standard_name = variable.standard_name or None
        cube.long_name = variable.long_name
        cube.var_name = variable.var_name
        cube.cell_methods = (CellMethod(_CELL_METHODS[operator], coords="time"),)
