"""Provide physical-consistency diagnostics of a single experiment.

Global conservation checks of an unforced control run (energy balance and
drift, water and atmospheric-energy budget closure) and the thermodynamic
covariances a physically plausible atmosphere has to reproduce (clear-sky
longwave feedback, tropical precipitation-buoyancy relationship,
Clausius-Clapeyron scaling of the water vapour path).

All of them reduce one experiment to a few scalars, so they are built on
:class:`~climateeval.diags.complex._scalar.ScalarExperimentDiagnostic`.

"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
from esmvalcore.preprocessor import (
    anomalies,
    extract_levels,
    extract_region,
    regrid,
)
from iris.util import reverse
from loguru import logger

from climateeval import Variable
from climateeval._config import setup_esmvaltool_config_and_logging
from climateeval.data import (
    GPCP,
    CMIP6HistoricalR1I1P1F1,
    CMIP6PiControlR1I1P1F1,
    ERA5Monthly,
)
from climateeval.diags import _physics
from climateeval.diags.complex._scalar import (
    ScalarExperimentDiagnostic,
    as_float_array,
    calendar_years_and_months,
)

if TYPE_CHECKING:
    from iris.cube import Cube

    from climateeval.data import ComplexDataSource, DataSource

_MIN_COLUMN_LEVELS = 2
"""Fewest common pressure levels a column integral needs."""

_LEVEL_TOLERANCE = 1.0e-6
"""Relative difference below which two pressure levels are the same level.

Some models write their levels with a rounding error (e.g. 100000.00000001 Pa).
"""


class _BuoyancyData(NamedTuple):
    """Monthly data of a model or of the observations in the tropical band."""

    pr: Cube
    ta: Cube
    hus: Cube


def _select_times(cube: Cube, selection: np.ndarray) -> Cube:
    """Select time steps of a cube whose first dimension is time."""
    if selection.size == cube.shape[0]:
        return cube
    return cube[selection]


def _align_months(*cubes: Cube) -> tuple[Cube, ...]:
    """Select the calendar months that all cubes cover.

    Raises
    ------
    ValueError
        If the cubes do not share any month.

    """
    keys = []
    for cube in cubes:
        years, months = calendar_years_and_months(cube)
        keys.append(years * 12 + months)
    common = functools.reduce(np.intersect1d, keys)
    if not common.size:
        msg = "the data sets have no month in common"
        raise ValueError(msg)
    return tuple(
        _select_times(cube, np.flatnonzero(np.isin(key, common)))
        for cube, key in zip(cubes, keys, strict=True)
    )


def _on_levels(cube: Cube, levels: list[float]) -> Cube:
    """Get a cube on the given pressure levels, from the bottom to the top.

    ESMValCore's vertical interpolation returns only missing values if the
    levels are given in the opposite direction, and for levels that lie outside
    the data merely by a rounding error. The latter are replaced by the
    corresponding level of the data.
    """
    points = cube.coord("air_pressure").points.astype(float)
    starts_at_bottom = bool(points[0] > points[-1])
    snapped = []
    for level in sorted(levels, reverse=starts_at_bottom):
        nearest = float(points[np.abs(points - level).argmin()])
        same = np.isclose(nearest, level, rtol=_LEVEL_TOLERANCE, atol=0.0)
        snapped.append(nearest if same else level)
    with setup_esmvaltool_config_and_logging():
        cube = extract_levels(cube, snapped, "linear")
    return cube if starts_at_bottom else reverse(cube, "air_pressure")


class EnergyBalance(ScalarExperimentDiagnostic):
    """Manage energy-balance diagnostics of a control run.

    An unforced control run must conserve energy: the global annual-mean TOA
    net downward flux ``N = rsdt - rsut - rlut`` has to be close to zero and
    free of secular drift, otherwise the run is still equilibrating and any
    forced response computed against it is biased. Both statistics are
    evaluated over the last ``evaluation_years`` years of the control - a
    proxy for the segment a historical run branches from (the actual branch
    point varies between models) - so a model still equilibrating early in
    its control is not penalised. Well-behaved CMIP6 controls have a mean of
    order 0.1 W m-2 and a drift well below 0.1 W m-2 per decade.

    Additional keyword arguments
    ----------------------------
    evaluation_years: int (default: 100)
        Number of final control years the two statistics are computed over. A
        shorter control is used whole, with a warning; the number of years
        actually used is reported as ``toa_net_n_years``.
    running_mean_years: int (default: 10)
        Length of the running mean whose least-squares slope defines the
        drift. The drift is reported per decade regardless of this length.

    """

    _required_data_keys = ("picontrol",)

    _default_evaluation_years: ClassVar[int] = 100
    _default_running_mean_years: ClassVar[int] = 10

    _input_variables: ClassVar[tuple[Variable, ...]] = (
        Variable("rsdt", "rsdt", "mon"),
        Variable("rsut", "rsut", "mon"),
        Variable("rlut", "rlut", "mon"),
    )

    _toa_net_mean: ClassVar[Variable] = Variable("toa_net_mean", "toa_net_mean", "fx")
    _toa_net_drift: ClassVar[Variable] = Variable(
        "toa_net_drift",
        "toa_net_drift",
        "fx",
    )
    _toa_net_n_years: ClassVar[Variable] = Variable(
        "toa_net_n_years",
        "toa_net_n_years",
        "fx",
    )
    _output_variables: ClassVar[tuple[Variable, ...]] = (
        _toa_net_mean,
        _toa_net_drift,
        _toa_net_n_years,
    )

    _other_data_generator = CMIP6PiControlR1I1P1F1
    _other_data_exp = "piControl"

    def __init__(self, name: str, **kwargs: Any) -> None:
        """Initialize class instance."""
        super().__init__(name, **kwargs)
        self._evaluation_years: int = int(
            self._kwargs.get("evaluation_years", self._default_evaluation_years),
        )
        self._running_mean_years: int = int(
            self._kwargs.get("running_mean_years", self._default_running_mean_years),
        )

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        """Calculate diagnostic raw output."""
        toa_net = self._toa_net_global_annual_mean(
            complex_data_source.data["picontrol"],
        )
        if toa_net.size < self._evaluation_years:
            logger.warning(
                f"Diagnostic '{self.name}': the control run has {toa_net.size} "
                f"years, fewer than the {self._evaluation_years} evaluation "
                f"years; using the whole record (reduced power to detect slow "
                f"drifts)",
            )
        else:
            toa_net = toa_net[-self._evaluation_years :]
        drift = _physics.running_mean_drift(toa_net, self._running_mean_years)
        return self._scalar_cubes(
            {
                self._toa_net_mean: float(toa_net.mean()),
                self._toa_net_drift: drift,
                self._toa_net_n_years: float(toa_net.size),
            },
        )


class BudgetClosure(ScalarExperimentDiagnostic):
    """Manage water- and energy-budget closure diagnostics of a control run.

    Two global multidecadal-mean closure residuals of an unforced control
    run:

    - the water budget, ``|<P> - <E>|`` with ``E = hfls / L_v``, which
      vanishes in a steady state (reported in mm day-1);
    - the atmospheric energy budget,
      ``|<Q_rad> - (<L_v P> + <SHF>)|`` with ``Q_rad`` the net radiative
      cooling of the atmospheric column, i.e. the surface net radiation minus
      the TOA net flux (reported in W m-2).

    Both are of order 0.01 mm day-1 and 1 W m-2 in a well-closed model.
    """

    _required_data_keys = ("picontrol",)

    _input_variables: ClassVar[tuple[Variable, ...]] = (
        Variable("pr", "pr", "mon"),
        Variable("hfls", "hfls", "mon"),
        Variable("hfss", "hfss", "mon"),
        Variable("rsdt", "rsdt", "mon"),
        Variable("rsut", "rsut", "mon"),
        Variable("rlut", "rlut", "mon"),
        Variable("rsds", "rsds", "mon"),
        Variable("rsus", "rsus", "mon"),
        Variable("rlds", "rlds", "mon"),
        Variable("rlus", "rlus", "mon"),
    )

    _water_budget_residual: ClassVar[Variable] = Variable(
        "water_budget_residual",
        "water_budget_residual",
        "fx",
    )
    _atmospheric_energy_residual: ClassVar[Variable] = Variable(
        "atmospheric_energy_residual",
        "atmospheric_energy_residual",
        "fx",
    )
    _output_variables: ClassVar[tuple[Variable, ...]] = (
        _water_budget_residual,
        _atmospheric_energy_residual,
    )

    _other_data_generator = CMIP6PiControlR1I1P1F1
    _other_data_exp = "piControl"

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        """Calculate diagnostic raw output."""
        data = complex_data_source.data["picontrol"]
        means = {
            variable.var_name: float(self._global_annual_mean(data, variable).mean())
            for variable in self._input_variables
        }
        toa_net = means["rsdt"] - means["rsut"] - means["rlut"]
        surface_net_radiation = (
            means["rsds"] - means["rsus"] + means["rlds"] - means["rlus"]
        )
        return self._scalar_cubes(
            {
                self._water_budget_residual: _physics.water_budget_residual(
                    means["pr"],
                    means["hfls"],
                ),
                self._atmospheric_energy_residual: (
                    _physics.atmospheric_energy_residual(
                        means["pr"],
                        toa_net,
                        surface_net_radiation,
                        means["hfss"],
                    )
                ),
            },
        )


class ClausiusClapeyronScaling(ScalarExperimentDiagnostic):
    """Manage Clausius-Clapeyron scaling diagnostics of a control run.

    Regression of the fractional global annual-mean water vapour path
    anomaly (per cent) on the global annual-mean surface air temperature
    anomaly (K). At roughly fixed relative humidity, Clausius-Clapeyron gives
    about 7 per cent K-1 (Held & Soden 2006); the interannual variability of
    a control run is enough to estimate it.
    """

    _required_data_keys = ("picontrol",)

    _input_variables: ClassVar[tuple[Variable, ...]] = (
        Variable("prw", "prw", "mon"),
        Variable("tas", "tas", "mon"),
    )

    _scaling: ClassVar[Variable] = Variable(
        "clausius_clapeyron_scaling",
        "clausius_clapeyron_scaling",
        "fx",
    )
    _output_variables: ClassVar[tuple[Variable, ...]] = (_scaling,)

    _other_data_generator = CMIP6PiControlR1I1P1F1
    _other_data_exp = "piControl"

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        """Calculate diagnostic raw output."""
        data = complex_data_source.data["picontrol"]
        water_vapour_path = self._global_annual_mean(data, self._input_variables[0])
        temperature = self._global_annual_mean(data, self._input_variables[1])
        n_years = min(water_vapour_path.size, temperature.size)
        return self._scalar_cubes(
            {
                self._scaling: _physics.clausius_clapeyron_scaling(
                    water_vapour_path[:n_years],
                    temperature[:n_years],
                ),
            },
        )


class ClearSkyLongwaveFeedback(ScalarExperimentDiagnostic):
    """Manage clear-sky longwave feedback diagnostics.

    Clear-sky outgoing longwave radiation is tightly and quasi-linearly tied
    to surface temperature (Koll & Cronin 2018); CERES gives an area-mean
    local slope of about 2.2 W m-2 K-1. Here the slope of deseasonalised
    monthly ``rlutcs`` on ``ts`` is computed at every grid point and averaged
    with cosine-latitude weights. Monthly anomalies rather than annual means
    are used so the seasonal covariance that carries most of the signal is
    retained.
    """

    _required_data_keys = ("historical",)

    _input_variables: ClassVar[tuple[Variable, ...]] = (
        Variable("rlutcs", "rlutcs", "mon"),
        Variable("ts", "ts", "mon"),
    )

    _feedback: ClassVar[Variable] = Variable(
        "clear_sky_lw_feedback",
        "clear_sky_lw_feedback",
        "fx",
    )
    _output_variables: ClassVar[tuple[Variable, ...]] = (_feedback,)

    _other_data_generator = CMIP6HistoricalR1I1P1F1
    _other_data_exp = "historical"

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        """Calculate diagnostic raw output."""
        data = complex_data_source.data["historical"]
        rlutcs = self._prepared_cube(data, self._input_variables[0])
        surface_temperature = self._prepared_cube(data, self._input_variables[1])
        with setup_esmvaltool_config_and_logging():
            rlutcs = anomalies(rlutcs, period="month")
            surface_temperature = anomalies(surface_temperature, period="month")
        n_time = min(rlutcs.shape[0], surface_temperature.shape[0])
        slopes = _physics.gridpoint_regression_slope(
            as_float_array(rlutcs.data[:n_time]),
            as_float_array(surface_temperature.data[:n_time]),
        )
        feedback = _physics.area_weighted_mean(
            slopes,
            rlutcs.coord("latitude").points.astype(float),
        )
        return self._scalar_cubes({self._feedback: feedback})


class PrecipitationBuoyancy(ScalarExperimentDiagnostic):
    """Manage tropical precipitation-buoyancy diagnostics.

    Convective coupling: tropical precipitation increases with column
    instability, so precipitation anomalies covary with anomalies of the
    column-integrated moist static energy (Neelin-type precipitation-buoyancy
    relations). The diagnostic regresses monthly precipitation anomalies
    (mm day-1) on anomalies of the mass-weighted column integral of
    ``h = c_p ta + g zg + L_v hus`` (MJ m-2) over the tropical band, pooling
    time and space.

    The reference is the same statistic computed from GPCP precipitation and
    ERA5 temperature and humidity. It is emitted as
    ``precip_buoyancy_slope_obs`` when those data can be obtained. Both slopes
    are calculated in exactly the same way:

    - over the calendar months that the model, GPCP and ERA5 share within
      ``observation_timerange``;
    - over the pressure levels both sides have data on. The monthly data of a
      model usually carry fewer levels than ERA5 (``plev19`` for CMIP6 Amon
      output), so the reference is calculated anew for each model;
    - with the hydrostatic height of each side's own temperature and humidity
      profiles (:func:`~climateeval.diags._physics.hydrostatic_height`),
      because ERA5 is served without geopotential height. The height of the
      lowest level is missing; it is the same for all levels of a column and
      its climatology drops out of the anomalies.

    Additional keyword arguments
    ----------------------------
    latitude_band: tuple[float, float] (default: (-20.0, 20.0))
        Tropical band the regression is pooled over (degrees north).
    use_observations: bool (default: True)
        Compute the GPCP/ERA5 reference slope. With ``False``, or whenever
        the observations cannot be obtained and ``fail_on_missing_data`` is
        ``False``, only the model slope is emitted.
    observation_timerange: str (default: "19830101/20141231")
        Time range of the regression (GPCP starts in 1983). A model without
        any data in this time range is regressed over its whole record and
        has no reference.

    """

    _required_data_keys = ("historical",)

    _default_latitude_band: ClassVar[tuple[float, float]] = (-20.0, 20.0)
    _default_observation_timerange: ClassVar[str] = "19830101/20141231"
    _joules_per_megajoule: ClassVar[float] = 1.0e6

    _pr: ClassVar[Variable] = Variable("pr", "pr", "mon")
    _ta: ClassVar[Variable] = Variable("ta", "ta", "mon")
    _hus: ClassVar[Variable] = Variable("hus", "hus", "mon")
    _input_variables: ClassVar[tuple[Variable, ...]] = (_pr, _ta, _hus)

    _slope_variable: ClassVar[Variable] = Variable(
        "precip_buoyancy_slope",
        "precip_buoyancy_slope",
        "fx",
    )
    _slope_obs_variable: ClassVar[Variable] = Variable(
        "precip_buoyancy_slope_obs",
        "precip_buoyancy_slope_obs",
        "fx",
    )
    _output_variables: ClassVar[tuple[Variable, ...]] = (
        _slope_variable,
        _slope_obs_variable,
    )

    _other_data_generator = CMIP6HistoricalR1I1P1F1
    _other_data_exp = "historical"

    def __init__(self, name: str, **kwargs: Any) -> None:
        """Initialize class instance."""
        super().__init__(name, **kwargs)
        self._latitude_band: tuple[float, float] = tuple(
            self._kwargs.get("latitude_band", self._default_latitude_band),
        )
        self._use_observations: bool = bool(
            self._kwargs.get("use_observations", True),
        )
        self._observation_timerange: str = str(
            self._kwargs.get(
                "observation_timerange",
                self._default_observation_timerange,
            ),
        )
        self._observations_cache: _BuoyancyData | None = None
        self._observations_known: bool = False

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        """Calculate diagnostic raw output."""
        data = complex_data_source.data["historical"]
        model = self._select_period(
            _BuoyancyData(
                *(
                    self._tropical_band(self._prepared_cube(data, variable))
                    for variable in self._input_variables
                ),
            ),
        )
        levels = self._levels_with_data(
            model.ta,
            model.hus,
            self._common_levels(model.ta, model.hus),
        )
        observations = self._observations()
        if observations is not None:
            matched = self._match_observations(model, observations, levels)
            if matched is not None:
                model, observations, levels = matched
                return self._scalar_cubes(
                    {
                        self._slope_variable: self._pooled_slope(model, levels),
                        self._slope_obs_variable: self._pooled_slope(
                            observations,
                            levels,
                        ),
                    },
                )
        return self._scalar_cubes(
            {self._slope_variable: self._pooled_slope(model, levels)},
        )

    def _select_period(self, model: _BuoyancyData) -> _BuoyancyData:
        """Get the common months of a model within the reference period."""
        model = _BuoyancyData(*_align_months(*model))
        start, end = (
            int(bound[:4]) for bound in self._observation_timerange.split("/")
        )
        years, _ = calendar_years_and_months(model.pr)
        selection = np.flatnonzero((years >= start) & (years <= end))
        if not selection.size:
            logger.warning(
                f"Diagnostic '{self.name}': the model has no data within "
                f"{self._observation_timerange}, using its whole record",
            )
            return model
        return _BuoyancyData(*(_select_times(cube, selection) for cube in model))

    def _match_observations(
        self,
        model: _BuoyancyData,
        observations: _BuoyancyData,
        levels: list[float],
    ) -> tuple[_BuoyancyData, _BuoyancyData, list[float]] | None:
        """Get the months and pressure levels that model and observations share.

        ``None`` if there are not enough of them for a reference slope.
        """
        try:
            aligned = _align_months(*model, *observations)
        except ValueError as exc:
            logger.warning(f"Diagnostic '{self.name}': no reference slope ({exc})")
            return None
        n_model = len(model)
        model = _BuoyancyData(*aligned[:n_model])
        observations = _BuoyancyData(*aligned[n_model:])

        # ESMValCore does not extrapolate, so skip levels outside the reference
        profiles = (observations.ta, observations.hus)
        points = [cube.coord("air_pressure").points for cube in profiles]
        lowest = max(p.min() for p in points) * (1.0 - _LEVEL_TOLERANCE)
        highest = min(p.max() for p in points) * (1.0 + _LEVEL_TOLERANCE)
        shared = [level for level in levels if lowest <= level <= highest]
        try:
            shared = self._levels_with_data(*profiles, shared)
        except ValueError as exc:
            logger.warning(f"Diagnostic '{self.name}': no reference slope ({exc})")
            return None
        if len(shared) < len(levels):
            dropped = [level for level in levels if level not in shared]
            logger.debug(
                f"Diagnostic '{self.name}': the observations have no data on the "
                f"pressure levels {dropped} Pa, skipping them",
            )
        return model, observations, shared

    def _pooled_slope(self, data: _BuoyancyData, levels: list[float]) -> float:
        """Get the pooled slope of P' (mm day-1) on column MSE' (MJ m-2)."""
        months = calendar_years_and_months(data.pr)[1]
        column = self._column_moist_static_energy(data.ta, data.hus, levels)
        return _physics.pooled_regression_slope(
            _physics.deseasonalised_anomalies(as_float_array(data.pr.data), months)
            * _physics.SECONDS_PER_DAY,
            _physics.deseasonalised_anomalies(column, months)
            / self._joules_per_megajoule,
        )

    def _tropical_band(self, cube: Cube) -> Cube:
        """Extract the tropical band the regression is pooled over."""
        with setup_esmvaltool_config_and_logging():
            return extract_region(
                cube,
                start_longitude=0.0,
                end_longitude=360.0,
                start_latitude=self._latitude_band[0],
                end_latitude=self._latitude_band[1],
            )

    @staticmethod
    def _common_levels(ta: Cube, hus: Cube) -> list[float]:
        """Get the pressure levels (Pa) that both profiles carry."""
        hus_points = hus.coord("air_pressure").points.astype(float)
        return sorted(
            float(level)
            for level in ta.coord("air_pressure").points
            if np.isclose(hus_points, level, rtol=_LEVEL_TOLERANCE, atol=0.0).any()
        )

    @staticmethod
    def _levels_with_data(ta: Cube, hus: Cube, levels: list[float]) -> list[float]:
        """Drop the levels on which one of the profiles has no data at all.

        A single empty level would leave no valid column. Levels that are only
        partly missing (e.g. below the surface) are kept.

        Raises
        ------
        ValueError
            If fewer than two pressure levels remain.

        """
        if len(levels) >= _MIN_COLUMN_LEVELS:
            has_data = np.ones(len(levels), dtype=bool)
            for cube in (ta, hus):
                on_levels = _on_levels(cube, levels)
                axis = on_levels.coord_dims("air_pressure")[0]
                data = np.moveaxis(as_float_array(on_levels.data), axis, 0)
                has_data &= np.isfinite(data).reshape(len(levels), -1).any(axis=1)
            bottom_up = sorted(levels, reverse=True)
            levels = sorted(np.array(bottom_up)[has_data].tolist())
        if len(levels) < _MIN_COLUMN_LEVELS:
            msg = (
                f"the column integral of the moist static energy needs at least "
                f"{_MIN_COLUMN_LEVELS} common pressure levels, got {levels}"
            )
            raise ValueError(msg)
        return levels

    @staticmethod
    def _column_moist_static_energy(
        ta: Cube,
        hus: Cube,
        levels: list[float],
    ) -> np.ndarray:
        """Get the column-integrated moist static energy (J m-2)."""
        ta, hus = (_on_levels(cube, levels) for cube in (ta, hus))
        # Use the pressure of the data: its order differs from that of `levels`
        pressure = ta.coord("air_pressure").points.astype(float)
        axis = ta.coord_dims("air_pressure")[0]
        temperature = as_float_array(ta.data)
        specific_humidity = as_float_array(hus.data)
        height = _physics.hydrostatic_height(
            temperature,
            specific_humidity,
            pressure,
            axis=axis,
        )
        return _physics.mass_weighted_column_integral(
            _physics.moist_static_energy(temperature, height, specific_humidity),
            pressure,
            axis=axis,
        )

    def _observations(self) -> _BuoyancyData | None:
        """Get the observed (pr, ta, hus), or ``None`` if unobtainable.

        They are loaded once per diagnostic and reused for the benchmarked
        model and every member of the comparison ensemble.
        """
        if not self._observations_known:
            self._observations_cache = self._load_observations()
            self._observations_known = True
        return self._observations_cache

    def _load_observations(self) -> _BuoyancyData | None:
        """Load the observed (pr, ta, hus), or ``None`` if unobtainable."""
        if not self._use_observations:
            return None
        try:
            observations = _BuoyancyData(
                *(self._tropical_band(cube) for cube in self._observation_cubes()),
            )
            for cube in observations:
                cube.data  # noqa: B018 - load only once for all models
        except Exception as exc:
            if self._fail_on_missing_data:
                raise
            logger.warning(
                f"Diagnostic '{self.name}': no GPCP/ERA5 reference slope "
                f"({type(exc).__name__}: {exc}); emitting the model slope alone",
            )
            return None
        return observations

    def _observation_cubes(self) -> tuple[Cube, Cube, Cube]:
        """Get the observed (pr, ta, hus) cubes of the reference slope."""
        return (
            self._observation_cube(GPCP, self._pr),
            self._observation_cube(ERA5Monthly, self._ta),
            self._observation_cube(ERA5Monthly, self._hus),
        )

    def _observation_cube(
        self,
        data_source: type[DataSource],
        variable: Variable,
    ) -> Cube:
        """Get one observed variable on the common grid."""
        cube = data_source().get_cube(
            self.data_root_dir,
            Variable(
                variable.id,
                variable.var_name,
                variable.frequency,
                timerange=self._observation_timerange,
            ),
            download_missing_data=self._download_missing_data,
        )
        with setup_esmvaltool_config_and_logging():
            cube = regrid(cube, self._target_grid, "linear", cache_weights=True)
        return cube  # noqa: RET504 - named for readability
