"""Tests for the forced-response and transport complex diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
from cf_units import Unit
from iris import NameConstraint
from iris.coords import DimCoord
from iris.cube import Cube, CubeList

from climateeval.data import DataSourceInformation
from climateeval.data._esmvaltool_intake import (
    ESMValToolIntakeDataSource,
    ESMValToolIntakeDataSourceGenerator,
)
from climateeval.diags._base import DiagnosticOutput
from climateeval.diags.complex import (
    ArcticAmplification,
    LandOceanWarmingRatio,
    MeridionalHeatTransport,
)
from climateeval.diags.complex._transport import implied_meridional_transport
from climateeval.exceptions import DownloadError, MissingDataError

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

    from climateeval import Variable

N_YEARS = 20


def _monthly_cube(
    var_name: str,
    units: str,
    data_fn,  # noqa: ANN001 - (n_time, lats, lons) -> array
) -> Cube:
    """Global monthly cube with data from a builder function."""
    n_time = N_YEARS * 12
    time = DimCoord(
        np.arange(n_time, dtype=float) * 30.0 + 15.0,
        standard_name="time",
        units=Unit("days since 1850-01-01", calendar="360_day"),
    )
    lat = DimCoord(
        np.linspace(-85.0, 85.0, 18),
        standard_name="latitude",
        units="degrees",
    )
    lon = DimCoord(
        np.linspace(5.0, 355.0, 36),
        standard_name="longitude",
        units="degrees",
        circular=True,
    )
    lat.guess_bounds()
    lon.guess_bounds()
    time.guess_bounds()
    data = data_fn(n_time, lat.points, lon.points).astype(np.float32)
    return Cube(
        data,
        var_name=var_name,
        units=units,
        dim_coords_and_dims=[(time, 0), (lat, 1), (lon, 2)],
    )


def _constant(value: float):  # noqa: ANN202
    def build(n_time: int, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        return np.full((n_time, lats.size, lons.size), value)

    return build


def _info() -> DataSourceInformation:
    return DataSourceInformation(
        name="SynthModel",
        category="model",
        institute="Synth",
        exp="piControl abrupt-4xCO2",
        variant="r1i1p1f1",
    )


def test_implied_meridional_transport_closes_globally() -> None:
    lats = np.linspace(-89.5, 89.5, 180)
    # F = A(cos(phi) - pi/4) integrates to zero over the sphere
    flux = 150.0 * (np.cos(np.deg2rad(lats)) - np.pi / 4)
    transport = implied_meridional_transport(flux, lats)
    peak = transport.max()
    assert peak > 1e15  # PW-scale poleward transport
    assert abs(transport[-1]) < 0.05 * peak  # closure at the N pole
    assert transport.min() == pytest.approx(-peak, rel=0.1)  # antisymmetry


def test_arctic_amplification_polar_warming() -> None:
    """4xCO2 warming of 2 K globally, 6 K poleward of 60N -> ratio > 1.5."""

    def warmed(n_time: int, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        base = np.full((n_time, lats.size, lons.size), 288.0)
        warming = np.where(lats >= 60.0, 6.0, 2.0)[None, :, None]
        return base + warming

    data = {
        "picontrol": CubeList([_monthly_cube("tas", "K", _constant(288.0))]),
        "4xco2": CubeList([_monthly_cube("tas", "K", warmed)]),
    }
    diag = ArcticAmplification(
        "arctic_amplification",
        fail_on_missing_data=True,
        equilibrium_years=10,
    )
    output = diag.get_output(data, _info())
    assert output.raw_output is not None
    raw = output.raw_output.to_pandas().iloc[0]
    assert raw["delta_t_global"] == pytest.approx(2.5, abs=0.4)
    assert raw["arctic_amplification"] > 1.5


def test_land_ocean_warming_ratio_is_mask_sensitive() -> None:
    """NH-weighted warming warms the (land-heavy) NH more, so land > ocean.

    A warming anomaly that increases linearly northward puts more warming
    over the land-heavy Northern Hemisphere, giving a ratio distinctly above
    1 — and below 1 if the land and sea masks were swapped. A uniform field
    (ratio == 1) would not constrain the mask orientation.
    """

    def warmed(n_time: int, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        base = np.full((n_time, lats.size, lons.size), 288.0)
        anomaly = ((lats + 90.0) / 180.0 * 6.0)[None, :, None]  # 0 K @ SP, 6 K @ NP
        return base + anomaly

    data = {
        "picontrol": CubeList([_monthly_cube("tas", "K", _constant(288.0))]),
        "4xco2": CubeList([_monthly_cube("tas", "K", warmed)]),
    }
    diag = LandOceanWarmingRatio(
        "lo_ratio",
        fail_on_missing_data=True,
        equilibrium_years=10,
    )
    output = diag.get_output(data, _info())
    assert output.raw_output is not None
    raw = output.raw_output.to_pandas()
    assert list(raw.columns) == [
        "data_id",
        "data_type",
        "land_ocean_warming_ratio",
        "delta_t_land",
        "delta_t_ocean",
    ]
    row = raw.iloc[0]
    assert row["delta_t_land"] > row["delta_t_ocean"]
    assert row["land_ocean_warming_ratio"] > 1.1


def test_forced_response_rejects_run_shorter_than_equilibrium() -> None:
    """A run shorter than equilibrium_years must fail, not silently truncate."""
    data = {
        "picontrol": CubeList([_monthly_cube("tas", "K", _constant(288.0))]),
        "4xco2": CubeList([_monthly_cube("tas", "K", _constant(291.0))]),
    }
    # The synthetic run spans N_YEARS, fewer than the default 50 equilibrium
    # years, so the diagnostic must refuse rather than average the short run.
    diag = LandOceanWarmingRatio("too_short", fail_on_missing_data=True)
    with pytest.raises(ValueError, match="equilibrium"):
        diag.get_output(data, _info())


def test_meridional_heat_transport_balanced_control() -> None:
    """Attribute all transport to the atmosphere when surface flux is zero.

    A tropically-heated, polar-cooled TOA with zero net surface flux implies
    purely atmospheric energy transport.
    """

    def toa_pattern(sign: float):  # noqa: ANN202
        def build(n_time: int, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
            profile = sign * 150.0 * (np.cos(np.deg2rad(lats)) - np.pi / 4)
            return np.broadcast_to(
                profile[None, :, None],
                (n_time, lats.size, lons.size),
            ).copy()

        return build

    zero = _constant(0.0)
    cubes = CubeList(
        [
            _monthly_cube("rsdt", "W m-2", toa_pattern(+1.0)),
            _monthly_cube("rsut", "W m-2", zero),
            _monthly_cube("rlut", "W m-2", zero),
            _monthly_cube("rsds", "W m-2", zero),
            _monthly_cube("rsus", "W m-2", zero),
            _monthly_cube("rlds", "W m-2", zero),
            _monthly_cube("rlus", "W m-2", zero),
            _monthly_cube("hfss", "W m-2", zero),
            _monthly_cube("hfls", "W m-2", zero),
        ],
    )
    diag = MeridionalHeatTransport("mht", fail_on_missing_data=True)
    output = diag.get_output({"picontrol": cubes}, _info())
    assert output.raw_output is not None
    raw = output.raw_output.to_pandas().iloc[0]
    assert raw["amet_peak"] > 1.0  # PW
    # F = A(cos(phi) - pi/4) implies a transport peaking analytically near
    # 37 degN; asserting a band tighter than the (25, 55) search window is a
    # genuine constraint, not the tautology of landing inside the search band.
    assert 30.0 <= raw["amet_peak_lat"] <= 44.0
    assert abs(raw["omet_peak"]) < 0.2  # no surface flux -> no ocean transport


def test_meridional_heat_transport_search_bands_are_configurable() -> None:
    """The AMET/OMET peak-search bands are exposed as kwargs."""
    diag = MeridionalHeatTransport(
        "mht_bands",
        amet_search_band=(30.0, 40.0),
        omet_search_band=(0.0, 10.0),
    )
    assert diag._amet_search_band == (30.0, 40.0)
    assert diag._omet_search_band == (0.0, 10.0)


def test_meridional_heat_transport_peak_is_refined_below_the_grid_spacing() -> None:
    """A peak between two grid lines is reported at its parabolic vertex."""
    lats = np.arange(-89.0, 90.0, 2.0)
    true_lat, true_val = 39.9, 4.97
    profile = true_val - 0.01 * (lats - true_lat) ** 2  # exact parabola
    peak, lat = MeridionalHeatTransport._nh_peak(profile, lats, 25.0, 55.0)
    assert abs(lat - true_lat) < 1e-6
    assert abs(peak - true_val) < 1e-6
    # An argmax on the band edge falls back to the grid cell, never NaN.
    edge_profile = lats.astype(float)  # monotonic: maximum at the band's upper edge
    peak_e, lat_e = MeridionalHeatTransport._nh_peak(edge_profile, lats, 25.0, 55.0)
    assert lat_e == 55.0
    assert peak_e == 55.0
    # A flat band has no vertex: the grid value is returned.
    flat = np.ones_like(lats)
    peak_f, lat_f = MeridionalHeatTransport._nh_peak(flat, lats, 25.0, 55.0)
    assert np.isfinite(lat_f)
    assert peak_f == 1.0


def test_meridional_heat_transport_peak_without_latitudes_in_the_band() -> None:
    lats = np.arange(-89.0, 0.0, 2.0)  # Southern Hemisphere only
    peak, lat = MeridionalHeatTransport._nh_peak(np.ones_like(lats), lats, 25.0, 55.0)
    assert np.isnan(peak)
    assert np.isnan(lat)


def test_meridional_heat_transport_peak_next_to_a_missing_value() -> None:
    """A peak whose neighbour is missing has no vertex: the grid value is kept."""
    lats = np.arange(-89.0, 90.0, 2.0)
    profile = 5.0 - 0.01 * (lats - 39.9) ** 2
    profile[lats == 41.0] = np.nan  # the neighbour north of the maximum at 39N
    peak, lat = MeridionalHeatTransport._nh_peak(profile, lats, 25.0, 55.0)
    assert lat == 39.0
    assert peak == pytest.approx(5.0 - 0.01 * 0.9**2)


@pytest.mark.parametrize(
    "diagnostic_cls",
    [MeridionalHeatTransport, ArcticAmplification, LandOceanWarmingRatio],
)
def test_postprocess_passes_through_empty_raw_output(
    diagnostic_cls: type[MeridionalHeatTransport],
) -> None:
    diag = diagnostic_cls("diag")
    output = DiagnosticOutput(
        raw_output=None,
        metrics=None,
        variables=None,  # type: ignore[arg-type]
        data_sources=None,  # type: ignore[arg-type]
    )
    assert diag._postprocess_output(output) is output


# ---------------------------------------------------------------------------
# CMIP6 comparison ensemble
# ---------------------------------------------------------------------------


def _patch_cmip6_archive(
    monkeypatch: pytest.MonkeyPatch,
    experiments: dict[str, CubeList | None],
) -> None:
    """Let the CMIP6 generators discover one synthetic model (``FakeESM``).

    ``experiments`` maps the ``exp`` facet to the cubes of that experiment;
    with ``None``, the experiment is catalogued but cannot be loaded, the way
    a real one that is neither staged locally nor downloadable behaves.
    """

    def generate(
        self: ESMValToolIntakeDataSourceGenerator,
        variable: Variable,
    ) -> Generator[ESMValToolIntakeDataSource]:
        exp = self.esmvaltool_dataset_facets["exp"]
        if exp not in experiments:
            return
        cubes = experiments[exp]

        def get_cube(
            data_source: ESMValToolIntakeDataSource,
            _data_root_dir: Path | str,
            variable: Variable,
            *,
            download_missing_data: bool = True,
        ) -> Cube:
            if cubes is None:
                msg = f"{variable} of {data_source.id} would need to be downloaded"
                raise DownloadError(msg)
            return cubes.extract_cube(NameConstraint(var_name=variable.var_name))

        data_source_cls = type(
            f"{type(self).__name__}DataSource",
            (ESMValToolIntakeDataSource,),
            {
                "_information": DataSourceInformation(
                    name="FakeESM",
                    category="CMIP6",
                    institute="Fake",
                    exp=exp,
                    variant="r1i1p1f1",
                    references=("https://example.org/FakeESM",),
                ),
                "esmvaltool_dataset_facets": {
                    **self.esmvaltool_dataset_facets,
                    "dataset": "FakeESM",
                    "short_name": variable.var_name,
                },
                "get_cube": get_cube,
            },
        )
        yield data_source_cls()

    monkeypatch.setattr(ESMValToolIntakeDataSourceGenerator, "generate", generate)


def _warming_data(warming: float) -> dict[str, CubeList]:
    """Control and abrupt-4xCO2 runs that differ by a uniform warming."""
    return {
        "picontrol": CubeList([_monthly_cube("tas", "K", _constant(288.0))]),
        "4xco2": CubeList([_monthly_cube("tas", "K", _constant(288.0 + warming))]),
    }


def test_forced_response_includes_the_comparison_ensemble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A CMIP6 model with both experiments becomes an ``other`` row."""
    other = _warming_data(4.0)
    _patch_cmip6_archive(
        monkeypatch,
        {"piControl": other["picontrol"], "abrupt-4xCO2": other["4xco2"]},
    )
    diag = ArcticAmplification(
        "arctic_amplification",
        fail_on_missing_data=True,
        download_missing_data=False,
        equilibrium_years=10,
    )

    output = diag.get_output(_warming_data(2.0), _info())

    assert output.raw_output is not None
    rows = output.raw_output.to_pandas().set_index("data_type")
    assert set(rows.index) == {"to_benchmark", "other"}
    assert (
        rows.loc["other", "data_id"] == "CMIP6_FakeESM_piControl-abrupt-4xCO2_r1i1p1f1"
    )
    # Uniform warming: 4 K (2 K) everywhere, so there is no amplification
    assert rows.loc["other", "delta_t_global"] == pytest.approx(4.0, abs=1e-4)
    assert rows.loc["other", "delta_t_arctic"] == pytest.approx(4.0, abs=1e-4)
    assert rows.loc["other", "arctic_amplification"] == pytest.approx(1.0, abs=1e-4)
    assert rows.loc["to_benchmark", "delta_t_global"] == pytest.approx(2.0, abs=1e-4)
    sources = output.data_sources.to_pandas().set_index("id")
    other_source = sources.loc["CMIP6_FakeESM_piControl-abrupt-4xCO2_r1i1p1f1"]
    assert other_source["institute"] == "Fake"
    assert other_source["exp"] == "piControl abrupt-4xCO2"
    assert other_source["references"] == "https://example.org/FakeESM"


def test_forced_response_skips_a_model_without_both_experiments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cmip6_archive(monkeypatch, {"piControl": _warming_data(4.0)["picontrol"]})
    diag = LandOceanWarmingRatio(
        "lo_ratio",
        fail_on_missing_data=True,
        download_missing_data=False,
        equilibrium_years=10,
    )

    output = diag.get_output(_warming_data(2.0), _info())

    assert output.raw_output is not None
    assert output.raw_output.to_pandas()["data_type"].tolist() == ["to_benchmark"]


def test_forced_response_unobtainable_ensemble_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip with a warning, or raise with ``fail_on_missing_data``."""
    _patch_cmip6_archive(monkeypatch, {"piControl": None, "abrupt-4xCO2": None})
    lenient = ArcticAmplification(
        "arctic_amplification",
        fail_on_missing_data=False,
        download_missing_data=False,
        equilibrium_years=10,
    )
    output = lenient.get_output(_warming_data(2.0), _info())
    assert output.raw_output is not None
    assert output.raw_output.to_pandas()["data_type"].tolist() == ["to_benchmark"]
    assert output.data_sources.to_pandas()["id"].tolist() == [_info().id]

    strict = ArcticAmplification(
        "arctic_amplification",
        fail_on_missing_data=True,
        download_missing_data=False,
        equilibrium_years=10,
    )
    msg = "Failed to get data CMIP6_FakeESM_abrupt-4xCO2_r1i1p1f1 for"
    with pytest.raises(MissingDataError, match=msg):
        strict.get_output(_warming_data(2.0), _info())


def _transport_cubes(amplitude: float) -> CubeList:
    """Control whose TOA imbalance ``A (cos(phi) - pi/4)`` is all atmospheric."""

    def toa_pattern(n_time: int, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        profile = amplitude * (np.cos(np.deg2rad(lats)) - np.pi / 4)
        return np.broadcast_to(
            profile[None, :, None],
            (n_time, lats.size, lons.size),
        ).copy()

    zero = _constant(0.0)
    return CubeList(
        [_monthly_cube("rsdt", "W m-2", toa_pattern)]
        + [
            _monthly_cube(var_name, "W m-2", zero)
            for var_name in ("rsut", "rlut", "rsds", "rsus", "rlds", "rlus")
        ]
        + [_monthly_cube(var_name, "W m-2", zero) for var_name in ("hfss", "hfls")],
    )


def test_meridional_heat_transport_includes_the_comparison_ensemble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cmip6_archive(monkeypatch, {"piControl": _transport_cubes(75.0)})
    diag = MeridionalHeatTransport(
        "mht",
        fail_on_missing_data=True,
        download_missing_data=False,
    )

    output = diag.get_output({"picontrol": _transport_cubes(150.0)}, _info())

    assert output.raw_output is not None
    rows = output.raw_output.to_pandas().set_index("data_type")
    assert set(rows.index) == {"to_benchmark", "other"}
    assert rows.loc["other", "data_id"] == "CMIP6_FakeESM_piControl_r1i1p1f1"
    # Half the TOA imbalance gives half the transport, peaking at the same place
    assert rows.loc["other", "amet_peak"] == pytest.approx(
        0.5 * rows.loc["to_benchmark", "amet_peak"],
        rel=1e-4,
    )
    assert rows.loc["other", "amet_peak_lat"] == pytest.approx(
        rows.loc["to_benchmark", "amet_peak_lat"],
        abs=1e-3,
    )
    assert rows.loc["to_benchmark", "amet_peak"] > 1.0
    sources = output.data_sources.to_pandas().set_index("id")
    assert sources.loc["CMIP6_FakeESM_piControl_r1i1p1f1", "exp"] == "piControl"


def test_meridional_heat_transport_unobtainable_ensemble_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_cmip6_archive(monkeypatch, {"piControl": None})
    data = {"picontrol": _transport_cubes(150.0)}
    lenient = MeridionalHeatTransport(
        "mht",
        fail_on_missing_data=False,
        download_missing_data=False,
    )
    output = lenient.get_output(data, _info())
    assert output.raw_output is not None
    assert output.raw_output.to_pandas()["data_type"].tolist() == ["to_benchmark"]

    strict = MeridionalHeatTransport(
        "mht",
        fail_on_missing_data=True,
        download_missing_data=False,
    )
    msg = "Failed to get data CMIP6_FakeESM_piControl_r1i1p1f1 for"
    with pytest.raises(MissingDataError, match=msg):
        strict.get_output(data, _info())
