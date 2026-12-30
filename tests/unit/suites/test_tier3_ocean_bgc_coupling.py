from __future__ import annotations

import pytest

from climateeval.data import ESACCIOC, ORAS5, CMIP6HistoricalR1I1P1F1, HadISST
from climateeval.diags.complex import ChlorophyllDriverCoupling
from climateeval.suites import Suite


@pytest.fixture
def diagnostic() -> ChlorophyllDriverCoupling:
    suite = Suite("Tier3_ocean_bgc_coupling")
    assert suite.name == "Tier3_ocean_bgc_coupling"
    diagnostics = suite._get_diagnostics()
    assert list(diagnostics) == ["chl_driver_coupling"]
    diagnostic = diagnostics["chl_driver_coupling"]
    assert type(diagnostic) is ChlorophyllDriverCoupling
    return diagnostic


def test_runs_on_the_historical_experiment(
    diagnostic: ChlorophyllDriverCoupling,
) -> None:
    assert diagnostic.name == "chl_driver_coupling"
    assert diagnostic._required_data_keys == ("historical",)
    assert diagnostic._other_data_generator is CMIP6HistoricalR1I1P1F1


def test_input_variables(diagnostic: ChlorophyllDriverCoupling) -> None:
    inputs = {v.var_name: v for v in diagnostic._input_variables}
    assert sorted(inputs) == ["chl", "mlotst", "siconc", "tos"]
    assert all(v.frequency == "mon" for v in inputs.values())

    # Surface chlorophyll, in the units of the satellite product
    chl = inputs["chl"]
    assert chl.units == "mg m-3"
    assert chl.vertical_level.coordinate_name == "depth"
    assert chl.vertical_level.value == 0.0
    assert chl.vertical_level.units == "m"


def test_drivers(diagnostic: ChlorophyllDriverCoupling) -> None:
    drivers = {
        name: (variable.var_name, basins)
        for name, variable, basins in diagnostic._drivers
    }
    assert sorted(drivers) == ["mld", "siconc", "sst"]
    assert drivers["mld"][0] == "mlotst"
    assert drivers["sst"][0] == "tos"
    # Sea ice only matters in the polar boxes; the others use every basin
    assert drivers["siconc"] == ("siconc", ("Arctic", "Southern"))
    assert "Global" in drivers["mld"][1]
    assert drivers["mld"][1] == drivers["sst"][1]
    assert set(drivers["siconc"][1]) < set(drivers["mld"][1])


def test_output_variables(diagnostic: ChlorophyllDriverCoupling) -> None:
    assert [v.id for v in diagnostic._output_variables] == [
        "chl_mld_coupling_corr",
        "chl_sst_coupling_corr",
        "chl_siconc_coupling_corr",
        "chl_mld_seasonal_coupling_corr",
        "chl_sst_seasonal_coupling_corr",
        "chl_mld_corr_lag0",
        "chl_sst_corr_lag0",
        "chl_mld_peak_lag",
        "chl_sst_peak_lag",
    ]
    assert all(v.frequency == "fx" for v in diagnostic._output_variables)


def test_observational_references(diagnostic: ChlorophyllDriverCoupling) -> None:
    assert diagnostic._chlorophyll_reference is ESACCIOC
    assert diagnostic._sst_reference is HadISST
    assert diagnostic._sea_ice_reference is HadISST
    assert diagnostic._mld_reference is ORAS5


def test_default_settings(diagnostic: ChlorophyllDriverCoupling) -> None:
    # The suite passes no keyword arguments, so the documented defaults apply
    assert diagnostic._lag_max == 12
    assert diagnostic._log_chlorophyll is True
    assert diagnostic._detrend is True
    assert diagnostic._min_pairs == 24
    assert diagnostic._min_years_per_month == 10
    assert diagnostic._use_observations is True
    assert diagnostic._observation_timerange == "19980101/20141231"


def test_suite_kwargs_reach_the_diagnostic() -> None:
    suite = Suite(
        "Tier3_ocean_bgc_coupling",
        diagnostic_kwargs={"use_observations": False, "lag_max": 6},
    )
    diagnostic = suite._get_diagnostics()["chl_driver_coupling"]
    assert isinstance(diagnostic, ChlorophyllDriverCoupling)
    assert diagnostic._use_observations is False
    assert diagnostic._lag_max == 6
