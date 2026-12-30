from __future__ import annotations

import pytest

from climateeval.diags.complex import MeridionalHeatTransport
from climateeval.suites import Suite


@pytest.fixture
def diagnostic() -> MeridionalHeatTransport:
    suite = Suite("Tier3_transport")
    assert suite.name == "Tier3_transport"
    diagnostics = suite._get_diagnostics()
    assert list(diagnostics) == ["meridional_heat_transport"]
    diagnostic = diagnostics["meridional_heat_transport"]
    assert type(diagnostic) is MeridionalHeatTransport
    return diagnostic


def test_needs_only_picontrol(diagnostic: MeridionalHeatTransport) -> None:
    # Regression guard: this is a suite of its own because a suite passes one
    # data dict to every diagnostic, and the other feedback diagnostics also
    # require abrupt-4xCO2.
    assert diagnostic.name == "meridional_heat_transport"
    assert diagnostic._required_data_keys == ("picontrol",)


def test_input_variables(diagnostic: MeridionalHeatTransport) -> None:
    # TOA and surface radiative fluxes plus the turbulent surface fluxes
    assert [v.var_name for v in diagnostic._input_variables] == [
        "rsdt",
        "rsut",
        "rlut",
        "rsds",
        "rsus",
        "rlds",
        "rlus",
        "hfss",
        "hfls",
    ]
    assert all(v.frequency == "mon" for v in diagnostic._input_variables)
    assert all(v.units == "W m-2" for v in diagnostic._input_variables)


def test_output_variables(diagnostic: MeridionalHeatTransport) -> None:
    outputs = [
        diagnostic._amet_peak,
        diagnostic._amet_peak_lat,
        diagnostic._omet_peak,
        diagnostic._omet_peak_lat,
    ]
    assert [v.id for v in outputs] == [
        "amet_peak",
        "amet_peak_lat",
        "omet_peak",
        "omet_peak_lat",
    ]
    assert diagnostic._amet_peak.units == "PW"
    assert diagnostic._omet_peak.units == "PW"
    assert diagnostic._amet_peak_lat.units == "degrees_north"
    assert diagnostic._omet_peak_lat.units == "degrees_north"


def test_default_search_bands(diagnostic: MeridionalHeatTransport) -> None:
    # The suite passes no keyword arguments, so the documented defaults apply
    assert diagnostic._amet_search_band == (25.0, 55.0)
    assert diagnostic._omet_search_band == (5.0, 30.0)


def test_suite_kwargs_reach_the_diagnostic() -> None:
    suite = Suite(
        "Tier3_transport",
        diagnostic_kwargs={"amet_search_band": [30.0, 60.0]},
    )
    diagnostic = suite._get_diagnostics()["meridional_heat_transport"]
    assert isinstance(diagnostic, MeridionalHeatTransport)
    assert diagnostic._amet_search_band == (30.0, 60.0)
    assert diagnostic._omet_search_band == (5.0, 30.0)
