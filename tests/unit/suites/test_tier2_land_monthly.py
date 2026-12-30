from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from climateeval.data import FLUXCOM, DataSource
from climateeval.data._esmvaltool_intake import ESMValToolIntakeDataSourceGenerator
from climateeval.diags.simple import (
    LandAnnualCycleSpatialDistribution,
    LandMap,
    LandTotalAnnualCycle,
    LandTotalTimeSeries,
    SimpleDiagnostic,
)
from climateeval.suites import Suite

if TYPE_CHECKING:
    from collections.abc import Generator

    from climateeval import Variable


class _Model(DataSource):
    """Stand-in for a discovered CMIP6 model."""

    def download(self, *_args: Any, **_kwargs: Any) -> list[Any]:
        return []


@pytest.fixture
def generated_for(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Variable]]:
    """Replace the CMIP6 discovery; record what the ensemble is asked for."""
    calls: list[tuple[str, Variable]] = []

    def generate(
        self: ESMValToolIntakeDataSourceGenerator,
        variable: Variable,
    ) -> Generator[DataSource]:
        calls.append((type(self).__name__, variable))
        yield _Model()

    monkeypatch.setattr(ESMValToolIntakeDataSourceGenerator, "generate", generate)
    return calls


@pytest.fixture
def diagnostics(
    generated_for: list[tuple[str, Variable]],
) -> dict[str, SimpleDiagnostic]:
    suite = Suite("Tier2_land_monthly")
    assert suite.name == "Tier2_land_monthly"
    return suite._get_diagnostics()  # type: ignore[return-value]


def test_diagnostic_classes(diagnostics: dict[str, SimpleDiagnostic]) -> None:
    assert {name: type(diag) for name, diag in diagnostics.items()} == {
        "annual_cycle": LandTotalAnnualCycle,
        "performance_metrics": LandAnnualCycleSpatialDistribution,
        "annual_mean_timeseries": LandTotalTimeSeries,
        "map": LandMap,
    }
    assert list(diagnostics) == [
        "annual_cycle",
        "performance_metrics",
        "annual_mean_timeseries",
        "map",
    ]


def test_final_coordinates(diagnostics: dict[str, SimpleDiagnostic]) -> None:
    assert {
        name: diag._final_coordinate_names for name, diag in diagnostics.items()
    } == {
        "annual_cycle": ("month_number",),
        "performance_metrics": ("month_number", "latitude", "longitude"),
        "annual_mean_timeseries": ("time",),
        "map": ("latitude", "longitude"),
    }


@pytest.mark.parametrize(
    "name",
    ["annual_cycle", "performance_metrics", "annual_mean_timeseries", "map"],
)
def test_gpp_variable(name: str, diagnostics: dict[str, SimpleDiagnostic]) -> None:
    (gpp,) = diagnostics[name]._variables
    assert gpp.id == "gpp"
    assert gpp.var_name == "gpp"
    assert gpp.frequency == "mon"
    # Suite override of the CMOR units (kg m-2 s-1)
    assert gpp.units == "g m-2 day-1"
    assert gpp.realm == "land"
    assert gpp.cmip6_table_id == "Lmon"
    assert gpp.standard_name == (
        "gross_primary_productivity_of_biomass_expressed_as_carbon"
    )


@pytest.mark.parametrize(
    "name",
    ["annual_cycle", "performance_metrics", "annual_mean_timeseries", "map"],
)
def test_fluxcom_is_the_reference(
    name: str,
    diagnostics: dict[str, SimpleDiagnostic],
) -> None:
    ((variable, reference),) = diagnostics[name]._reference_data.items()
    assert variable.id == "gpp"
    assert type(reference) is FLUXCOM
    assert reference.name == "FLUXCOM"
    assert reference.information.category == "observation"
    assert "gpp" in reference._supported_var_names
    # FLUXCOM ships the land fraction the land diagnostics weight with
    assert "sftlf" in reference._supported_var_names


def test_cmip6_historical_is_the_comparison_ensemble(
    diagnostics: dict[str, SimpleDiagnostic],
    generated_for: list[tuple[str, Variable]],
) -> None:
    # One discovery per diagnostic, each for monthly gpp of the historical runs
    assert [generator for generator, _ in generated_for] == [
        "CMIP6HistoricalR1I1P1F1",
    ] * 4
    assert {(v.var_name, v.frequency) for _, v in generated_for} == {("gpp", "mon")}
    for diagnostic in diagnostics.values():
        ((variable, others),) = diagnostic._other_data.items()
        assert variable.id == "gpp"
        assert [type(other) for other in others] == [_Model]


def test_variable_kwargs_set_the_timerange(
    generated_for: list[tuple[str, Variable]],
) -> None:
    suite = Suite(
        "Tier2_land_monthly",
        variable_kwargs={"timerange": "19800101/20131231"},
    )
    for diagnostic in suite._get_diagnostics().values():
        assert isinstance(diagnostic, SimpleDiagnostic)
        (gpp,) = diagnostic._variables
        assert gpp.timerange == "19800101/20131231"
    # The comparison ensemble is discovered for the same period
    assert {v.timerange for _, v in generated_for} == {"19800101/20131231"}
