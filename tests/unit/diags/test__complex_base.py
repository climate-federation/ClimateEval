"""Tests for the base classes of the complex diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pytest
import xarray as xr
from cf_units import Unit
from iris.coords import DimCoord
from iris.cube import Cube, CubeList

from climateeval import Variable
from climateeval.data import DataSourceInformation
from climateeval.diags._base import DiagnosticOutput
from climateeval.diags.complex._base import ComplexDiagnostic
from climateeval.diags.complex._branch_time import (
    branch_year_in_parent,
    calendar,
    global_attribute,
)
from climateeval.diags.complex._scalar import (
    ScalarExperimentDiagnostic,
    as_float_array,
)

if TYPE_CHECKING:
    from pathlib import Path

    from climateeval.data import ComplexDataSource


class MeanAndCount(ComplexDiagnostic):
    """Reduce the cubes of one experiment to their mean and their number."""

    _required_data_keys = ("experiment",)

    mean: ClassVar[Variable] = Variable("toa_net_mean", "toa_net_mean", "fx")
    count: ClassVar[Variable] = Variable("toa_net_n_years", "toa_net_n_years", "fx")

    def _calculate_raw_output(
        self,
        complex_data_source: ComplexDataSource,
    ) -> dict[Variable, Cube]:
        cubes = complex_data_source.data["experiment"]
        scale = self._kwargs.get("scale", 1.0)
        values = np.concatenate([cube.data.ravel() for cube in cubes])
        return {
            self.mean: Cube(scale * values.mean(), var_name="toa_net_mean"),
            self.count: Cube(float(len(cubes)), var_name="toa_net_n_years"),
        }


def _info() -> DataSourceInformation:
    return DataSourceInformation(name="SynthModel", category="model")


def _data() -> dict[str, CubeList]:
    return {
        "experiment": CubeList(
            [Cube(np.array([1.0, 2.0])), Cube(np.array([6.0]))],
        ),
    }


def test_from_suite_dict(tmp_path: Path) -> None:
    diag = MeanAndCount.from_suite_dict(
        "mean_and_count",
        {
            "additional_diagnostic_kwargs": {
                "scale": 10.0,
                "fail_on_missing_data": False,
            },
        },
        {"timerange": "2000/2001"},  # variable settings do not apply
        fail_on_missing_data=True,
        data_root_dir=tmp_path / "root",
    )

    assert diag.name == "mean_and_count"
    assert diag.data_root_dir == tmp_path / "root"
    assert diag._fail_on_missing_data is True  # the caller overrides the suite
    assert diag._download_missing_data is True
    assert diag._kwargs == {"scale": 10.0}


def test_from_suite_dict_without_diagnostic_kwargs_fails() -> None:
    msg = (
        "Expected key 'additional_diagnostic_kwargs' in suite definition of "
        "complex diagnostic 'mean_and_count'"
    )
    with pytest.raises(KeyError, match=msg):
        MeanAndCount.from_suite_dict("mean_and_count", {"variables": []}, {})


def test_get_output_of_a_diagnostic_without_other_data_and_postprocessing() -> None:
    diag = MeanAndCount("mean_and_count", scale=10.0)

    output = diag.get_output(_data(), _info())

    assert output.metrics is None
    assert output.raw_output is not None
    raw = output.raw_output.to_pandas()
    assert set(raw["data_id"]) == {"model_SynthModel"}
    assert set(raw["data_type"]) == {"to_benchmark"}
    # Without postprocessing, every scalar is a row of its own
    assert len(raw) == 2
    assert raw["toa_net_mean"].dropna().tolist() == [30.0]
    assert raw["toa_net_n_years"].dropna().tolist() == [2.0]
    assert sorted(output.variables.to_pandas()["id"]) == [
        "toa_net_mean",
        "toa_net_n_years",
    ]
    assert output.data_sources.to_pandas()["id"].tolist() == ["model_SynthModel"]


def test_get_output_rejects_wrong_data_keys() -> None:
    diag = MeanAndCount("mean_and_count")

    msg = r"Expected keys \('experiment',\) for data dictionary, got \('other',\)"
    with pytest.raises(ValueError, match=msg):
        diag.get_output({"other": CubeList()}, _info())


# ---------------------------------------------------------------------------
# Scalar diagnostics
# ---------------------------------------------------------------------------


def test_as_float_array_turns_the_mask_into_nan() -> None:
    masked = np.ma.masked_array([1, 2, 3], mask=[False, True, False])

    result = as_float_array(masked)

    assert result.dtype == float
    np.testing.assert_array_equal(result, [1.0, np.nan, 3.0])
    np.testing.assert_array_equal(as_float_array([1, 2]), [1.0, 2.0])


def test_scalar_postprocess_passes_through_empty_raw_output() -> None:
    class Scalar(ScalarExperimentDiagnostic):
        _required_data_keys = ("experiment",)

        def _calculate_raw_output(
            self,
            _complex_data_source: ComplexDataSource,
        ) -> dict[Variable, Cube]:
            return {}

    diag = Scalar("scalar")
    output = DiagnosticOutput(
        raw_output=None,
        metrics=None,
        variables=None,  # type: ignore[arg-type]
        data_sources=None,  # type: ignore[arg-type]
    )

    assert diag._postprocess_output(output) is output
    assert diag._data_key == "experiment"
    assert list(diag._get_other_data()) == []


# ---------------------------------------------------------------------------
# Branch time
# ---------------------------------------------------------------------------


def _cube_with_time(calendar_name: str) -> Cube:
    time = DimCoord(
        [15.0, 45.0],
        standard_name="time",
        units=Unit("days since 1850-01-01", calendar=calendar_name),
    )
    return Cube(np.zeros(2), var_name="tas", dim_coords_and_dims=[(time, 0)])


def test_global_attribute() -> None:
    cubes = CubeList(
        [
            Cube(0.0, attributes={"other": 1}),
            Cube(0.0, attributes={"branch_time_in_parent": 3650.0}),
        ],
    )
    dataset = xr.Dataset(attrs={"branch_time_in_parent": 7300.0})

    assert global_attribute(cubes, "branch_time_in_parent") == 3650.0
    assert global_attribute(cubes, "parent_time_units") is None
    assert global_attribute(dataset, "branch_time_in_parent") == 7300.0
    assert global_attribute(dataset, "parent_time_units") is None
    # Something that is neither a dataset nor a collection of cubes
    assert global_attribute(None, "branch_time_in_parent") is None  # type: ignore[arg-type]


def test_calendar() -> None:
    without_time = Cube(0.0, var_name="areacella")

    assert calendar(CubeList([without_time, _cube_with_time("noleap")])) == "365_day"
    assert calendar(CubeList([without_time])) is None
    assert calendar(CubeList()) is None
    assert calendar(None) is None  # type: ignore[arg-type]


def test_branch_year_in_parent_uses_the_calendar_of_the_child() -> None:
    attributes = {
        "branch_time_in_parent": 36500.0,
        "parent_time_units": "days since 1850-01-01",
    }
    noleap = _cube_with_time("noleap")
    noleap.attributes.update(attributes)
    standard = _cube_with_time("standard")
    standard.attributes.update(attributes)

    # 100 years of 365 days; with leap days, the same number of days ends in
    # December 1949
    assert branch_year_in_parent(CubeList([noleap])) == 1950
    assert branch_year_in_parent(CubeList([standard])) == 1949
    # Without a time axis, the default (standard) calendar is used
    assert branch_year_in_parent(CubeList([Cube(0.0, attributes=attributes)])) == 1949
