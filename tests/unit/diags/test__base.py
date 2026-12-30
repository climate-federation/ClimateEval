from __future__ import annotations

from typing import TYPE_CHECKING

import ibis
import ibis.expr.datatypes as dt
import numpy as np
import pandas as pd
from iris.coords import DimCoord
from iris.cube import Cube

from climateeval import Variable, VerticalLevel
from climateeval.diags._base import Diagnostic
from climateeval.exceptions import MissingDataError
from tests._utils import assert_table_equal

if TYPE_CHECKING:
    from climateeval.data import DataSourceInformation
    from climateeval.diags._base import DiagnosticOutput


class _DummyDiagnostic(Diagnostic):
    """Minimal concrete diagnostic to exercise base-class helpers."""

    @classmethod
    def from_suite_dict(cls, *_args: object, **_kwargs: object) -> _DummyDiagnostic:
        raise NotImplementedError

    def get_output(
        self,
        _data: object,
        _data_information: DataSourceInformation,
    ) -> DiagnosticOutput:
        raise NotImplementedError


def _remove(
    table: ibis.Table,
    unique_columns: list[str],
    variable_columns: list[str],
) -> ibis.Table:
    diagnostic = _DummyDiagnostic.__new__(_DummyDiagnostic)
    return diagnostic._remove_superfluous_rows(
        table,
        unique_columns=unique_columns,
        variable_columns=variable_columns,
    )


def test_remove_superfluous_rows_keeps_data() -> None:
    table = ibis.memtable(
        pd.DataFrame(
            {
                "data_id": pd.Series(["m", "m"], dtype="str"),
                "data_type": pd.Series(
                    ["to_benchmark", "to_benchmark"],
                    dtype="str",
                ),
                "latitude": pd.Series([0.0, 1.0], dtype="float64"),
                "tos": pd.Series([10.0, 11.0], dtype="float64"),
            },
        ),
    )

    result = _remove(table, ["data_id", "data_type", "latitude"], ["tos"])

    assert_table_equal(result, table)


def test_remove_superfluous_rows_backfills_missing_variable() -> None:
    """A variable with no data at all must yield an all-NaN column, not crash.

    This happens when the benchmarked dataset lacks a suite variable and its
    reference is unavailable, so the variable never makes it into the combined
    table.
    """
    table = ibis.memtable(
        pd.DataFrame(
            {
                "data_id": pd.Series(["m", "m"], dtype="str"),
                "data_type": pd.Series(
                    ["to_benchmark", "to_benchmark"],
                    dtype="str",
                ),
                "latitude": pd.Series([0.0, 1.0], dtype="float64"),
                "tos": pd.Series([10.0, 11.0], dtype="float64"),
            },
        ),
    )

    # 'chl' is requested but entirely absent from the table.
    result = _remove(table, ["data_id", "data_type", "latitude"], ["chl", "tos"])
    result_df = result.to_pandas().sort_values("latitude").reset_index(drop=True)

    assert "chl" in result_df.columns
    assert result_df["chl"].isna().all()
    assert list(result_df["tos"]) == [10.0, 11.0]


def test_get_variables_table_describes_the_custom_settings() -> None:
    diagnostic = _DummyDiagnostic.__new__(_DummyDiagnostic)
    ta850 = Variable(
        "ta850",
        "ta",
        "mon",
        vertical_level=VerticalLevel("air_pressure", "hPa", 850.0),
        ar6_regions_mask=("N.Europe", "Mediterranean"),
        diagnostic_kwargs={"bins": 4, "bin_range": (250.0, 350.0)},
        additional_preprocessors={
            "extract_season": {"season": "djf"},
            "anomalies": {"period": "full", "standardize": True},
        },
    )
    tas = Variable("tas", "tas", "mon")

    # Duplicates are dropped and the variables are sorted
    table = diagnostic._get_variables_table([tas, ta850, tas]).to_pandas()

    assert table["id"].tolist() == ["ta850", "tas"]
    assert table["vertical_level"].tolist() == ["air_pressure = 850.0 hPa", ""]
    assert table["coordinates"].tolist() == ["time alevel lat lon", "time lat lon"]
    assert table["ar6_regions_mask"].tolist() == ["N.Europe Mediterranean", ""]
    assert table["diagnostic_kwargs"].tolist() == [
        "bins=4 bin_range=(250.0, 350.0)",
        "",
    ]
    assert table["additional_preprocessors"].tolist() == [
        "extract_season: season=djf anomalies: period=full standardize=True",
        "",
    ]
    assert table["units"].tolist() == ["K", "K"]


def test_get_raw_output_table_of_a_time_series() -> None:
    diagnostic = _DummyDiagnostic.__new__(_DummyDiagnostic)
    time = DimCoord(
        [15.5, 45.0],
        standard_name="time",
        units="days since 2000-01-01",
    )
    cube = Cube(
        np.array([1.5, 2.5]),
        standard_name="air_temperature",
        units="K",
        dim_coords_and_dims=[(time, 0)],
    )

    table = diagnostic._get_raw_output_table(
        cube,
        variable=Variable("my_tas", "tas", "mon"),
        data_id="model_M",
        data_type="other",
    )

    assert dict(table.schema()) == {
        "time": dt.Timestamp(scale=6),
        "my_tas": dt.float32,
        "data_id": dt.string,
        "data_type": dt.string,
    }
    df = table.to_pandas().sort_values("time")
    assert df["time"].tolist() == [
        pd.Timestamp("2000-01-16 12:00"),
        pd.Timestamp("2000-02-15 00:00"),
    ]
    assert df["my_tas"].tolist() == [1.5, 2.5]
    assert set(df["data_id"]) == {"model_M"}
    assert set(df["data_type"]) == {"other"}


def test_handle_missing_data_allows_angle_brackets_in_exception() -> None:
    """Logging a MissingDataError containing ``<tag>`` placeholders must not crash.

    Regression test: ``logger.opt(colors=True)`` causes loguru to parse
    ``<data_root>`` and similar placeholders in exception messages as color
    directives and raise ``ValueError``.
    """
    diagnostic = _DummyDiagnostic.__new__(_DummyDiagnostic)
    diagnostic._fail_on_missing_data = False
    exc = MissingDataError(
        "Stage the bundle under "
        "<data_root>/observation_RSS-TPW/<frequency>/<var_name>/*.nc",
    )

    diagnostic._handle_missing_data("observation_RSS-TPW", (), exc)
