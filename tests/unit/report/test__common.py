from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climateeval.report._common import (
    _combine_pivots,
    _data_range,
    _get_ref_dataset,
    _get_ref_datasets,
    _sort_datasets,
    _var_label,
    _vrange,
    _weighted_mean,
)

VARIABLES_DF = pd.DataFrame(
    {"id": ["tas"], "long_name": ["Near-Surface Air Temperature"], "units": ["K"]},
)


def _data(pairs: dict[str, str]) -> pd.DataFrame:
    ids = [data_id for data_id in pairs for _ in range(2)]
    return pd.DataFrame(
        {"data_id": ids, "data_type": [pairs[data_id] for data_id in ids]},
    )


def _ref_metrics(refs: list[str | None]) -> pd.DataFrame:
    return pd.DataFrame({"var_id": ["tas"] * len(refs), "reference_data_id": refs})


def test_vrange_is_the_2nd_to_98th_percentile() -> None:
    series = pd.Series([*np.arange(101.0), np.nan])

    assert _vrange(series) == pytest.approx((2.0, 98.0))


def test_vrange_without_data_is_unit_interval() -> None:
    assert _vrange(pd.Series([np.nan, np.nan])) == (0.0, 1.0)
    assert _vrange(pd.Series([], dtype=float)) == (0.0, 1.0)


def test_var_label_known_and_unknown_variable() -> None:
    assert _var_label("tas", VARIABLES_DF) == ("Near-Surface Air Temperature", "K")
    assert _var_label("pr", VARIABLES_DF) == ("pr", "")


def test_var_label_without_variables_table_falls_back_to_the_id() -> None:
    assert _var_label("tas", pd.DataFrame()) == ("tas", "")


def test_data_range_sequential_variable_keeps_percentiles() -> None:
    series = pd.Series(np.arange(-20.0, 81.0))

    assert _data_range(series, "tas") == pytest.approx((-18.0, 78.0))


@pytest.mark.parametrize("var_id", ["ua", "lwcre", "psi_star"])
def test_data_range_diverging_variable_is_symmetric(var_id: str) -> None:
    mostly_positive = pd.Series(np.arange(-20.0, 81.0))
    mostly_negative = -mostly_positive

    assert _data_range(mostly_positive, var_id) == pytest.approx((-78.0, 78.0))
    assert _data_range(mostly_negative, var_id) == pytest.approx((-78.0, 78.0))


def test_data_range_diverging_all_zero_field_gets_unit_range() -> None:
    assert _data_range(pd.Series([0.0, 0.0, 0.0]), "ua") == (-1.0, 1.0)


def test_sort_datasets_puts_model_first_then_reference_then_others() -> None:
    data_df = _data(
        {
            "cmip": "other",
            "odd": "something_else",
            "era5": "reference",
            "model": "to_benchmark",
            "cmip2": "other",
        },
    )

    ordered = _sort_datasets(data_df, ["cmip", "odd", "era5", "model", "cmip2"])

    # stable within a role
    assert ordered == ["model", "era5", "cmip", "cmip2", "odd"]


def test_get_ref_dataset_prefers_the_metrics_table() -> None:
    data_df = _data({"model": "to_benchmark", "era5": "reference"})

    assert _get_ref_dataset(data_df, _ref_metrics(["gpcp", "gpcp", None])) == "gpcp"
    # several references: no single one
    assert _get_ref_dataset(data_df, _ref_metrics(["gpcp", "era5"])) is None
    assert _get_ref_dataset(data_df, _ref_metrics([None])) is None


@pytest.mark.parametrize(
    "metrics_df",
    [None, pd.DataFrame(), pd.DataFrame({"var_id": ["tas"]})],
)
def test_get_ref_dataset_falls_back_to_data_type(
    metrics_df: pd.DataFrame | None,
) -> None:
    one = _data({"model": "to_benchmark", "era5": "reference"})
    two = _data({"era5": "reference", "merra2": "reference"})
    none = _data({"model": "to_benchmark"})

    assert _get_ref_dataset(one, metrics_df) == "era5"  # type: ignore[arg-type]
    assert _get_ref_dataset(two, metrics_df) is None  # type: ignore[arg-type]
    assert _get_ref_dataset(none, metrics_df) is None  # type: ignore[arg-type]


def test_get_ref_datasets_from_metrics_in_first_seen_order() -> None:
    data_df = _data({"model": "to_benchmark", "era5": "reference"})
    metrics_df = _ref_metrics(["gpcp", None, "ceres", "gpcp"])

    assert _get_ref_datasets(data_df, metrics_df) == ["gpcp", "ceres"]


@pytest.mark.parametrize(
    "metrics_df",
    [
        None,
        pd.DataFrame(),
        pd.DataFrame({"var_id": ["tas"]}),
        _ref_metrics([None, None]),  # no reference recorded: use the data types
    ],
)
def test_get_ref_datasets_falls_back_to_data_type(
    metrics_df: pd.DataFrame | None,
) -> None:
    data_df = _data(
        {"merra2": "reference", "model": "to_benchmark", "era5": "reference"},
    )

    assert _get_ref_datasets(data_df, metrics_df) == ["merra2", "era5"]
    assert _get_ref_datasets(_data({"model": "to_benchmark"}), metrics_df) == []


def test_combine_pivots_without_usable_input_is_none() -> None:
    assert _combine_pivots([]) is None
    assert _combine_pivots([None, pd.DataFrame()]) is None  # type: ignore[list-item]


def test_combine_pivots_single_pivot_is_returned_unchanged() -> None:
    pivot = pd.DataFrame([[1.0, 2.0]], index=[0.0], columns=[0.0, 90.0])

    assert _combine_pivots([pd.DataFrame(), pivot]) is pivot


def test_combine_pivots_is_nan_aware_mean_on_the_union_grid() -> None:
    first = pd.DataFrame(
        [[1.0, 2.0], [3.0, np.nan]],
        index=[-30.0, 0.0],
        columns=[0.0, 90.0],
    )
    second = pd.DataFrame(
        [[5.0, 7.0], [np.nan, 9.0]],
        index=[0.0, 30.0],
        columns=[0.0, 180.0],
    )

    combined = _combine_pivots([first, second])

    assert combined is not None
    expected = pd.DataFrame(
        [
            [1.0, 2.0, np.nan],  # only in the first
            [4.0, np.nan, 7.0],  # (3 + 5) / 2, NaN in both, only in the second
            [np.nan, np.nan, 9.0],  # only in the second
        ],
        index=[-30.0, 0.0, 30.0],
        columns=[0.0, 90.0, 180.0],
    )
    pd.testing.assert_frame_equal(combined, expected)


def test_weighted_mean_uses_cos_latitude_weights() -> None:
    pivot = pd.DataFrame(
        [[1.0, 1.0], [3.0, 3.0]],
        index=[0.0, 60.0],
        columns=[0.0, 180.0],
    )

    # weights 1 and 0.5: (1 + 0.5 * 3) / 1.5
    assert _weighted_mean(pivot) == pytest.approx(2.5 / 1.5)


def test_weighted_mean_ignores_missing_cells() -> None:
    pivot = pd.DataFrame(
        [[1.0, np.nan], [3.0, 5.0]],
        index=[0.0, 60.0],
        columns=[0.0, 180.0],
    )

    # weights 1, 0.5 and 0.5: a weighted sum of 5 over a total weight of 2
    assert _weighted_mean(pivot) == pytest.approx(2.5)


def test_weighted_mean_without_valid_cells_is_nan() -> None:
    pivot = pd.DataFrame([[np.nan, np.nan]], index=[0.0], columns=[0.0, 180.0])

    assert np.isnan(_weighted_mean(pivot))
