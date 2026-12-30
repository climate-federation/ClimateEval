from __future__ import annotations

import json
import re
import sys
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from climateeval.report import _figures
from climateeval.report._db import detect_diag_type, get_var_cols
from climateeval.report._figures import (
    _FIGURE_BUILDERS,
    _LEGEND_GAP_PX,
    _LEGEND_MAX_PX,
    _MAX_OTHER_LEGEND,
    _diag_category,
    _diag_display_label,
    _extract_coastlines,
    _finish_legends,
    _get_line_properties,
    build_annual_cycle_figures,
    build_bar_figures,
    build_depth_profile_figures,
    build_diurnal_cycle_figures,
    build_histogram_figures,
    build_hovmoller_figures,
    build_map_figures,
    build_qbo_figures,
    build_timeseries_figures,
    build_zonal_line_figures,
    build_zonal_profile_figures,
)
from climateeval.report._style import (
    _OTHER_COLORS,
    _OTHER_DASHES,
    _OTHER_LINE_COLOR,
    _REFERENCE_COLORS,
    _SEABORN_COLORS,
)
from tests.unit.report._figure_test_data import (
    DELTA,
    MINUS,
    VARIABLES_DF,
    grid_frame,
    histogram_frame,
    line_frame,
    metrics_frame,
    scalar_frame,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

#: A two-point "coastline", so the map tests do not depend on Natural Earth.
COAST: tuple[list, list] = ([0.0, 10.0, None], [0.0, 10.0, None])


@pytest.fixture(autouse=True)
def _small_coastline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_figures, "_COASTLINES", COAST)


def _axis_layout(fig: object, prefix: str) -> dict[str, dict]:
    """Return {axis_name: axis_dict} for all x or y axes of a figure."""
    layout = fig.layout.to_plotly_json()  # type: ignore[attr-defined]
    return {
        key: val for key, val in layout.items() if re.fullmatch(rf"{prefix}\d*", key)
    }


def _assert_all_axes_matched(fig: object) -> None:
    x_axes = _axis_layout(fig, "xaxis")
    y_axes = _axis_layout(fig, "yaxis")
    assert x_axes
    assert y_axes
    for name, ax in x_axes.items():
        assert ax.get("matches") == "x", f"{name} not matched"
    for name, ax in y_axes.items():
        assert ax.get("matches") == "y", f"{name} not matched"


def _map_df(datasets: dict[str, str]) -> pd.DataFrame:
    """Lat/lon grid rows for each dataset; datasets maps data_id → data_type."""
    rows = [
        {
            "latitude": lat,
            "longitude": lon,
            "tas": 280.0 + offset + lat / 10.0,
            "data_id": ds,
            "data_type": dtype,
        }
        for offset, (ds, dtype) in enumerate(datasets.items())
        for lat in (-30.0, 0.0, 30.0)
        for lon in (0.0, 90.0, 180.0, 270.0)
    ]
    return pd.DataFrame(rows)


def test_map_figures_bias_layout_syncs_all_panels() -> None:
    data_df = _map_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    figures = build_map_figures(data_df, VARIABLES_DF)
    fig = figures["tas"]
    # model | reference | bias columns
    assert len(_axis_layout(fig, "xaxis")) == 3
    _assert_all_axes_matched(fig)


def test_map_figures_put_model_left_reference_middle_bias_right() -> None:
    # _map_df offsets each dataset by its insertion order, so MODEL sits
    # exactly +1 K above ERA5 everywhere: the bias annotation is exact.
    data_df = _map_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    titles = [ann.text for ann in fig.layout.annotations if ann.text]
    assert len(titles) == 3
    assert "MODEL" in titles[0]
    assert "ERA5" not in titles[0]
    assert "ERA5" in titles[1]
    assert "MODEL" not in titles[1]
    assert f"MODEL</b> {MINUS} ERA5" in titles[2]
    assert "mean +1 K" in titles[2]

    # The titles could be swapped without the traces, or the reverse, so
    # check the drawn data by SCREEN POSITION: _map_df puts MODEL exactly
    # 1 K above ERA5.  fig.data is in insertion order, which a column swap
    # does not change, so order the panels by their x-axis domain instead.
    def _left_edge(trace: object) -> float:
        axis = getattr(trace, "xaxis", None) or "x"
        return fig.layout[f"xaxis{axis[1:]}"].domain[0]

    heatmaps = [tr for tr in fig.data if tr.type == "heatmap"]
    assert len(heatmaps) == 3
    panels = [np.asarray(tr.z, dtype=float) for tr in sorted(heatmaps, key=_left_edge)]
    assert np.allclose(panels[0] - panels[1], 1.0)  # left - middle = model - obs
    assert np.allclose(panels[2], 1.0)  # right column is the bias itself


def test_map_figures_no_reference_keeps_three_columns_with_placeholders() -> None:
    data_df = _map_df({"MODEL-A": "to_benchmark", "MODEL-B": "to_benchmark"})
    figures = build_map_figures(data_df, VARIABLES_DF)
    fig = figures["tas"]
    # one row per model: map | "no reference" | "no bias" placeholders
    assert len(_axis_layout(fig, "xaxis")) == 6
    assert sum(tr.type == "heatmap" for tr in fig.data) == 2
    notes = [a.text for a in fig.layout.annotations if a.xref != "paper"]
    assert notes == ["No reference data", "No bias: no reference data"] * 2
    _assert_all_axes_matched(fig)


def test_zonal_profile_figures_sync_all_panels() -> None:
    rows = [
        {
            "latitude": lat,
            "air_pressure": plev,
            "ta": 250.0 + offset + plev / 10000.0,
            "data_id": ds,
            "data_type": dtype,
        }
        for offset, (ds, dtype) in enumerate(
            {"ERA5": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for lat in (-30.0, 0.0, 30.0)
        for plev in (100000.0, 50000.0, 10000.0)
    ]
    figures = build_zonal_profile_figures(pd.DataFrame(rows), VARIABLES_DF)
    fig = figures["ta"]
    # reference | bias columns
    assert len(_axis_layout(fig, "xaxis")) == 2
    _assert_all_axes_matched(fig)


def test_qbo_figures_sync_heatmap_rows_only() -> None:
    times = pd.date_range("2000-01-01", periods=24, freq="MS")
    rows = [
        {
            "time": t,
            "air_pressure": plev,
            "ua": (-1.0) ** i + offset,
            "data_id": ds,
            "data_type": dtype,
        }
        for offset, (ds, dtype) in enumerate(
            {"ERA5": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for i, t in enumerate(times)
        for plev in (10000.0, 5000.0, 1000.0)
    ]
    figures = build_qbo_figures(pd.DataFrame(rows), VARIABLES_DF)
    fig = figures["ua"]
    x_axes = _axis_layout(fig, "xaxis")
    y_axes = _axis_layout(fig, "yaxis")
    # Subplot order: (1,1) heatmap 1 → x/y, (1,2) amplitude → x2/y2,
    # (2,1) heatmap 2 → x3/y3, (3,1) QBO index → x4/y4.
    assert set(x_axes) == {"xaxis", "xaxis2", "xaxis3", "xaxis4"}
    assert x_axes["xaxis3"].get("matches") == "x"
    assert y_axes["yaxis3"].get("matches") == "y"
    # Amplitude and index panels keep independent axes.
    for name in ("xaxis2", "xaxis4"):
        assert "matches" not in x_axes[name]
    for name in ("yaxis2", "yaxis4"):
        assert "matches" not in y_axes[name]


def _depth_profile_df(datasets: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "depth": depth,
                "ta": 20.0 + off - depth / 200.0,
                "data_id": ds,
                "data_type": dt,
            }
            for off, (ds, dt) in enumerate(datasets.items())
            for depth in (0.0, 100.0, 500.0, 1000.0, 2000.0)
        ],
    )


def test_depth_profile_detected_with_depth_as_coordinate() -> None:
    df = _depth_profile_df({"IAP": "reference", "MODEL": "to_benchmark"})
    assert detect_diag_type(df.columns.tolist()) == "DepthProfile"
    assert get_var_cols(df) == ["ta"]


def test_depth_profile_figures_profiles_plus_bias_panel_depth_downwards() -> None:
    df = _depth_profile_df({"IAP": "reference", "MODEL": "to_benchmark"})
    figures = build_depth_profile_figures(df, VARIABLES_DF)
    assert list(figures) == ["ta"]
    fig = figures["ta"]
    # Two profiles (model first, then reference) and one bias trace
    assert [trace.name for trace in fig.data] == ["MODEL", "IAP", "MODEL"]
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.yaxis2.autorange == "reversed"
    bias = fig.data[2]
    assert list(bias.y) == [0.0, 100.0, 500.0, 1000.0, 2000.0]
    assert all(abs(value - 1.0) < 1e-9 for value in bias.x)


def test_depth_profile_figures_without_reference_single_panel() -> None:
    df = _depth_profile_df({"MODEL": "to_benchmark"})
    fig = build_depth_profile_figures(df, VARIABLES_DF)["ta"]
    assert len(fig.data) == 1
    assert fig.layout.yaxis.autorange == "reversed"


# ---------------------------------------------------------------------------
# Helpers for the value-level tests below
# ---------------------------------------------------------------------------

NO_VARIABLES = pd.DataFrame(columns=["id", "long_name", "units"])
TAS_TITLE = "<b>Near-Surface Air Temperature</b>  [K]"


def _heatmaps(fig: go.Figure) -> list[go.Heatmap]:
    return [tr for tr in fig.data if tr.type == "heatmap"]


def _panel(fig: go.Figure, yaxis: str | None) -> list[go.Scatter]:
    """Scatter traces drawn on one y-axis (None/"y" = main, "y2" = bias)."""
    wanted = (None, "y") if yaxis in (None, "y") else (yaxis,)
    return [tr for tr in fig.data if tr.type == "scatter" and tr.yaxis in wanted]


def _values(seq: object) -> list[float]:
    return np.asarray(seq, dtype=float).tolist()


def _same_x(trace: go.Scatter, expected: Sequence[object]) -> bool:
    return pd.Index(trace.x).equals(pd.Index(expected))


def _titles(fig: go.Figure) -> list[str]:
    """Subplot titles (paper-anchored annotations), in subplot order."""
    return [a.text for a in fig.layout.annotations if a.xref == "paper"]


def _layout(fig: go.Figure) -> dict:
    return fig.layout.to_plotly_json()


# ---------------------------------------------------------------------------
# Coastlines
# ---------------------------------------------------------------------------


class _DegenerateGeometry:
    """A coastline piece that collapses to a single point when simplified."""

    coords = ((7.0, 7.0),)

    def simplify(self, _tolerance: float, **_kwargs: object) -> _DegenerateGeometry:
        return self


def test_extract_coastlines_flattens_geometries_with_none_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import cartopy.feature as cfeature  # noqa: PLC0415
    from shapely.geometry import LineString, MultiLineString  # noqa: PLC0415

    class _Coast:
        def geometries(self) -> list[object]:
            return [
                MultiLineString([[(0, 0), (1, 1), (2, 0)], [(5, 5), (6, 6)]]),
                LineString([(10, 10), (11, 10)]),
                _DegenerateGeometry(),
            ]

    monkeypatch.setattr(cfeature, "COASTLINE", _Coast())
    lons, lats = _extract_coastlines()
    # every segment ends with a None break; the one-point piece is dropped
    assert lons == [0, 1, 2, None, 5, 6, None, 10, 11, None]
    assert lats == [0, 1, 0, None, 5, 6, None, 10, 10, None]

    # a coarser tolerance removes the vertex that deviates by only 1 degree
    lons, lats = _extract_coastlines(simplify_deg=2.0)
    assert lons == [0, 2, None, 5, 6, None, 10, 11, None]


def test_extract_coastlines_without_cartopy_returns_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "cartopy.feature", None)
    assert _extract_coastlines() == ([], [])


def test_coastlines_are_extracted_once_and_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []

    def _fake_extract() -> tuple[list, list]:
        calls.append(1)
        return [1.0, 2.0, None], [3.0, 4.0, None]

    monkeypatch.setattr(_figures, "_COASTLINES", None)
    monkeypatch.setattr(_figures, "_extract_coastlines", _fake_extract)
    assert _figures._coastlines() == ([1.0, 2.0, None], [3.0, 4.0, None])
    assert _figures._coastlines() == ([1.0, 2.0, None], [3.0, 4.0, None])
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# 1-D builders: TimeSeries, AnnualCycle, DiurnalCycle, ZonalLine
# ---------------------------------------------------------------------------

YEARS = [pd.Timestamp(f"{year}-07-01") for year in range(2000, 2006)]

#: builder, coordinate column, six coordinate values, x-axis title, line mode
LINE_CASES = [
    pytest.param(build_timeseries_figures, "time", YEARS, "Date", "lines", id="time"),
    pytest.param(
        build_annual_cycle_figures,
        "month_number",
        [1, 2, 3, 4, 5, 6],
        "Month",
        "lines+markers",
        id="annual",
    ),
    pytest.param(
        build_diurnal_cycle_figures,
        "hour",
        [0, 3, 6, 9, 12, 15],
        "Hour",
        "lines+markers",
        id="diurnal",
    ),
    pytest.param(
        build_zonal_line_figures,
        "latitude",
        [-60.0, -30.0, 0.0, 30.0, 60.0, 90.0],
        "Latitude (°)",
        "lines",
        id="zonal",
    ),
]
line_cases = pytest.mark.parametrize(
    ("builder", "coord", "xs", "x_title", "mode"),
    LINE_CASES,
)


@line_cases
def test_line_figures_overlay_datasets_and_plot_bias_below(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    xs = xs[:3]
    data_df = line_frame(
        coord,
        xs,
        {
            "ERA5": ("reference", [1, 2, 3]),
            "CMIP6-X": ("other", [0, 0, 0]),
            "MODEL": ("to_benchmark", [2, 4, 6]),
        },
    )
    figures = builder(data_df, VARIABLES_DF)
    assert list(figures) == ["tas"]
    fig = figures["tas"]

    # main panel: benchmarked model first, then the reference, then the rest
    main = _panel(fig, "y")
    assert [tr.name for tr in main] == ["MODEL", "ERA5", "CMIP6-X"]
    assert [_values(tr.y) for tr in main] == [[2, 4, 6], [1, 2, 3], [0, 0, 0]]
    assert all(_same_x(tr, xs) for tr in main)
    assert {tr.mode for tr in main} == {mode}

    # bias panel: every non-reference dataset minus the reference
    bias = _panel(fig, "y2")
    assert [tr.name for tr in bias] == ["MODEL", "CMIP6-X"]
    assert [_values(tr.y) for tr in bias] == [[1, 2, 3], [-1, -2, -3]]
    assert all(_same_x(tr, xs) for tr in bias)
    assert len(fig.data) == 5
    assert f"MODEL {MINUS} ERA5" in bias[0].hovertemplate
    assert f"{DELTA}tas" in bias[0].hovertemplate

    # a dataset keeps one legend group and one line style in both panels
    for top, bottom in zip(main[::2], bias, strict=True):
        assert top.legendgroup == bottom.legendgroup == top.name
        assert top.line == bottom.line

    # labels come from the variables table
    assert fig.layout.title.text == TAS_TITLE
    assert fig.layout.yaxis.title.text == "K"
    assert fig.layout.yaxis2.title.text == f"{DELTA}K"
    assert fig.layout.xaxis.title.text is None
    assert fig.layout.xaxis2.title.text == x_title
    assert _titles(fig) == [f"Bias (dataset {MINUS} ERA5)"]
    zero_lines = [s for s in fig.layout.shapes if s.yref == "y2" and s.y0 == 0]
    assert len(zero_lines) == 1
    assert zero_lines[0].y1 == 0
    assert zero_lines[0].line.dash == "dot"


@line_cases
def test_line_figures_style_each_data_type(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(
        coord,
        xs[:2],
        {
            "ERA5": ("reference", [1, 2]),
            "HadCRUT5": ("reference", [1, 2]),
            "O1": ("other", [0, 0]),
            "O2": ("other", [0, 0]),
            "MODEL": ("to_benchmark", [2, 4]),
        },
    )
    fig = builder(data_df, VARIABLES_DF)["tas"]
    traces = {tr.name: tr for tr in fig.data}
    # two references: no single dataset to take the bias against
    assert list(traces) == ["MODEL", "ERA5", "HadCRUT5", "O1", "O2"]
    assert "yaxis2" not in _layout(fig)

    model = traces["MODEL"]
    assert model.line.color == _SEABORN_COLORS[0]
    assert (model.line.dash, model.line.width) == ("solid", 2.6)
    assert model.meta == {"role": "to_benchmark"}
    for i, name in enumerate(("ERA5", "HadCRUT5")):
        ref = traces[name]
        assert ref.line.color == _REFERENCE_COLORS[i]
        assert (ref.line.dash, ref.line.width) == ("solid", 2.2)
        assert ref.meta == {"role": "reference"}
    for i, name in enumerate(("O1", "O2")):
        other = traces[name]
        assert other.line.color == _OTHER_COLORS[i]
        assert (other.line.dash, other.line.width) == (_OTHER_DASHES[i], 1.5)
        assert other.meta == {"role": "other"}
    # the benchmarked model is drawn above the references, others below
    assert model.zorder > traces["ERA5"].zorder > traces["O1"].zorder


@line_cases
def test_line_figures_without_reference_have_a_single_panel(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(
        coord,
        xs[:3],
        {"MODEL": ("to_benchmark", [2, 4, 6]), "O1": ("other", [1, 1, 1])},
    )
    fig = builder(data_df, VARIABLES_DF)["tas"]
    assert [tr.name for tr in fig.data] == ["MODEL", "O1"]
    assert {tr.yaxis for tr in fig.data} == {None}
    assert "yaxis2" not in _layout(fig)
    assert _titles(fig) == []
    assert fig.layout.xaxis.title.text == x_title
    assert fig.layout.yaxis.title.text == "K"
    assert fig.layout.title.text == TAS_TITLE


@line_cases
def test_line_figures_take_the_reference_from_the_metrics_table(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(
        coord,
        xs[:2],
        {
            "ERA5": ("reference", [1, 2]),
            "HadCRUT5": ("reference", [3, 5]),
            "MODEL": ("to_benchmark", [4, 4]),
        },
    )
    metrics_df = metrics_frame([("tas", "MODEL", "HadCRUT5", 1.0)])
    fig = builder(data_df, VARIABLES_DF, metrics_df)["tas"]
    assert _titles(fig) == [f"Bias (dataset {MINUS} HadCRUT5)"]
    bias = {tr.name: _values(tr.y) for tr in _panel(fig, "y2")}
    assert bias == {"MODEL": [1, -1], "ERA5": [-2, -3]}

    # an empty metrics table falls back to the data_type column: two
    # references, so no bias panel
    fig = builder(data_df, VARIABLES_DF, metrics_df.iloc[0:0])["tas"]
    assert "yaxis2" not in _layout(fig)
    assert len(fig.data) == 3


@line_cases
def test_line_figures_skip_variables_and_datasets_without_data(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(
        coord,
        xs[:2],
        {
            "ERA5": ("reference", [1, 2]),
            "MODEL": ("to_benchmark", [2, 4]),
            "GAPPY": ("other", [None, None]),
        },
    )
    data_df["pr"] = np.nan  # no data at all
    is_model = data_df["data_id"] == "MODEL"
    data_df["ua"] = np.where(is_model, 5.0, np.nan)  # model only
    data_df["ta"] = np.where(data_df["data_id"] == "ERA5", 7.0, np.nan)  # ref only

    figures = builder(data_df, VARIABLES_DF)
    assert list(figures) == ["tas", "ua", "ta"]
    # no reference values for ua: just the model line, no bias panel
    assert [tr.name for tr in figures["ua"].data] == ["MODEL"]
    assert "yaxis2" not in _layout(figures["ua"])
    assert figures["ua"].layout.yaxis.title.text == "m s-1"
    # nothing to compare with the reference for ta
    assert [tr.name for tr in figures["ta"].data] == ["ERA5"]
    assert "yaxis2" not in _layout(figures["ta"])
    # tas gets both panels, without the dataset that has no tas values
    assert [tr.name for tr in _panel(figures["tas"], "y")] == ["MODEL", "ERA5"]
    assert [tr.name for tr in _panel(figures["tas"], "y2")] == ["MODEL"]


@line_cases
def test_line_figures_draw_no_bias_where_dataset_and_reference_do_not_overlap(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    ref = line_frame(coord, xs[:3], {"ERA5": ("reference", [1, 2, 3])})
    # MODEL shares only xs[2] with the reference, OTHER nothing at all
    model = line_frame(coord, xs[2:5], {"MODEL": ("to_benchmark", [10, 20, 30])})
    other = line_frame(coord, xs[3:6], {"OTHER": ("other", [5, 5, 5])})
    fig = builder(pd.concat([ref, model, other], ignore_index=True), VARIABLES_DF)[
        "tas"
    ]
    assert [tr.name for tr in _panel(fig, "y")] == ["MODEL", "ERA5", "OTHER"]
    (bias,) = _panel(fig, "y2")
    assert bias.name == "MODEL"
    assert _same_x(bias, xs[2:3])
    assert _values(bias.y) == [7]


@line_cases
def test_line_figures_drop_undefined_bias_values(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    # inf - inf is undefined: nothing to draw for that dataset
    data_df = line_frame(
        coord,
        xs[:2],
        {
            "ERA5": ("reference", [np.inf, np.inf]),
            "MODEL": ("to_benchmark", [np.inf, np.inf]),
        },
    )
    fig = builder(data_df, VARIABLES_DF)["tas"]
    assert [tr.name for tr in _panel(fig, "y")] == ["MODEL", "ERA5"]
    assert _panel(fig, "y2") == []


@line_cases
def test_line_figures_fall_back_to_the_variable_id_without_metadata(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(coord, xs[:3], {"MODEL": ("to_benchmark", [2, 4, 6])})
    fig = builder(data_df, NO_VARIABLES)["tas"]
    assert fig.layout.title.text == "<b>tas</b>"
    assert fig.layout.yaxis.title.text == ""


@line_cases
def test_line_figures_mark_the_reasonable_range(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(coord, xs[:3], {"MODEL": ("to_benchmark", [2, 4, 6])})

    def _guides(variables_df: pd.DataFrame) -> list[float]:
        fig = builder(data_df, variables_df)["tas"]
        return [s.y0 for s in fig.layout.shapes if s.line.dash == "dash"]

    variables_df = VARIABLES_DF.assign(reasonable_min=1.5, reasonable_max=np.nan)
    assert _guides(variables_df) == [1.5]
    variables_df = VARIABLES_DF.assign(reasonable_min=1.5, reasonable_max=9.0)
    assert _guides(variables_df) == [1.5, 9.0]
    assert _guides(VARIABLES_DF) == []


def test_timeseries_of_a_column_missing_in_the_variables_table() -> None:
    """E.g. PrecipitationStatistics: several columns for each variable."""
    data_df = pd.DataFrame(
        {
            "data_id": ["MODEL"] * 3,
            "data_type": ["to_benchmark"] * 3,
            "time": pd.date_range("2000-07-01", periods=3, freq="YS-JUL"),
            "pr_tropics_sdii_ann": [5.0, 6.0, 7.0],
        },
    )
    variables_df = pd.DataFrame(
        {
            "id": ["pr_tropics"],
            "long_name": ["Precipitation"],
            "units": ["mm day-1"],
            "reasonable_min": [0.0],
            "reasonable_max": [20.0],
        },
    )
    figures = build_timeseries_figures(data_df, variables_df)
    assert list(figures) == ["pr_tropics_sdii_ann"]


def test_timeseries_few_time_steps_get_markers() -> None:
    data_df = line_frame(
        "time",
        YEARS[:2],
        {"ERA5": ("reference", [1, 2]), "MODEL": ("to_benchmark", [2, 4])},
    )
    fig = build_timeseries_figures(data_df, VARIABLES_DF)["tas"]
    assert {tr.mode for tr in fig.data} == {"lines+markers"}
    assert fig.layout.height == 580
    alone = data_df[data_df["data_id"] == "MODEL"]
    assert build_timeseries_figures(alone, VARIABLES_DF)["tas"].layout.height == 440


def test_timeseries_sorts_rows_by_time() -> None:
    data_df = line_frame(
        "time",
        [YEARS[2], YEARS[0], YEARS[1]],
        {"MODEL": ("to_benchmark", [3, 1, 2])},
    )
    (trace,) = build_timeseries_figures(data_df, VARIABLES_DF)["tas"].data
    assert _same_x(trace, YEARS[:3])
    assert _values(trace.y) == [1, 2, 3]


def test_annual_cycle_averages_duplicate_months_and_labels_them() -> None:
    data_df = line_frame(
        "month_number",
        [2, 1, 1],
        {"ERA5": ("reference", [5, 1, 3]), "MODEL": ("to_benchmark", [6, 4, 4])},
    )
    fig = build_annual_cycle_figures(data_df, VARIABLES_DF)["tas"]
    model, ref = _panel(fig, "y")
    assert list(ref.x) == [1, 2]
    assert _values(ref.y) == [2, 5]
    assert _values(model.y) == [4, 6]
    (bias,) = _panel(fig, "y2")
    assert _values(bias.y) == [2, 1]
    for axis in (fig.layout.xaxis, fig.layout.xaxis2):
        assert list(axis.tickvals) == list(range(1, 13))
        assert list(axis.ticktext)[:3] == ["Jan", "Feb", "Mar"]
        assert axis.ticktext[-1] == "Dec"
    assert fig.layout.height == 560
    assert "Month" in model.hovertemplate


def test_diurnal_cycle_averages_duplicate_hours_and_ticks_every_hour() -> None:
    data_df = line_frame(
        "hour",
        [12, 0, 0],
        {"MODEL": ("to_benchmark", [6, 4, 2])},
    )
    fig = build_diurnal_cycle_figures(data_df, VARIABLES_DF)["tas"]
    (model,) = fig.data
    assert list(model.x) == [0, 12]
    assert _values(model.y) == [3, 6]
    assert list(fig.layout.xaxis.tickvals) == list(range(24))
    assert list(fig.layout.xaxis.ticktext) == list(range(24))
    assert fig.layout.height == 420
    assert "Hour" in model.hovertemplate


def test_zonal_line_averages_duplicate_latitudes_and_marks_the_tropics() -> None:
    data_df = line_frame(
        "latitude",
        [30.0, -30.0, -30.0],
        {"MODEL": ("to_benchmark", [6, 4, 2])},
    )
    fig = build_zonal_line_figures(data_df, VARIABLES_DF)["tas"]
    (model,) = fig.data
    assert list(model.x) == [-30.0, 30.0]
    assert _values(model.y) == [3, 6]
    assert sorted(s.x0 for s in fig.layout.shapes) == [-23.5, 0, 23.5]
    assert {a.text for a in fig.layout.annotations} == {
        "Equator",
        "N Tropic",
        "S Tropic",
    }
    assert list(fig.layout.xaxis.ticktext)[:2] == ["90°S", "60°S"]


def _zonal_bias_figure() -> go.Figure:
    data_df = line_frame(
        "latitude",
        [-30.0, 30.0],
        {"ERA5": ("reference", [1, 2]), "MODEL": ("to_benchmark", [2, 4])},
    )
    return build_zonal_line_figures(data_df, VARIABLES_DF)["tas"]


def test_zonal_line_with_bias_panel_keeps_the_labelled_guides_on_top() -> None:
    fig = _zonal_bias_figure()
    main_guides = [s for s in fig.layout.shapes if s.x0 == s.x1 and s.xref == "x"]
    assert sorted(s.x0 for s in main_guides) == [-23.5, 0, 23.5]
    labels = [a.text for a in fig.layout.annotations if a.xref != "paper"]
    assert sorted(labels) == ["Equator", "N Tropic", "S Tropic"]
    assert list(fig.layout.xaxis2.tickvals) == [-90, -60, -30, 0, 30, 60, 90]
    assert fig.layout.xaxis2.ticktext[0] == "90\u00b0S"
    assert fig.layout.height == 560


def test_zonal_line_repeats_the_guides_in_the_bias_panel() -> None:
    fig = _zonal_bias_figure()
    bias_guides = [s for s in fig.layout.shapes if s.x0 == s.x1 and s.xref == "x2"]
    assert sorted(s.x0 for s in bias_guides) == [-23.5, 0, 23.5]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "_plot_hlines runs right after make_subplots, before any trace exists; "
        "Plotly's add_hline skips empty subplots, so the reasonable_min/max "
        "guides are silently dropped whenever a figure has a bias panel"
    ),
)
@line_cases
def test_line_figures_mark_the_reasonable_range_next_to_a_bias_panel(
    builder: Callable[..., dict[str, go.Figure]],
    coord: str,
    xs: list,
    x_title: str,
    mode: str,
) -> None:
    data_df = line_frame(
        coord,
        xs[:2],
        {"ERA5": ("reference", [1, 2]), "MODEL": ("to_benchmark", [2, 4])},
    )
    variables_df = VARIABLES_DF.assign(reasonable_min=1.5, reasonable_max=9.0)
    fig = builder(data_df, variables_df)["tas"]
    guides = [s for s in fig.layout.shapes if s.line.dash == "dash"]
    assert [(s.yref, s.y0) for s in guides] == [("y", 1.5), ("y", 9.0)]


def test_get_line_properties_cycles_through_the_palettes() -> None:
    n_ref, n_model = len(_REFERENCE_COLORS), len(_SEABORN_COLORS)
    assert (
        _get_line_properties("reference", n_ref)["line"]["color"]
        == (_REFERENCE_COLORS[0])
    )
    assert (
        _get_line_properties("to_benchmark", n_model + 1)["line"]["color"]
        == (_SEABORN_COLORS[1])
    )
    # colour and dash cycles have different lengths: the pairs stay distinct
    pairs = {
        (p["line"]["color"], p["line"]["dash"])
        for p in (_get_line_properties("other", i) for i in range(30))
    }
    assert len(pairs) == 30
    # anything that is not a model or a reference is a compared dataset
    assert _get_line_properties("unknown", 0) == _get_line_properties("other", 0)


# ---------------------------------------------------------------------------
# Map
# ---------------------------------------------------------------------------

LATS = [-30.0, 0.0, 30.0]
LONS = [0.0, 90.0, 180.0, 270.0]
FIELD = np.arange(12.0).reshape(3, 4)


def _map_frame(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame("latitude", LATS, "longitude", LONS, datasets)


def test_map_panels_hold_model_reference_and_bias_values() -> None:
    bias = np.array([[1.0, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3]])
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + bias)},
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    model, ref, diff = _heatmaps(fig)
    assert [tr.name for tr in (model, ref, diff)] == [
        "MODEL",
        "ERA5",
        f"MODEL {MINUS} ERA5",
    ]
    # longitudes above 180 wrap to the western hemisphere: 270E is drawn first
    wrapped = [3, 0, 1, 2]
    for trace in (model, ref, diff):
        assert list(trace.x) == [-90.0, 0.0, 90.0, 180.0]
        assert list(trace.y) == LATS
    np.testing.assert_allclose(ref.z, FIELD[:, wrapped])
    np.testing.assert_allclose(model.z, (FIELD + bias)[:, wrapped])
    np.testing.assert_allclose(diff.z, bias)

    # model and reference share the colour range of the data (2nd to 98th
    # percentile); the bias range is symmetric about zero
    lo, hi = np.quantile(data_df["tas"], [0.02, 0.98])
    for trace in (model, ref):
        assert (trace.zmin, trace.zmax) == pytest.approx((lo, hi))
    bias_abs = np.percentile(bias, 98)
    assert (diff.zmin, diff.zmax) == pytest.approx((-bias_abs, bias_abs))

    # one colorbar for the data panels, one for the bias, labelled with units
    assert [tr.showscale for tr in (model, ref, diff)] == [False, True, True]
    assert ref.colorbar.title.text == "K"
    assert diff.colorbar.title.text == f"{DELTA}K"
    assert "<b>tas</b>: %{z:.4g} K" in model.hovertemplate
    assert fig.layout.title.text == TAS_TITLE
    assert fig.layout.showlegend is False

    # every panel carries the coastline
    coasts = [tr for tr in fig.data if tr.type == "scatter"]
    assert len(coasts) == 3
    assert all(list(tr.x) == COAST[0] and list(tr.y) == COAST[1] for tr in coasts)

    # the reference title is highlighted, the others are not
    colours = {a.text: a.font.color for a in fig.layout.annotations}
    assert colours["<b>ERA5</b>"] == "#a07000"
    assert colours["<b>MODEL</b>"] == "#333"


def test_map_describes_its_grid_for_the_responsive_layout() -> None:
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    meta = fig.layout.meta["responsive"]
    assert (meta["rows"], meta["cols"], meta["aspect"]) == (1, 3, 0.5)
    assert [(p["x"], p["y"], p["row"], p["col"]) for p in meta["panels"]] == [
        ("xaxis", "yaxis", 1, 1),
        ("xaxis2", "yaxis2", 1, 2),
        ("xaxis3", "yaxis3", 1, 3),
    ]
    panel_titles = [fig.layout.annotations[p["ann"]].text for p in meta["panels"]]
    assert panel_titles[:2] == ["<b>MODEL</b>", "<b>ERA5</b>"]
    assert panel_titles[2].startswith(f"<b>MODEL</b> {MINUS} ERA5")
    # the colorbar-bearing traces: reference panel and bias panel
    assert [fig.data[i].name for i in meta["colorbars"]] == [
        "ERA5",
        f"MODEL {MINUS} ERA5",
    ]
    assert meta["wideMinWidth"] == 3 * 250 + 190
    assert meta["marginWide"]["r"] == 125
    assert json.loads(fig.to_json())["layout"]["meta"]["responsive"] == meta


def test_map_several_references_are_shown_and_averaged() -> None:
    data_df = _map_frame(
        {
            "OBS-A": ("reference", FIELD),
            "OBS-B": ("reference", FIELD + 2),
            "MODEL": ("to_benchmark", FIELD + 4),
        },
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    maps = _heatmaps(fig)
    mean_label = "Multi-obs mean"
    assert [tr.name for tr in maps] == [
        "OBS-A",
        "OBS-B",
        "MODEL",
        mean_label,
        f"MODEL {MINUS} {mean_label}",
    ]
    wrapped = [3, 0, 1, 2]
    np.testing.assert_allclose(maps[3].z, (FIELD + 1)[:, wrapped])
    np.testing.assert_allclose(maps[4].z, np.full((3, 4), 3.0))
    assert (maps[4].zmin, maps[4].zmax) == (-3.0, 3.0)
    assert [tr.showscale for tr in maps] == [True, False, False, False, True]

    titles = _titles(fig)
    assert titles[:4] == [
        "<b>OBS-A</b>",
        "<b>OBS-B</b>",
        "<b>MODEL</b>",
        f"<b>{mean_label}</b>",
    ]
    assert titles[4].startswith(f"<b>MODEL</b> {MINUS} {mean_label}")
    assert "mean +3 K" in titles[4]
    gold = [a.text for a in fig.layout.annotations if a.font.color == "#a07000"]
    assert gold == ["<b>OBS-A</b>", "<b>OBS-B</b>", f"<b>{mean_label}</b>"]

    # 2 x 3 grid with the unused cell of the reference row left out
    meta = fig.layout.meta["responsive"]
    assert (meta["rows"], meta["cols"]) == (2, 3)
    assert [(p["row"], p["col"]) for p in meta["panels"]] == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
        (2, 3),
    ]
    _assert_all_axes_matched(fig)


def test_map_metrics_table_names_the_reference() -> None:
    data_df = _map_frame(
        {
            "OBS-A": ("reference", FIELD),
            "OBS-B": ("reference", FIELD + 2),
            "MODEL": ("to_benchmark", FIELD + 4),
        },
    )
    metrics_df = metrics_frame([("tas", "MODEL", "OBS-B", 2.0)])
    fig = build_map_figures(data_df, VARIABLES_DF, metrics_df)["tas"]
    by_name = {tr.name: tr for tr in _heatmaps(fig)}
    # OBS-A is not the reference of this diagnostic: it is compared like a model
    assert list(by_name) == [
        "MODEL",
        "OBS-B",
        f"MODEL {MINUS} OBS-B",
        "OBS-A",
        f"OBS-A {MINUS} OBS-B",
    ]
    assert _titles(fig)[3:5] == ["<b>OBS-A</b>", "<b>OBS-B</b>"]
    np.testing.assert_allclose(by_name[f"MODEL {MINUS} OBS-B"].z, 2.0)
    np.testing.assert_allclose(by_name[f"OBS-A {MINUS} OBS-B"].z, -2.0)


def test_map_only_references_are_drawn_as_a_plain_grid() -> None:
    data_df = _map_frame(
        {"OBS-A": ("reference", FIELD), "OBS-B": ("reference", FIELD + 2)},
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    maps = _heatmaps(fig)
    assert [tr.name for tr in maps] == ["OBS-A", "OBS-B"]
    assert [tr.showscale for tr in maps] == [True, False]
    assert _titles(fig) == ["OBS-A", "OBS-B"]
    assert {a.font.color for a in fig.layout.annotations} == {"#333"}
    assert fig.layout.meta["responsive"]["marginWide"]["r"] == 75


def test_map_identical_model_and_reference_get_a_unit_bias_range() -> None:
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD)},
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    diff = _heatmaps(fig)[2]
    np.testing.assert_allclose(diff.z, 0.0)
    assert (diff.zmin, diff.zmax) == (-1.0, 1.0)
    assert "mean +0 K" in _titles(fig)[2]


def test_map_without_common_grid_points_has_no_bias_panel() -> None:
    ref = grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"ERA5": ("reference", FIELD)},
    )
    model = grid_frame(
        "latitude",
        [-45.0, 15.0, 45.0],
        "longitude",
        LONS,
        {"MODEL": ("to_benchmark", FIELD)},
    )
    fig = build_map_figures(pd.concat([ref, model]), VARIABLES_DF)["tas"]
    assert [tr.name for tr in _heatmaps(fig)] == ["MODEL", "ERA5"]
    # three columns stay; the bias title carries no mean
    titles = _titles(fig)
    assert titles[2] == f"<b>MODEL</b> {MINUS} ERA5"


def test_map_skips_variables_without_data_and_handles_several() -> None:
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    data_df["pr"] = data_df["tas"] * 2
    data_df["ua"] = np.nan
    figures = build_map_figures(data_df, VARIABLES_DF)
    assert list(figures) == ["tas", "pr"]
    assert figures["pr"].layout.title.text == "<b>Precipitation</b>  [mm day-1]"
    np.testing.assert_allclose(_heatmaps(figures["pr"])[2].z, 2.0)
    assert _heatmaps(figures["pr"])[1].colorbar.title.text == "mm day-1"


def test_map_without_coastline_data_draws_only_heatmaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_figures, "_COASTLINES", ([], []))
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    assert [tr.type for tr in fig.data] == ["heatmap"] * 3


def _without_latitudes(data_df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Blank the latitudes of one dataset: it has values but no usable grid."""
    data_df = data_df.copy()
    data_df.loc[data_df["data_id"] == dataset, "latitude"] = np.nan
    return data_df


def test_map_model_without_grid_leaves_its_panels_empty() -> None:
    data_df = _without_latitudes(
        _map_frame(
            {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
        ),
        "MODEL",
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    assert [tr.name for tr in _heatmaps(fig)] == ["ERA5"]
    assert _titles(fig) == [
        "<b>MODEL</b>",
        "<b>ERA5</b>",
        f"<b>MODEL</b> {MINUS} ERA5",
    ]


def test_map_reference_without_grid_is_left_out_of_the_reference_mean() -> None:
    data_df = _without_latitudes(
        _map_frame(
            {
                "OBS-A": ("reference", FIELD),
                "OBS-B": ("reference", FIELD + 2),
                "MODEL": ("to_benchmark", FIELD + 4),
            },
        ),
        "OBS-B",
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    maps = _heatmaps(fig)
    assert [tr.name for tr in maps] == [
        "OBS-A",
        "MODEL",
        "OBS-A",
        f"MODEL {MINUS} OBS-A",
    ]
    np.testing.assert_allclose(maps[3].z, 4.0)

    # and in a references-only grid its cell stays empty
    refs_only = data_df[data_df["data_id"] != "MODEL"]
    fig = build_map_figures(refs_only, VARIABLES_DF)["tas"]
    assert [tr.name for tr in _heatmaps(fig)] == ["OBS-A"]
    assert _titles(fig) == ["OBS-A", "OBS-B"]


def test_map_model_without_grid_and_no_reference_shows_placeholders_only() -> None:
    data_df = _without_latitudes(
        _map_frame({"MODEL": ("to_benchmark", FIELD)}),
        "MODEL",
    )
    fig = build_map_figures(data_df, VARIABLES_DF)["tas"]
    assert _heatmaps(fig) == []
    notes = [a.text for a in fig.layout.annotations if a.xref != "paper"]
    assert notes == ["No reference data", "No bias: no reference data"]


# ---------------------------------------------------------------------------
# ZonalProfile
# ---------------------------------------------------------------------------

PLEVS = [100000.0, 50000.0]  # Pa
PROFILE = np.array([[1.0, 2, 3], [4, 5, 6]])  # [pressure, latitude]
PROFILE_BIAS = np.array([[1.0, 1, 1], [3, 3, 3]])


def _profile_frame(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame("air_pressure", PLEVS, "latitude", LATS, datasets, var="ta")


def test_zonal_profile_panels_hold_reference_and_bias_values() -> None:
    data_df = _profile_frame(
        {
            "ERA5": ("reference", PROFILE),
            "MODEL": ("to_benchmark", PROFILE + PROFILE_BIAS),
        },
    )
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    ref, diff = _heatmaps(fig)
    assert len(fig.data) == 2
    assert (ref.name, diff.name) == ("ERA5", f"MODEL {MINUS} ERA5")
    # pressure is shown in hPa, ascending; latitude on x
    for trace in (ref, diff):
        assert list(trace.y) == [500.0, 1000.0]
        assert list(trace.x) == LATS
    np.testing.assert_allclose(ref.z, PROFILE[::-1])
    np.testing.assert_allclose(diff.z, PROFILE_BIAS[::-1])
    lo, hi = np.quantile(data_df["ta"], [0.02, 0.98])
    assert (ref.zmin, ref.zmax) == pytest.approx((lo, hi))
    assert (diff.zmin, diff.zmax) == pytest.approx((-3.0, 3.0))
    assert ref.colorbar.title.text == "K"
    assert diff.colorbar.title.text == f"{DELTA}K"
    assert "pressure: %{y:.0f} hPa" in ref.hovertemplate

    assert fig.layout.title.text == "<b>Air Temperature</b>  [K]"
    assert fig.layout.height == 520
    for axis in (fig.layout.yaxis, fig.layout.yaxis2):
        assert (axis.type, axis.autorange) == ("log", "reversed")
    assert fig.layout.yaxis.title.text == "Pressure (hPa)"
    assert fig.layout.yaxis2.title.text == ""
    assert fig.layout.xaxis.title.text == "Latitude"
    colours = {a.text: a.font.color for a in fig.layout.annotations}
    assert colours == {
        "<b>ERA5</b>": "#a07000",
        f"<b>MODEL</b> {MINUS} ERA5": "#333",
    }


def test_zonal_profile_one_row_per_model_on_a_shared_bias_range() -> None:
    data_df = _profile_frame(
        {
            "ERA5": ("reference", PROFILE),
            "M1": ("to_benchmark", PROFILE + 1),
            "M2": ("to_benchmark", PROFILE - 4),
        },
    )
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    maps = _heatmaps(fig)
    assert [tr.name for tr in maps] == [
        "ERA5",
        f"M1 {MINUS} ERA5",
        "ERA5",
        f"M2 {MINUS} ERA5",
    ]
    assert [tr.showscale for tr in maps] == [True, True, False, False]
    np.testing.assert_allclose(maps[1].z, 1.0)
    np.testing.assert_allclose(maps[3].z, -4.0)
    assert {(tr.zmin, tr.zmax) for tr in maps[1::2]} == {(-4.0, 4.0)}
    assert fig.layout.height == 400 * 2 + 120
    # only the bottom row names the x-axis
    assert fig.layout.xaxis.title.text == ""
    assert fig.layout.xaxis3.title.text == "Latitude"
    _assert_all_axes_matched(fig)


def test_zonal_profile_averages_several_references() -> None:
    data_df = _profile_frame(
        {
            "OBS-A": ("reference", PROFILE),
            "OBS-B": ("reference", PROFILE + 2),
            "MODEL": ("to_benchmark", PROFILE + 4),
        },
    )
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    ref, diff = _heatmaps(fig)
    assert (ref.name, diff.name) == (
        "Multi-obs mean",
        f"MODEL {MINUS} Multi-obs mean",
    )
    np.testing.assert_allclose(ref.z, (PROFILE + 1)[::-1])
    np.testing.assert_allclose(diff.z, 3.0)


def test_zonal_profile_without_reference_is_a_grid_of_datasets() -> None:
    data_df = _profile_frame(
        {f"M{i}": ("to_benchmark", PROFILE + i) for i in range(4)},
    )
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    maps = _heatmaps(fig)
    assert [tr.name for tr in maps] == ["M0", "M1", "M2", "M3"]
    assert [tr.showscale for tr in maps] == [True, False, False, False]
    np.testing.assert_allclose(maps[2].z, (PROFILE + 2)[::-1])
    assert _titles(fig) == ["M0", "M1", "M2", "M3"]
    # 2 x 3 grid: the fourth dataset starts the second row
    assert (maps[3].xaxis, maps[3].yaxis) == ("x4", "y4")
    assert fig.layout.yaxis4.title.text == "Pressure (hPa)"
    assert fig.layout.xaxis4.title.text == "Latitude"
    assert fig.layout.xaxis.title.text == ""
    assert {a.font.color for a in fig.layout.annotations} == {"#333"}


def test_zonal_profile_identical_model_and_reference_get_a_unit_bias_range() -> None:
    data_df = _profile_frame(
        {"ERA5": ("reference", PROFILE), "MODEL": ("to_benchmark", PROFILE)},
    )
    diff = _heatmaps(build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"])[1]
    assert (diff.zmin, diff.zmax) == (-1.0, 1.0)


def test_zonal_profile_without_common_grid_points_has_no_bias_panel() -> None:
    ref = _profile_frame({"ERA5": ("reference", PROFILE)})
    model = grid_frame(
        "air_pressure",
        PLEVS,
        "latitude",
        [-45.0, 15.0, 45.0],
        {"MODEL": ("to_benchmark", PROFILE)},
        var="ta",
    )
    fig = build_zonal_profile_figures(pd.concat([ref, model]), VARIABLES_DF)["ta"]
    assert [tr.name for tr in _heatmaps(fig)] == ["ERA5"]


def test_zonal_profile_model_without_levels_has_no_bias_panel() -> None:
    data_df = _profile_frame(
        {"ERA5": ("reference", PROFILE), "MODEL": ("to_benchmark", PROFILE + 1)},
    )
    data_df.loc[data_df["data_id"] == "MODEL", "air_pressure"] = np.nan
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    assert [tr.name for tr in _heatmaps(fig)] == ["ERA5"]
    assert _titles(fig) == ["<b>ERA5</b>", f"<b>MODEL</b> {MINUS} ERA5"]


def test_zonal_profile_skips_variables_without_data() -> None:
    data_df = _profile_frame(
        {"ERA5": ("reference", PROFILE), "MODEL": ("to_benchmark", PROFILE + 1)},
    )
    data_df["ua"] = np.nan
    assert list(build_zonal_profile_figures(data_df, VARIABLES_DF)) == ["ta"]


def test_zonal_profile_without_pressure_column_draws_nothing() -> None:
    data_df = _profile_frame(
        {"ERA5": ("reference", PROFILE), "MODEL": ("to_benchmark", PROFILE + 1)},
    ).drop(columns="air_pressure")
    fig = build_zonal_profile_figures(data_df, VARIABLES_DF)["ta"]
    assert len(fig.data) == 0
    assert _titles(fig) == ["MODEL", "ERA5"]


# ---------------------------------------------------------------------------
# Scalar
# ---------------------------------------------------------------------------


def test_bar_figure_has_one_bar_per_dataset_grouped_by_type() -> None:
    data_df = scalar_frame(
        {
            "O-high": ("other", 5.0),
            "ERA5": ("reference", 2.0),
            "MODEL": ("to_benchmark", 3.0),
            "O-low": ("other", 1.0),
            "O-missing": ("other", None),
        },
    )
    fig = build_bar_figures(data_df, VARIABLES_DF)["tas"]
    bars, *legend = fig.data
    assert bars.type == "bar"
    assert bars.orientation == "h"
    # model, then references, then the others by value; no bar without a value
    assert list(bars.y) == ["MODEL", "ERA5", "O-low", "O-high"]
    assert list(bars.x) == [3.0, 2.0, 1.0, 5.0]
    assert list(bars.text) == ["3", "2", "1", "5"]
    assert list(bars.marker.color) == ["#4C72B0", "#c0860a", "#aaaaaa", "#aaaaaa"]
    assert bars.showlegend is False

    assert [(tr.name, tr.marker.color) for tr in legend] == [
        ("Model", "#4C72B0"),
        ("Reference", "#c0860a"),
        ("Other", "#aaaaaa"),
    ]
    assert all(tr.showlegend for tr in legend)

    assert fig.layout.title.text == TAS_TITLE
    assert fig.layout.xaxis.title.text == "K"
    # 15 % of the value span on either side, so the labels are not clipped
    assert tuple(fig.layout.xaxis.range) == pytest.approx((1 - 0.6, 5 + 0.6))
    assert fig.layout.height == 150 + 34 * 4


def test_bar_figure_draws_the_benchmarked_model_on_top() -> None:
    data_df = scalar_frame(
        {
            "ERA5": ("reference", 2.0),
            "MODEL": ("to_benchmark", 3.0),
            "OTHER": ("other", 1.0),
        },
    )
    fig = build_bar_figures(data_df, VARIABLES_DF)["tas"]
    categories = list(fig.data[0].y)
    top_to_bottom = (
        categories if fig.layout.yaxis.autorange == "reversed" else categories[::-1]
    )
    assert top_to_bottom[0] == "MODEL"


def test_bar_figure_single_value_unknown_type_and_missing_units() -> None:
    data_df = scalar_frame({"RUN": ("weird", -4.0)}, var="ecs")
    data_df["empty"] = np.nan
    figures = build_bar_figures(data_df, VARIABLES_DF)
    assert list(figures) == ["ecs"]
    fig = figures["ecs"]
    (bars,) = fig.data  # no legend entry for an unknown data type
    assert list(bars.marker.color) == ["#aaaaaa"]
    assert list(bars.text) == ["-4"]
    assert tuple(fig.layout.xaxis.range) == pytest.approx((-4.6, -3.4))
    # no metadata for this variable: its id labels the title and the axis
    assert fig.layout.title.text == "<b>ecs</b>"
    assert fig.layout.xaxis.title.text == "ecs"
    assert fig.layout.height == 220


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_histogram_draws_density_against_bin_centre() -> None:
    data_df = histogram_frame(
        [2.5, 0.5, 1.5],
        {
            "GPCP": ("reference", [0.1, 0.6, 0.3]),
            "MODEL": ("to_benchmark", [0.2, 0.5, None]),
            "EMPTY": ("other", [None, None, None]),
        },
    )
    figures = build_histogram_figures(data_df, VARIABLES_DF)
    # keyed by the binned variable, not by its density column
    assert list(figures) == ["pr"]
    fig = figures["pr"]
    model, ref = fig.data
    assert (model.name, ref.name) == ("MODEL", "GPCP")
    assert (model.mode, ref.mode) == ("lines", "lines")
    # sorted by bin centre; bins without a density are left out
    assert _values(ref.x) == [0.5, 1.5, 2.5]
    assert _values(ref.y) == [0.6, 0.3, 0.1]
    assert _values(model.x) == [0.5, 2.5]
    assert _values(model.y) == [0.5, 0.2]
    assert model.line.color == _SEABORN_COLORS[0]
    assert ref.line.color == _REFERENCE_COLORS[0]
    assert ref.meta == {"role": "reference"}

    assert fig.layout.title.text == "<b>Precipitation</b>  [mm day-1]"
    assert fig.layout.xaxis.title.text == "mm day-1"
    assert fig.layout.yaxis.title.text == "Density"
    assert fig.layout.height == 440


def test_histogram_skips_empty_densities_and_labels_unknown_variables() -> None:
    data_df = histogram_frame([1.0, 2.0], {"MODEL": ("to_benchmark", [0.4, 0.6])})
    data_df = data_df.rename(columns={"pr": "x", "density_pr": "density_x"})
    data_df["y"] = [1.0, 2.0]
    data_df["density_y"] = np.nan
    figures = build_histogram_figures(data_df, VARIABLES_DF)
    assert list(figures) == ["x"]
    assert figures["x"].layout.title.text == "<b>x</b>"
    assert figures["x"].layout.xaxis.title.text == "x"


# ---------------------------------------------------------------------------
# Hovmoller
# ---------------------------------------------------------------------------

HOV_TIMES = [pd.Timestamp(f"2000-{month:02d}-15") for month in (1, 2, 3)]
HOV_DAYS = ["2000-01-15", "2000-02-15", "2000-03-15"]
HOV_LONS = [0.0, 180.0]
HOV_MODEL = np.array([[1.0, 2], [3, 4], [-5, -6]])  # [time, longitude]
HOV_REF = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])


def _hovmoller_frame(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame("time", HOV_TIMES, "longitude", HOV_LONS, datasets, var="pr")


def test_hovmoller_stacks_one_heatmap_per_dataset() -> None:
    data_df = _hovmoller_frame(
        {"GPCP": ("reference", HOV_REF), "MODEL": ("to_benchmark", HOV_MODEL)},
    )
    fig = build_hovmoller_figures(data_df, VARIABLES_DF)["pr"]
    model, ref = fig.data
    assert (model.type, ref.type) == ("heatmap", "heatmap")
    assert _titles(fig) == ["MODEL", "GPCP"]
    for trace in (model, ref):
        assert list(trace.x) == HOV_LONS
        assert list(trace.y) == HOV_DAYS
    np.testing.assert_allclose(model.z, HOV_MODEL)
    np.testing.assert_allclose(ref.z, HOV_REF)
    assert "<extra>MODEL</extra>" in model.hovertemplate

    # one symmetric colour range for all panels, one colorbar
    values = np.concatenate([HOV_MODEL.ravel(), HOV_REF.ravel()])
    vabs = max(abs(np.percentile(values, 2)), abs(np.percentile(values, 98)))
    for trace in (model, ref):
        assert (trace.zmin, trace.zmax) == pytest.approx((-vabs, vabs))
    assert (model.showscale, ref.showscale) == (True, False)
    assert model.colorbar.title.text == "mm day-1"
    # wet/dry anomaly colours for precipitation
    assert (
        json.loads(fig.to_json())["data"][0]["colorscale"]
        == json.loads(
            go.Figure(go.Heatmap(colorscale="BrBG")).to_json(),
        )["data"][0]["colorscale"]
    )

    assert fig.layout.title.text.startswith("<b>Precipitation</b>")
    assert fig.layout.title.text.endswith("[mm day-1]")
    assert fig.layout.height == 640
    assert fig.layout.showlegend is False
    # time runs downward; only the bottom panel names the longitude axis
    assert fig.layout.yaxis.autorange == "reversed"
    assert fig.layout.yaxis.title.text == "Time"
    assert fig.layout.xaxis.title.text == ""
    assert fig.layout.xaxis2.title.text == "Longitude"
    # panels are not linked: the axis toggle swaps numeric and date axes
    assert fig.layout.xaxis2.matches is None


def test_hovmoller_axis_toggles_carry_both_orientations() -> None:
    data_df = _hovmoller_frame(
        {"GPCP": ("reference", HOV_REF), "MODEL": ("to_benchmark", HOV_MODEL)},
    )
    fig = build_hovmoller_figures(data_df, VARIABLES_DF)["pr"]
    lon_time, time_lon = fig.layout.updatemenus
    assert [len(menu.buttons) for menu in (lon_time, time_lon)] == [2, 2]
    assert all(b.method == "update" for b in (*lon_time.buttons, *time_lon.buttons))

    default_traces, default_layout = lon_time.buttons[0].args
    assert list(default_traces["x"]) == [HOV_LONS, HOV_LONS]
    assert list(default_traces["y"]) == [HOV_DAYS, HOV_DAYS]
    assert list(default_traces["z"]) == [HOV_MODEL.tolist(), HOV_REF.tolist()]
    assert default_layout["xaxis"]["title"]["text"] == "Longitude"
    assert default_layout["xaxis"]["autorange"] is True
    assert default_layout["yaxis2"]["title"]["text"] == "Time"
    assert default_layout["yaxis2"]["autorange"] == "reversed"
    # east-to-west only reverses the longitude axis
    assert lon_time.buttons[1].args[0] == default_traces
    assert lon_time.buttons[1].args[1]["xaxis2"]["autorange"] == "reversed"

    swapped_traces, swapped_layout = time_lon.buttons[0].args
    assert list(swapped_traces["x"]) == [HOV_DAYS, HOV_DAYS]
    assert list(swapped_traces["y"]) == [HOV_LONS, HOV_LONS]
    assert list(swapped_traces["z"]) == [HOV_MODEL.T.tolist(), HOV_REF.T.tolist()]
    assert swapped_layout["xaxis"]["title"]["text"] == "Time"
    assert swapped_layout["yaxis"]["title"]["text"] == "Longitude"
    assert swapped_layout["yaxis"]["autorange"] is True
    assert time_lon.buttons[1].args[1]["yaxis"]["autorange"] == "reversed"

    # what the page needs for its own toggles and range sliders
    meta = fig.layout.meta
    assert meta["toggles"]["buttons"] == [[[0, 0], [0, 1]], [[1, 0], [1, 1]]]
    assert [g["label"] for g in meta["toggles"]["groups"]] == ["Axes", "Direction"]
    ranges = meta["ranges"]
    assert (ranges["lon"]["min"], ranges["lon"]["max"]) == (0.0, 180.0)
    assert (ranges["time"]["min"], ranges["time"]["max"]) == (
        "2000-01-15",
        "2000-03-15",
    )
    assert ranges["panels"] == [
        {"x": "xaxis", "y": "yaxis"},
        {"x": "xaxis2", "y": "yaxis2"},
    ]


def test_hovmoller_all_zero_field_gets_a_unit_colour_range() -> None:
    data_df = _hovmoller_frame({"MODEL": ("to_benchmark", HOV_MODEL * 0)})
    data_df["tas"] = np.nan
    figures = build_hovmoller_figures(data_df, NO_VARIABLES)
    assert list(figures) == ["pr"]
    (trace,) = figures["pr"].data
    assert (trace.zmin, trace.zmax) == (-1.0, 1.0)
    # no units: the colorbar and the title fall back to the variable id
    assert trace.colorbar.title.text == "pr"
    assert figures["pr"].layout.title.text.startswith("<b>pr</b>")
    assert figures["pr"].layout.height == 400


def test_hovmoller_leaves_out_datasets_without_data_or_longitudes() -> None:
    data_df = _hovmoller_frame(
        {
            "GPCP": ("reference", HOV_REF),
            "MODEL": ("to_benchmark", HOV_MODEL),
            "NO-DATA": ("other", HOV_REF * np.nan),
            "NO-LON": ("other", HOV_REF),
        },
    )
    data_df.loc[data_df["data_id"] == "NO-LON", "longitude"] = np.nan
    fig = build_hovmoller_figures(data_df, VARIABLES_DF)["pr"]
    assert _titles(fig) == ["MODEL", "GPCP"]
    assert len(fig.data) == 2
    # without a longitude column there is nothing to draw at all
    assert (
        build_hovmoller_figures(data_df.drop(columns="longitude"), VARIABLES_DF) == {}
    )


# ---------------------------------------------------------------------------
# QBO
# ---------------------------------------------------------------------------

QBO_TIMES = [pd.Timestamp(f"2000-{month:02d}-01") for month in (1, 2, 3, 4)]
QBO_MONTHS = ["2000-01", "2000-02", "2000-03", "2000-04"]
QBO_PLEVS = [10000.0, 4000.0, 1000.0]  # Pa
QBO_WIND = np.array([[1.0, -1, 1, -1], [2, -2, 2, -2], [3, -3, 3, -3]])


def _qbo_frame(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame("air_pressure", QBO_PLEVS, "time", QBO_TIMES, datasets, var="ua")


def test_qbo_heatmaps_amplitude_profile_and_index_values() -> None:
    data_df = _qbo_frame(
        {"ERA5": ("reference", 2 * QBO_WIND), "MODEL": ("to_benchmark", QBO_WIND)},
    )
    fig = build_qbo_figures(data_df, VARIABLES_DF)["ua"]
    assert len(fig.data) == 6

    # time x pressure heatmaps, pressure in hPa ascending
    model_map, ref_map = _heatmaps(fig)
    for trace in (model_map, ref_map):
        assert list(trace.x) == QBO_MONTHS
        assert list(trace.y) == [10.0, 40.0, 100.0]
    np.testing.assert_allclose(model_map.z, QBO_WIND[::-1])
    np.testing.assert_allclose(ref_map.z, 2 * QBO_WIND[::-1])
    values = data_df["ua"].to_numpy()
    vabs = max(abs(np.percentile(values, 2)), abs(np.percentile(values, 98)))
    for trace in (model_map, ref_map):
        assert (trace.zmin, trace.zmax) == pytest.approx((-vabs, vabs))
    assert (model_map.showscale, ref_map.showscale) == (True, False)
    assert model_map.colorbar.title.text == "m s-1"

    # amplitude: standard deviation in time at each level
    lines = [tr for tr in fig.data if tr.type == "scatter"]
    amplitude = [tr for tr in lines if tr.xaxis == "x2"]
    assert [tr.name for tr in amplitude] == ["MODEL", "ERA5"]
    unit_std = np.std([1.0, -1, 1, -1], ddof=1)
    assert list(amplitude[0].y) == [10.0, 40.0, 100.0]
    np.testing.assert_allclose(amplitude[0].x, unit_std * np.array([3, 2, 1]))
    np.testing.assert_allclose(amplitude[1].x, unit_std * np.array([6, 4, 2]))
    assert not any(tr.showlegend for tr in amplitude)

    # index: the wind at the level closest to 50 hPa, here 40 hPa
    index = [tr for tr in lines if tr.xaxis == "x4"]
    assert [tr.name for tr in index] == ["MODEL", "ERA5"]
    assert list(index[0].x) == QBO_MONTHS
    assert _values(index[0].y) == [2, -2, 2, -2]
    assert _values(index[1].y) == [4, -4, 4, -4]
    assert "ua @ 40 hPa" in index[0].hovertemplate
    assert all(tr.showlegend for tr in index)
    for top, bottom in zip(amplitude, index, strict=True):
        assert top.legendgroup == bottom.legendgroup
        assert top.line == bottom.line
    assert index[0].line.color == _SEABORN_COLORS[0]
    assert index[1].line.color == _REFERENCE_COLORS[0]

    labels = [a.text for a in fig.layout.annotations]
    assert labels == ["<b>MODEL</b>", "<b>ERA5</b>", "<b>Amplitude</b>"]
    assert fig.layout.title.text.startswith("<b>Eastward Wind</b>")
    assert fig.layout.title.text.endswith("[m s-1]")
    assert (fig.layout.yaxis.type, fig.layout.yaxis.autorange) == ("log", "reversed")
    assert fig.layout.yaxis.title.text == "Pressure (hPa)"
    assert fig.layout.xaxis2.title.text == "\N{GREEK SMALL LETTER SIGMA} [m s-1]"
    assert fig.layout.xaxis4.title.text == "Date"
    assert fig.layout.height == 280 * 2 + 220
    zero = [s for s in fig.layout.shapes if s.yref == "y4"]
    assert [(s.y0, s.y1) for s in zero] == [(0, 0)]


def test_qbo_skips_what_it_cannot_draw() -> None:
    data_df = _qbo_frame(
        {
            "MODEL": ("to_benchmark", QBO_WIND * 0),
            "NO-DATA": ("other", QBO_WIND * np.nan),
            "NO-LEVELS": ("other", QBO_WIND),
        },
    )
    data_df.loc[data_df["data_id"] == "NO-LEVELS", "air_pressure"] = np.nan
    data_df.loc[data_df["data_id"] == "NO-LEVELS", "ua"] = 0.0
    data_df["va"] = np.nan
    figures = build_qbo_figures(data_df, NO_VARIABLES)
    assert list(figures) == ["ua"]
    fig = figures["ua"]
    assert [a.text for a in fig.layout.annotations] == [
        "<b>MODEL</b>",
        "<b>Amplitude</b>",
    ]
    (heatmap,) = _heatmaps(fig)
    # an all-zero wind still gets a usable colour range
    assert (heatmap.zmin, heatmap.zmax) == (-1.0, 1.0)
    assert heatmap.colorbar.title.text == "ua"
    assert fig.layout.title.text == "<b>ua</b> — QBO (equatorial zonal mean)"
    assert fig.layout.height == 600
    # without a pressure column there is nothing to draw at all
    assert build_qbo_figures(data_df.drop(columns="air_pressure"), NO_VARIABLES) == {}


# ---------------------------------------------------------------------------
# Empty input, registry, legends, labels
# ---------------------------------------------------------------------------

#: figure type -> the coordinate and value columns its raw_output table has
TYPE_COLUMNS = {
    "DepthProfile": ["depth", "ta"],
    "Map": ["latitude", "longitude", "tas"],
    "TimeSeries": ["time", "tas"],
    "AnnualCycle": ["month_number", "tas"],
    "DiurnalCycle": ["hour", "tas"],
    "ZonalLine": ["latitude", "tas"],
    "ZonalProfile": ["air_pressure", "latitude", "tas"],
    "Hovmoller": ["time", "longitude", "tas"],
    "QBO": ["time", "air_pressure", "tas"],
    "Histogram": ["tas", "density_tas"],
    "Scalar": ["tas"],
}


def test_registry_has_the_documented_figure_types() -> None:
    assert set(_FIGURE_BUILDERS) == set(TYPE_COLUMNS)
    assert _FIGURE_BUILDERS["Map"].__name__ == "build_map_figures"
    assert _FIGURE_BUILDERS["Scalar"].__name__ == "build_bar_figures"
    assert _FIGURE_BUILDERS["Scalar"].__doc__ == build_bar_figures.__doc__


@pytest.mark.parametrize("diag_type", sorted(TYPE_COLUMNS))
def test_builders_return_no_figures_for_an_empty_table(diag_type: str) -> None:
    empty = pd.DataFrame(
        {
            col: pd.Series(dtype="object" if col.startswith("data_") else "float64")
            for col in ["data_id", "data_type", *TYPE_COLUMNS[diag_type]]
        },
    )
    assert _FIGURE_BUILDERS[diag_type](empty, VARIABLES_DF, None) == {}
    assert _FIGURE_BUILDERS[diag_type](empty, NO_VARIABLES, pd.DataFrame()) == {}


def test_registry_builders_move_the_title_out_and_the_legend_below() -> None:
    data_df = line_frame(
        "time",
        YEARS[:3],
        {"ERA5": ("reference", [1, 2, 3]), "MODEL": ("to_benchmark", [2, 4, 6])},
    )
    raw = build_timeseries_figures(data_df, VARIABLES_DF)["tas"]
    fig = _FIGURE_BUILDERS["TimeSeries"](data_df, VARIABLES_DF)["tas"]
    assert raw.layout.title.text == TAS_TITLE
    # the report card names the variable: no in-figure title, smaller margin
    assert fig.layout.title.text == ""
    assert (raw.layout.margin.t, fig.layout.margin.t) == (80, 44)
    # legend kept a fixed pixel gap below the plot
    assert fig.layout.legend.orientation == "h"
    remaining = 580 - 44 - _LEGEND_MAX_PX - _LEGEND_GAP_PX
    assert fig.layout.legend.y == pytest.approx(-_LEGEND_GAP_PX / remaining)
    # one legend entry per dataset: the bias-panel lines reuse the main ones
    assert [(tr.name, tr.yaxis, tr.showlegend) for tr in fig.data] == [
        ("MODEL", "y", True),
        ("ERA5", "y", True),
        ("MODEL", "y2", False),
    ]


def test_registry_builders_shrink_the_responsive_margins_with_the_title() -> None:
    data_df = _map_frame(
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    fig = _FIGURE_BUILDERS["Map"](data_df, VARIABLES_DF)["tas"]
    assert fig.layout.title.text == ""
    assert fig.layout.margin.t == 44
    responsive = fig.layout.meta["responsive"]
    assert responsive["marginWide"]["t"] == 44
    assert responsive["marginNarrow"]["t"] == 44
    assert responsive["marginWide"]["b"] == 50
    # the colorbars are the legend of a map
    assert fig.layout.showlegend is False


def _many_others(n_other: int) -> pd.DataFrame:
    datasets: dict[str, tuple[str, object]] = {
        "ERA5": ("reference", [1, 2, 3]),
        "MODEL": ("to_benchmark", [2, 4, 6]),
    }
    datasets.update({f"CMIP6-{i}": ("other", [i, i, i]) for i in range(n_other)})
    return line_frame("month_number", [1, 2, 3], datasets)


def test_legend_lists_every_compared_dataset_up_to_the_limit() -> None:
    fig = _FIGURE_BUILDERS["AnnualCycle"](
        _many_others(_MAX_OTHER_LEGEND),
        VARIABLES_DF,
    )["tas"]
    shown = [tr.name for tr in fig.data if tr.showlegend]
    assert shown == ["MODEL", "ERA5", *(f"CMIP6-{i}" for i in range(8))]
    assert len(fig.data) == 10 + 9  # main lines + bias lines, nothing added


def test_legend_collapses_a_large_comparison_bundle_into_one_entry() -> None:
    n_other = _MAX_OTHER_LEGEND + 1
    fig = _FIGURE_BUILDERS["AnnualCycle"](_many_others(n_other), VARIABLES_DF)["tas"]
    shown = [tr.name for tr in fig.data if tr.showlegend]
    assert shown == ["MODEL", "ERA5", "9 other datasets"]

    entry = fig.data[-1]
    assert entry.legendgroup == "other"
    assert list(entry.x) == [None]
    assert entry.line.color == _OTHER_LINE_COLOR
    assert entry.meta == {"role": "other"}
    # every compared line, in both panels, toggles with that single entry
    others = [tr for tr in fig.data[:-1] if tr.meta == {"role": "other"}]
    assert len(others) == 2 * n_other
    assert {tr.legendgroup for tr in others} == {"other"}
    # and the lines themselves are still drawn with their own data
    assert _values(others[3].y) == [3, 3, 3]


def test_finish_legends_leaves_untitled_unsized_figures_alone() -> None:
    fig = go.Figure(go.Scatter(x=[1], y=[2]))
    before = fig.to_json()
    assert _finish_legends({"v": fig}) == {"v": fig}
    assert fig.to_json() == before


def test_finish_legends_assumes_plotly_default_top_margin() -> None:
    fig = go.Figure(go.Scatter(x=[1], y=[2], name="a"))
    fig.update_layout(
        title={"text": "Title"},
        height=500,
        legend={"orientation": "h", "y": -0.2},
        meta={"note": "kept"},
    )
    _finish_legends({"v": fig})
    assert fig.layout.title.text == ""
    assert fig.layout.margin.t == 60  # Plotly's default 100 px minus the title
    remaining = 500 - 60 - _LEGEND_MAX_PX - _LEGEND_GAP_PX
    assert fig.layout.legend.y == pytest.approx(-_LEGEND_GAP_PX / remaining)
    assert fig.layout.meta == {"note": "kept"}

    # a legend above the plot, or beside it, is not moved
    for legend in ({"orientation": "h", "y": 1.1}, {"orientation": "v", "y": -0.2}):
        fig = go.Figure(go.Scatter(x=[1], y=[2], name="a"))
        fig.update_layout(height=500, legend=legend)
        _finish_legends({"v": fig})
        assert fig.layout.legend.y == legend["y"]

    # a short figure keeps a sane offset instead of dividing by ~zero
    fig = go.Figure(go.Scatter(x=[1], y=[2], name="a"))
    fig.update_layout(height=200, legend={"orientation": "h", "y": -0.2})
    _finish_legends({"v": fig})
    assert fig.layout.legend.y == pytest.approx(-_LEGEND_GAP_PX / 50)


@pytest.mark.parametrize(
    ("name", "dtype", "label"),
    [
        ("amoc", "TimeSeries", "AMOC"),
        ("QBO", "QBO", "QBO"),
        ("annual_mean_timeseries", "TimeSeries", "Annual Mean Time Series"),
        ("annual_cycle", "AnnualCycle", "Annual Cycle"),
        ("sea-ice_NH_extent", "TimeSeries", "Sea Ice NH Extent"),
        ("EddyDrivenJetLatitude", "TimeSeries", "Eddy Driven Jet Latitude"),
        ("msu_temperature", "TimeSeries", "MSU Temperature"),
        ("", "Hovmoller", "Hovmöller"),
        ("__", "Map", "Map"),
        ("", "Custom", "Custom"),
        ("", "", ""),
    ],
)
def test_diag_display_label(name: str, dtype: str, label: str) -> None:
    assert _diag_display_label(name, dtype) == label


def test_diag_category_groups_figure_types() -> None:
    categories = {dtype: _diag_category(dtype) for dtype in TYPE_COLUMNS}
    assert categories == {
        "Map": "Spatial maps & profiles",
        "ZonalProfile": "Spatial maps & profiles",
        "ZonalLine": "Spatial maps & profiles",
        "DepthProfile": "Spatial maps & profiles",
        "TimeSeries": "Time series & cycles",
        "AnnualCycle": "Time series & cycles",
        "DiurnalCycle": "Time series & cycles",
        "Hovmoller": "Time series & cycles",
        "QBO": "Time series & cycles",
        "Histogram": "Distributions",
        "Scalar": "Scalar metrics",
    }
    assert _diag_category("Unknown") == "Other"
    assert _diag_category("") == "Other"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "build_qbo_figures picks the QBO-index level with np.argmin over the "
        "dataset's air_pressure values; np.argmin returns a NaN entry when one "
        "is present, so a single row with a missing pressure coordinate makes "
        "the whole index line of that dataset disappear"
    ),
)
def test_qbo_index_ignores_a_stray_missing_pressure_coordinate() -> None:
    data_df = _qbo_frame({"MODEL": ("to_benchmark", QBO_WIND)})
    data_df.loc[0, "air_pressure"] = np.nan
    fig = build_qbo_figures(data_df, VARIABLES_DF)["ua"]
    index = [tr for tr in fig.data if tr.type == "scatter" and tr.xaxis == "x4"]
    assert [tr.name for tr in index] == ["MODEL"]
    assert "ua @ 40 hPa" in index[0].hovertemplate
