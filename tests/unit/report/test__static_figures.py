from __future__ import annotations

from typing import TYPE_CHECKING

import cartopy.crs as ccrs
import ibis
import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from climateeval.report._figures import _FIGURE_BUILDERS
from climateeval.report._static_figures import (
    _STATIC_FIGURE_BUILDERS,
    _finish_line_axes,
    _fmt_stat,
    _map_levels,
    _mpl_cmap,
    _new_figure,
    _safe_filename,
    build_static_annual_cycle_figures,
    build_static_bar_figures,
    build_static_depth_profile_figures,
    build_static_diurnal_cycle_figures,
    build_static_histogram_figures,
    build_static_hovmoller_figures,
    build_static_map_figures,
    build_static_map_sheet,
    build_static_portrait_figure,
    build_static_qbo_figures,
    build_static_timeseries_figures,
    build_static_zonal_line_figures,
    build_static_zonal_profile_figures,
    generate_static_plots,
)
from tests.unit.report._figure_test_data import (
    MINUS,
    grid_frame,
    histogram_frame,
    line_frame,
    metrics_frame,
    scalar_frame,
    write_database,
)

if TYPE_CHECKING:
    from pathlib import Path

mpl.use("Agg")

VARIABLES_DF = pd.DataFrame(
    [
        {"id": "tas", "long_name": "Near-Surface Air Temperature", "units": "K"},
        {"id": "pr", "long_name": "Precipitation", "units": "mm day-1"},
    ],
)


def _timeseries_df(datasets: dict[str, str], n_times: int = 5) -> pd.DataFrame:
    """Yearly rows for each dataset; datasets maps data_id → data_type."""
    rows = [
        {
            "time": pd.Timestamp(f"{2000 + t}-07-01"),
            "tas": 287.0 + offset + 0.1 * t,
            "data_id": ds,
            "data_type": dtype,
        }
        for offset, (ds, dtype) in enumerate(datasets.items())
        for t in range(n_times)
    ]
    return pd.DataFrame(rows)


def test_timeseries_figures_one_per_variable_with_iconeval_styles() -> None:
    data_df = _timeseries_df(
        {"ERA5": "reference", "MODEL": "to_benchmark", "CMIP6-X": "other"},
    )
    figures = build_static_timeseries_figures(data_df, VARIABLES_DF)

    assert set(figures) == {"tas"}
    fig = figures["tas"]
    assert len(fig.axes) == 1
    axes = fig.axes[0]
    lines = {line.get_label(): line for line in axes.get_lines()}

    ref = lines["ERA5"]
    assert ref.get_color() == "#000000"
    assert ref.get_linewidth() == 1.0

    model = lines["MODEL"]
    assert model.get_color() != "black"
    assert model.get_linewidth() == 1.25
    assert model.get_zorder() > ref.get_zorder()

    # Compared datasets: thin, own colour and dash, named in the legend.
    other = next(
        ln for ln in axes.get_lines() if ln.get_label() not in ("MODEL", "ERA5")
    )
    assert other.get_linewidth() == 0.75
    assert other.get_linestyle() != "-"
    assert other.get_color() not in (model.get_color(), ref.get_color())
    legend_labels = [t.get_text() for t in axes.get_legend().get_texts()]
    assert legend_labels == ["MODEL", "ERA5", other.get_label()]

    assert axes.get_title() == "Near-Surface Air Temperature"
    assert axes.get_ylabel() == "tas [K]"


def test_timeseries_second_reference_gets_distinct_colour() -> None:
    data_df = _timeseries_df(
        {"ERA5": "reference", "HadCRUT5": "reference", "MODEL": "to_benchmark"},
    )
    figures = build_static_timeseries_figures(data_df, VARIABLES_DF)
    lines = {ln.get_label(): ln for ln in figures["tas"].axes[0].get_lines()}
    assert lines["ERA5"].get_linestyle() == lines["HadCRUT5"].get_linestyle() == "-"
    assert lines["ERA5"].get_color() != lines["HadCRUT5"].get_color()


def test_timeseries_few_points_use_markers() -> None:
    data_df = _timeseries_df({"MODEL": "to_benchmark"}, n_times=2)
    figures = build_static_timeseries_figures(data_df, VARIABLES_DF)
    (line,) = figures["tas"].axes[0].get_lines()
    assert line.get_marker() == "o"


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


def test_map_single_model_uses_esmvaltool_three_panel_layout() -> None:
    data_df = _map_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    metrics_df = pd.DataFrame(
        [
            {
                "var_id": "tas",
                "data_id": "MODEL",
                "weighted_rmse": 1.23,
                "weighted_pearsonr": 0.98,
            },
        ],
    )
    figures = build_static_map_figures(data_df, VARIABLES_DF, metrics_df)

    fig = figures["tas"]
    # 3 map panels + 1 common colorbar + 1 bias colorbar
    map_axes = [ax for ax in fig.axes if hasattr(ax, "coastlines")]
    assert len(map_axes) == 3
    assert len(fig.axes) - len(map_axes) == 2
    titles = {ax.get_title() for ax in map_axes}
    assert titles == {"MODEL", "ERA5", f"MODEL {MINUS} ERA5"}
    bias_ax = next(ax for ax in map_axes if MINUS in ax.get_title())
    stats = [t.get_text() for t in bias_ax.texts]
    assert any("RMSE=1.23" in s for s in stats)
    # R² is computed from the gridded fields (multi_datasets.py definition)
    assert any(s.startswith("R²=") for s in stats)


def test_map_multi_model_grid_has_reference_and_bias_panels() -> None:
    data_df = _map_df(
        {"ERA5": "reference", "M1": "to_benchmark", "M2": "to_benchmark"},
    )
    figures = build_static_map_figures(data_df, VARIABLES_DF)
    fig = figures["tas"]
    map_axes = [ax for ax in fig.axes if hasattr(ax, "coastlines")]
    titles = [ax.get_title() for ax in map_axes]
    assert titles == ["ERA5", "M1", "M2"]
    assert "bias vs ERA5" in fig.get_suptitle()


def test_map_without_reference_renders_absolute_grid() -> None:
    data_df = _map_df({"M1": "to_benchmark", "M2": "to_benchmark"})
    figures = build_static_map_figures(data_df, VARIABLES_DF)
    fig = figures["tas"]
    map_axes = [ax for ax in fig.axes if hasattr(ax, "coastlines")]
    assert [ax.get_title() for ax in map_axes] == ["M1", "M2"]
    # single shared colorbar for the absolute panels
    assert len(fig.axes) - len(map_axes) == 1


def test_zonal_line_draws_one_line_per_dataset_vs_latitude() -> None:
    rows = [
        {
            "latitude": lat,
            "tas": 280.0 + off - abs(lat) / 3.0,
            "data_id": ds,
            "data_type": dt,
        }
        for off, (ds, dt) in enumerate(
            {"ERA5": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for lat in (-60.0, -30.0, 0.0, 30.0, 60.0)
    ]
    figures = build_static_zonal_line_figures(pd.DataFrame(rows), VARIABLES_DF)
    axes = figures["tas"].axes[0]
    assert len(axes.get_lines()) == 2
    assert axes.get_xlabel() == "latitude [°N]"


def test_depth_profile_draws_one_line_per_dataset_surface_on_top() -> None:
    rows = [
        {
            "depth": depth,
            "tas": 20.0 + off - depth / 200.0,
            "data_id": ds,
            "data_type": dt,
        }
        for off, (ds, dt) in enumerate(
            {"IAP": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for depth in (0.0, 100.0, 500.0, 1000.0, 2000.0)
    ]
    figures = build_static_depth_profile_figures(pd.DataFrame(rows), VARIABLES_DF)
    axes = figures["tas"].axes[0]
    assert len(axes.get_lines()) == 2
    assert axes.get_ylabel() == "depth [m]"
    assert axes.get_xlabel() == "tas [K]"
    assert axes.yaxis_inverted()


def _profile_df(datasets: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "latitude": lat,
                "air_pressure": plev,
                "ta": 220.0 + off + plev / 50.0,
                "data_id": ds,
                "data_type": dt,
            }
            for off, (ds, dt) in enumerate(datasets.items())
            for lat in (-30.0, 0.0, 30.0)
            for plev in (1000.0, 500.0, 100.0)
        ],
    )


def test_zonal_profile_single_model_three_panels_log_pressure() -> None:
    variables = pd.DataFrame(
        [{"id": "ta", "long_name": "Air Temperature", "units": "K"}],
    )
    figures = build_static_zonal_profile_figures(
        _profile_df({"ERA5": "reference", "MODEL": "to_benchmark"}),
        variables,
    )
    fig = figures["ta"]
    panel_axes = [ax for ax in fig.axes if ax.get_yscale() == "log"]
    # 3 profile panels; colorbar axes are not log-scaled
    assert len(panel_axes) == 3
    assert len(fig.axes) - len(panel_axes) == 2
    for ax in panel_axes:
        ymin, ymax = ax.get_ylim()
        assert ymin > ymax  # pressure decreases upward


def test_annual_cycle_months_on_x_axis() -> None:
    rows = [
        {
            "month_number": m,
            "tas": 285.0 + off + m / 10.0,
            "data_id": ds,
            "data_type": dt,
        }
        for off, (ds, dt) in enumerate(
            {"ERA5": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for m in range(1, 13)
    ]
    figures = build_static_annual_cycle_figures(pd.DataFrame(rows), VARIABLES_DF)
    axes = figures["tas"].axes[0]
    assert len(axes.get_lines()) == 2
    assert axes.get_xlabel() == "month"
    assert [t.get_text() for t in axes.get_xticklabels()][:3] == ["J", "F", "M"]


def test_diurnal_cycle_hours_on_x_axis() -> None:
    rows = [
        {
            "hour": h,
            "tas": 285.0 + h / 10.0,
            "data_id": "MODEL",
            "data_type": "to_benchmark",
        }
        for h in range(24)
    ]
    figures = build_static_diurnal_cycle_figures(pd.DataFrame(rows), VARIABLES_DF)
    assert figures["tas"].axes[0].get_xlabel() == "hour"


def test_histogram_bars_with_log_density_for_precip() -> None:
    rows = [
        {
            "pr": center,
            "density_pr": 10.0 ** (-center) + off,
            "data_id": ds,
            "data_type": dt,
        }
        for off, (ds, dt) in enumerate(
            {"GPCP": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for center in (0.5, 1.5, 2.5, 3.5)
    ]
    figures = build_static_histogram_figures(pd.DataFrame(rows), VARIABLES_DF)
    axes = figures["pr"].axes[0]
    assert axes.get_yscale() == "log"
    assert axes.get_ylabel() == "Density"
    assert len(axes.patches) == 8  # 4 bars x 2 datasets
    legend_labels = [t.get_text() for t in axes.get_legend().get_texts()]
    assert legend_labels == ["MODEL", "GPCP"]


def test_hovmoller_stacked_panels_share_one_colorbar() -> None:
    rows = [
        {
            "time": pd.Timestamp(f"2000-{m:02d}-15"),
            "longitude": lon,
            "pr": (m - 6.5) * (1 + off),
            "data_id": ds,
            "data_type": dt,
        }
        for off, (ds, dt) in enumerate(
            {"GPCP": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for m in range(1, 13)
        for lon in (0.0, 90.0, 180.0, 270.0)
    ]
    figures = build_static_hovmoller_figures(pd.DataFrame(rows), VARIABLES_DF)
    fig = figures["pr"]
    panel_axes = [ax for ax in fig.axes if ax.get_title()]
    assert [ax.get_title() for ax in panel_axes] == ["MODEL", "GPCP"]
    assert len(fig.axes) - len(panel_axes) == 1  # one shared colorbar
    for ax in panel_axes:
        ymin, ymax = ax.get_ylim()
        assert ymin > ymax  # time increases downward


def test_qbo_layout_heatmaps_amplitude_and_index() -> None:
    variables = pd.DataFrame(
        [{"id": "ua", "long_name": "Eastward Wind", "units": "m s-1"}],
    )
    rows = [
        {
            "time": pd.Timestamp(f"200{y}-{m:02d}-15"),
            "air_pressure": plev,
            "ua": 10.0 * (1 if (m + y) % 2 else -1),
            "data_id": ds,
            "data_type": dt,
        }
        for ds, dt in {"ERA5": "reference", "MODEL": "to_benchmark"}.items()
        for y in range(2)
        for m in range(1, 13)
        for plev in (10000.0, 5000.0, 1000.0)
    ]
    figures = build_static_qbo_figures(pd.DataFrame(rows), variables)
    fig = figures["ua"]
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    assert "MODEL" in titles
    assert "ERA5" in titles
    assert "Amplitude" in titles
    assert any("QBO index" in t for t in titles)


def _write_sample_db(db_path: Path) -> None:
    """Create a minimal suite-shaped database with one TimeSeries diagnostic."""
    conn = ibis.duckdb.connect(db_path)
    conn.create_database("timeseries_tas")
    data_df = _timeseries_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    conn.create_table("raw_output", data_df, database="timeseries_tas")
    conn.create_table("variables", VARIABLES_DF, database="timeseries_tas")
    conn.disconnect()


def test_generate_static_plots_writes_requested_formats(tmp_path: Path) -> None:
    db_path = tmp_path / "Tier2_test.ddb"
    _write_sample_db(db_path)
    out_dir = tmp_path / "figs"

    written = generate_static_plots(
        [db_path],
        out_dir,
        formats=("png", "pdf"),
        dpi=72,
    )

    expected = {
        out_dir / "Tier2_test" / "timeseries_tas" / "tas.png",
        out_dir / "Tier2_test" / "timeseries_tas" / "tas.pdf",
    }
    assert set(written) == expected
    for path in expected:
        assert path.exists()
        assert path.stat().st_size > 0


def test_scalar_bars_colored_by_data_type_with_benchmark_on_top() -> None:
    rows = [
        {"data_id": "MODEL", "data_type": "to_benchmark", "tas": 288.1},
        {"data_id": "ERA5", "data_type": "reference", "tas": 287.9},
        {"data_id": "CMIP6-X", "data_type": "other", "tas": 287.5},
    ]
    figures = build_static_bar_figures(pd.DataFrame(rows), VARIABLES_DF)
    axes = figures["tas"].axes[0]
    labels = [t.get_text() for t in axes.get_yticklabels()]
    assert labels[0] == "MODEL"  # first y tick = top bar
    assert len(axes.patches) == 3
    annotations = [t.get_text() for t in axes.texts]
    assert "288" in "".join(annotations)


def _metrics_df(models: dict[str, float], var_id: str = "tas") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"var_id": var_id, "data_id": m, "weighted_rmse": v}
            for m, v in models.items()
        ],
    )


def test_portrait_multi_model_centered_median_normalization() -> None:
    frames = [
        ("Tier2", "map", _metrics_df({"M1": 1.0, "M2": 2.0, "M3": 3.0})),
        ("Tier2", "map", _metrics_df({"M1": 4.0, "M2": 5.0, "M3": 6.0}, "pr")),
    ]
    fig = build_static_portrait_figure(frames)
    assert fig is not None
    axes = fig.axes[0]
    assert [t.get_text() for t in axes.get_xticklabels()] == ["M1", "M2", "M3"]
    assert [t.get_text() for t in axes.get_yticklabels()] == ["pr", "tas"]
    img = axes.get_images()[0]
    data = img.get_array()
    # centered_median: median model → 0
    assert data[1, 1] == 0.0  # tas row, M2 = median
    assert data[1, 0] == -0.5  # (1 - 2) / 2
    assert img.get_clim() == (-0.5, 0.5)


def test_portrait_single_model_annotates_raw_rmse() -> None:
    fig = build_static_portrait_figure(
        [("Tier2", "map", _metrics_df({"MODEL": 1.23}))],
    )
    assert fig is not None
    axes = fig.axes[0]
    assert any("1.23" in t.get_text() for t in axes.texts)
    assert "single model" in axes.get_title()


def test_portrait_excludes_reference_datasets_and_empty_rows() -> None:
    frames = [
        ("Tier2", "map", _metrics_df({"M1": 1.0, "M2": 2.0, "ERA5": 0.5})),
        # row with metrics only for the excluded reference → dropped entirely
        ("Tier2", "map", _metrics_df({"ERA5": 0.4}, "pr")),
    ]
    fig = build_static_portrait_figure(frames, exclude_datasets={"ERA5"})
    assert fig is not None
    axes = fig.axes[0]
    assert [t.get_text() for t in axes.get_xticklabels()] == ["M1", "M2"]
    assert [t.get_text() for t in axes.get_yticklabels()] == ["tas"]


def test_portrait_returns_none_without_metrics() -> None:
    assert build_static_portrait_figure([]) is None
    assert (
        build_static_portrait_figure([("T", "d", pd.DataFrame({"other": [1]}))]) is None
    )


def test_registry_covers_all_interactive_figure_types() -> None:
    assert set(_STATIC_FIGURE_BUILDERS) == set(_FIGURE_BUILDERS)


def _sheet_df() -> pd.DataFrame:
    """Two variables, one model and one reference, on a small lat/lon grid."""
    rows = [
        {
            "data_id": ds,
            "data_type": dtype,
            "latitude": lat,
            "longitude": lon,
            "tas": 280.0 + offset,
            "pr": 2.0 + offset,
        }
        for offset, (ds, dtype) in enumerate(
            {"ERA5": "reference", "MODEL": "to_benchmark"}.items(),
        )
        for lat in (-30.0, 0.0, 30.0)
        for lon in (0.0, 90.0, 180.0, 270.0)
    ]
    return pd.DataFrame(rows)


def test_map_sheet_uses_display_names_without_touching_ids() -> None:
    data_df = _sheet_df()
    fig = build_static_map_sheet(
        data_df,
        VARIABLES_DF,
        ["tas", "pr"],
        display_names={"MODEL": "ESM", "ERA5": "ERA5-obs"},
    )
    assert fig is not None
    titles = [ax.get_title() for ax in fig.axes if ax.get_title()]
    joined = " ".join(titles)
    assert "ESM" in joined
    assert "ERA5-obs" in joined
    # The override is presentation only: the frame keeps the real identifiers.
    assert set(data_df["data_id"]) == {"ERA5", "MODEL"}
    assert "MODEL" not in joined


def test_map_sheet_refuses_rows_with_different_models() -> None:
    data_df = _sheet_df()
    # Give "pr" a second model so the two rows disagree on whose data is drawn.
    other = data_df[data_df["data_id"] == "MODEL"].copy()
    other["data_id"] = "MODEL-B"
    other["tas"] = float("nan")
    data_df = pd.concat([data_df, other], ignore_index=True)
    data_df.loc[data_df["data_id"] == "MODEL", "pr"] = float("nan")

    with pytest.raises(ValueError, match="one model across all rows"):
        build_static_map_sheet(data_df, VARIABLES_DF, ["tas", "pr"])


# ---------------------------------------------------------------------------
# Edge cases of the builders: missing data, degenerate ranges, other layouts
# ---------------------------------------------------------------------------

LATS = [-30.0, 0.0, 30.0]
LONS = [0.0, 90.0, 180.0, 270.0]
FIELD = np.arange(12.0).reshape(3, 4)
TA_VARIABLES = pd.DataFrame(
    [{"id": "ta", "long_name": "Air Temperature", "units": "K"}],
)
UA_VARIABLES = pd.DataFrame(
    [{"id": "ua", "long_name": "Eastward Wind", "units": "m s-1"}],
)


def _map_axes(fig: Figure) -> list:
    return [ax for ax in fig.axes if hasattr(ax, "coastlines")]


def _texts(axes: object) -> list[str]:
    return [t.get_text() for t in axes.texts]  # type: ignore[attr-defined]


def _line_labels(axes: object) -> list[str]:
    return [ln.get_label() for ln in axes.get_lines()]  # type: ignore[attr-defined]


def test_finish_line_axes_labels_the_axes_and_skips_an_empty_legend() -> None:
    _fig, axes = _new_figure()
    _finish_line_axes(axes, title="Title", ylabel="y [K]", xlabel="x [m]")
    assert axes.get_title() == "Title"
    assert axes.get_ylabel() == "y [K]"
    assert axes.get_xlabel() == "x [m]"
    assert axes.get_legend() is None  # nothing was drawn

    _fig, axes = _new_figure()
    axes.plot([0, 1], [0, 1], label="a")
    _finish_line_axes(axes, title="Title", ylabel="y")
    assert axes.get_xlabel() == ""
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["a"]


def test_timeseries_draws_reasonable_range_and_skips_missing_data() -> None:
    data_df = _timeseries_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    data_df["pr"] = np.nan  # no data at all
    is_model = data_df["data_id"] == "MODEL"
    data_df["zg"] = np.where(is_model, 5500.0, np.nan)  # unknown variable
    variables_df = VARIABLES_DF.assign(
        reasonable_min=[286.5, 0.0],
        reasonable_max=pd.Series([None, None], dtype=object),
    )
    figures = build_static_timeseries_figures(data_df, variables_df)
    assert set(figures) == {"tas", "zg"}

    axes = figures["tas"].axes[0]
    guides = [ln for ln in axes.get_lines() if ln.get_linestyle() == "--"]
    assert [list(ln.get_ydata()) for ln in guides] == [[286.5, 286.5]]
    assert len(axes.get_lines()) == 3

    # a NaN bound draws nothing either
    both = variables_df.assign(reasonable_min=np.nan, reasonable_max=290.0)
    axes = build_static_timeseries_figures(data_df, both)["tas"].axes[0]
    guides = [ln for ln in axes.get_lines() if ln.get_linestyle() == "--"]
    assert [list(ln.get_ydata()) for ln in guides] == [[290.0, 290.0]]

    # no metadata for zg: its id labels the figure; only the model has values
    axes = figures["zg"].axes[0]
    assert _line_labels(axes) == ["MODEL"]
    assert axes.get_title() == "zg"
    assert axes.get_ylabel() == "zg"
    assert list(axes.get_lines()[0].get_ydata()) == [5500.0] * 5


@pytest.mark.parametrize(
    ("builder", "coord", "xs", "xlabel"),
    [
        (build_static_annual_cycle_figures, "month_number", [1, 2, 2], "month"),
        (build_static_diurnal_cycle_figures, "hour", [0, 12, 12], "hour"),
        (
            build_static_zonal_line_figures,
            "latitude",
            [-30.0, 30.0, 30.0],
            "latitude [\N{DEGREE SIGN}N]",
        ),
    ],
)
def test_line_figures_average_duplicates_and_skip_missing_data(
    builder: object,
    coord: str,
    xs: list,
    xlabel: str,
) -> None:
    data_df = line_frame(
        coord,
        xs,
        {
            "ERA5": ("reference", [1, 2, 4]),
            "MODEL": ("to_benchmark", [5, 6, 8]),
            "EMPTY": ("other", [None, None, None]),
        },
    )
    data_df["pr"] = np.nan
    figures = builder(data_df, VARIABLES_DF)  # type: ignore[operator]
    assert set(figures) == {"tas"}
    axes = figures["tas"].axes[0]
    lines = {ln.get_label(): ln for ln in axes.get_lines()}
    assert set(lines) == {"MODEL", "ERA5"}
    assert list(lines["ERA5"].get_xdata()) == sorted(set(xs))
    assert list(lines["ERA5"].get_ydata()) == [1, 3]
    assert list(lines["MODEL"].get_ydata()) == [5, 7]
    assert axes.get_xlabel() == xlabel
    assert axes.get_ylabel() == "tas [K]"
    legend = [t.get_text() for t in axes.get_legend().get_texts()]
    assert legend == ["MODEL", "ERA5"]


def test_diurnal_cycle_ticks_every_three_hours() -> None:
    data_df = line_frame("hour", [0, 12], {"MODEL": ("to_benchmark", [1, 2])})
    axes = build_static_diurnal_cycle_figures(data_df, VARIABLES_DF)["tas"].axes[0]
    assert list(axes.get_xticks()) == list(range(0, 25, 3))


def test_map_levels_cover_the_range_also_when_it_is_degenerate() -> None:
    levels = _map_levels(0.0, 12.0)
    assert levels[0] <= 0.0
    assert levels[-1] >= 12.0
    assert len(levels) <= 14
    assert np.all(np.diff(levels) > 0)
    flat = _map_levels(5.0, 5.0)
    assert flat[0] <= 4.5
    assert flat[-1] >= 5.5
    assert np.all(np.diff(flat) > 0)


def test_fmt_stat_switches_to_scientific_notation_for_small_values() -> None:
    assert _fmt_stat(1.234, "K") == "1.23 K"
    assert _fmt_stat(-0.1, "K") == "-0.10 K"
    assert _fmt_stat(0.01234, "K") == "1.23e-02 K"
    assert _fmt_stat(2.0, "") == "2.00"
    assert _fmt_stat(float("nan"), "K") == "\N{EM DASH}"
    assert _fmt_stat(float("inf"), "K") == "\N{EM DASH}"


def test_mpl_cmap_translates_plotly_colorscale_names() -> None:
    assert _mpl_cmap("RdBu_r") == "RdBu_r"
    assert _mpl_cmap("Viridis") == "viridis"
    assert _mpl_cmap(_mpl_cmap("Blues_r")) in mpl.colormaps


def test_map_constant_field_and_empty_variable() -> None:
    data_df = grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"MODEL": ("to_benchmark", np.full((3, 4), 5.0))},
    )
    data_df["pr"] = np.nan
    figures = build_static_map_figures(data_df, VARIABLES_DF)
    assert set(figures) == {"tas"}
    (axes,) = _map_axes(figures["tas"])
    assert axes.get_title() == "MODEL"
    assert _texts(axes) == ["5.00 K"]  # area-weighted mean of the panel
    assert figures["tas"].get_suptitle() == "Near-Surface Air Temperature"


def test_map_bias_statistics_are_computed_when_no_metric_is_recorded() -> None:
    data_df = grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 0.05)},
    )
    # metrics exist, but not for this dataset
    metrics_df = pd.DataFrame(
        [{"var_id": "tas", "data_id": "ANOTHER", "weighted_rmse": 9.9}],
    )
    fig = build_static_map_figures(data_df, VARIABLES_DF, metrics_df)["tas"]
    bias_ax = next(ax for ax in _map_axes(fig) if MINUS in ax.get_title())
    stats = _texts(bias_ax)
    assert stats[0] == "5.00e-02 K"
    assert stats[1] == "RMSE=5.00e-02 K"
    assert stats[2].startswith("R\N{SUPERSCRIPT TWO}=1.00")
    model_ax = next(ax for ax in _map_axes(fig) if ax.get_title() == "MODEL")
    mean = float(_texts(model_ax)[0].split()[0])
    weights = np.cos(np.deg2rad(LATS))
    expected = np.average((FIELD + 0.05).mean(axis=1), weights=weights)
    assert mean == pytest.approx(expected, abs=0.005)


def test_map_without_common_grid_points_reports_no_bias_statistics() -> None:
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
    fig = build_static_map_figures(pd.concat([ref, model]), VARIABLES_DF)["tas"]
    bias_ax = next(ax for ax in _map_axes(fig) if MINUS in ax.get_title())
    # undefined mean bias, and neither RMSE nor R2 can be given
    assert _texts(bias_ax) == ["\N{EM DASH}"]


@pytest.mark.parametrize(
    ("lats", "projection", "extent"),
    [
        ([60.0, 70.0, 80.0], ccrs.NorthPolarStereo, (60.0, 90.0)),
        ([-80.0, -70.0, -60.0], ccrs.SouthPolarStereo, (-90.0, -60.0)),
        ([-30.0, 0.0, 30.0], ccrs.Robinson, None),
    ],
)
def test_map_projection_follows_the_latitude_coverage(
    lats: list[float],
    projection: type,
    extent: tuple[float, float] | None,
) -> None:
    data_df = grid_frame(
        "latitude",
        lats,
        "longitude",
        LONS,
        {"OSI-450": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    fig = build_static_map_figures(data_df, VARIABLES_DF)["tas"]
    axes = _map_axes(fig)
    assert len(axes) == 3
    assert all(isinstance(ax.projection, projection) for ax in axes)
    _, _, lat_min, lat_max = axes[0].get_extent(ccrs.PlateCarree())
    if extent is None:
        assert (lat_min, lat_max) == pytest.approx((-90.0, 90.0), abs=1.0)
    else:
        # a polar view: the opposite hemisphere and the tropics stay outside
        # (the square frame reaches a little below the data edge)
        assert extent[0] - 15.0 <= lat_min
        assert lat_max <= extent[1] + 15.0
        assert min(abs(lat_min), abs(lat_max)) > 20.0


def test_map_sheet_returns_none_when_no_row_can_be_drawn() -> None:
    data_df = _sheet_df()
    # not in the database
    assert build_static_map_sheet(data_df, VARIABLES_DF, ["zg"]) is None
    # no reference to compare with
    no_ref = data_df[data_df["data_id"] == "MODEL"]
    assert build_static_map_sheet(no_ref, VARIABLES_DF, ["tas", "pr"]) is None
    # more than one model per row
    second = no_ref.assign(data_id="MODEL-B")
    two_models = pd.concat([data_df, second], ignore_index=True)
    assert build_static_map_sheet(two_models, VARIABLES_DF, ["tas"]) is None


def test_map_sheet_draws_one_row_per_usable_variable() -> None:
    data_df = _sheet_df()
    # tas: model identical to the reference; pr: one unit wetter
    data_df["tas"] = 280.0
    fig = build_static_map_sheet(data_df, VARIABLES_DF, ["tas", "zg", "pr"])
    assert fig is not None
    panels = _map_axes(fig)
    assert len(panels) == 6  # two rows of model | observations | bias
    assert [ax.get_title() for ax in panels[:3]] == [
        "MODEL",
        "Observations\nERA5",
        f"MODEL {MINUS} observations",
    ]
    # the row label carries the variable name, the bias panel the statistics
    assert "Near-Surface Air Temperature" in _texts(panels[0])
    assert "Precipitation" in _texts(panels[3])
    assert _texts(panels[2])[0] == "0.00e+00 K"
    assert _texts(panels[5])[:2] == ["1.00 mm day-1", "RMSE=1.00 mm day-1"]
    # a zero bias still gets a usable, symmetric colour range
    colorbars = [ax for ax in fig.axes if ax not in panels]
    assert len(colorbars) == 4
    low, high = colorbars[1].get_ylim()
    assert low == pytest.approx(-high)
    assert high >= 1.0


def test_histogram_linear_axis_single_bin_and_empty_density() -> None:
    data_df = histogram_frame(
        [2.0],
        {
            "ERA5": ("reference", [0.25]),
            "MODEL": ("to_benchmark", [0.75]),
            "EMPTY": ("other", [None]),
        },
        var="tas",
    )
    data_df["pr"] = 1.0
    data_df["density_pr"] = np.nan
    figures = build_static_histogram_figures(data_df, VARIABLES_DF)
    assert set(figures) == {"tas"}
    axes = figures["tas"].axes[0]
    assert axes.get_yscale() == "linear"  # log is for precipitation only
    assert axes.get_xlabel() == "Near-Surface Air Temperature [K]"
    assert axes.get_ylabel() == "Density"
    bars = sorted(axes.patches, key=lambda bar: bar.get_height())
    assert [bar.get_height() for bar in bars] == [0.25, 0.75]
    # a single bin gets unit width, centred on the bin centre
    assert [bar.get_width() for bar in bars] == [1.0, 1.0]
    assert [bar.get_x() + bar.get_width() / 2 for bar in bars] == [2.0, 2.0]
    legend = [t.get_text() for t in axes.get_legend().get_texts()]
    assert legend == ["MODEL", "ERA5"]


def test_histogram_log_axis_hides_non_positive_densities() -> None:
    data_df = histogram_frame(
        [0.5, 1.5, 3.5],
        {"MODEL": ("to_benchmark", [0.5, -0.1, 0.2])},
    )
    axes = build_static_histogram_figures(data_df, VARIABLES_DF)["pr"].axes[0]
    assert axes.get_yscale() == "log"
    assert [bar.get_height() for bar in axes.patches] == [0.5, 0.0, 0.2]
    # bar widths follow the spacing of the bin centres
    assert [bar.get_width() for bar in axes.patches] == [1.0, 1.0, 2.0]


def _pa_profile_df(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame(
        "air_pressure",
        [100000.0, 50000.0],
        "latitude",
        LATS,
        datasets,
        var="ta",
    )


PROFILE = np.array([[1.0, 2, 3], [4, 5, 6]])


def test_zonal_profile_converts_pascal_to_hectopascal() -> None:
    fig = build_static_zonal_profile_figures(
        _pa_profile_df(
            {"ERA5": ("reference", PROFILE), "MODEL": ("to_benchmark", PROFILE + 1)},
        ),
        TA_VARIABLES,
    )["ta"]
    panels = [ax for ax in fig.axes if ax.get_yscale() == "log"]
    assert [ax.get_title() for ax in panels] == ["MODEL", "ERA5", f"MODEL {MINUS} ERA5"]
    for axes in panels:
        assert axes.get_ylim() == (1000.0, 500.0)
        assert list(axes.get_yticks()) == [1000, 700, 500]
    assert panels[0].get_ylabel() == "Pressure (hPa)"
    assert panels[2].get_xlabel() == "latitude [\N{DEGREE SIGN}N]"
    assert _texts(panels[2])[:2] == ["1.00 K", "RMSE=1.00 K"]
    assert fig.get_suptitle() == "Air Temperature"


def test_zonal_profile_several_models_share_a_reference_panel() -> None:
    data_df = _pa_profile_df(
        {
            "ERA5": ("reference", PROFILE),
            "M1": ("to_benchmark", PROFILE + 1),
            "M2": ("to_benchmark", PROFILE - 2),
            "NO-DATA": ("other", PROFILE * np.nan),
            "NO-LEVELS": ("other", PROFILE),
        },
    )
    data_df.loc[data_df["data_id"] == "NO-LEVELS", "air_pressure"] = np.nan
    data_df["ua"] = np.nan
    metrics_df = pd.DataFrame(
        [{"var_id": "ta", "data_id": "M2", "weighted_rmse": 7.5}],
    )
    figures = build_static_zonal_profile_figures(data_df, TA_VARIABLES, metrics_df)
    assert set(figures) == {"ta"}
    fig = figures["ta"]
    panels = [ax for ax in fig.axes if ax.get_yscale() == "log"]
    assert [ax.get_title() for ax in panels] == ["ERA5", "M1", "M2"]
    assert fig.get_suptitle() == "Air Temperature \N{EM DASH} bias vs ERA5"
    # reference panel: its mean; bias panels: mean bias and RMSE
    assert len(_texts(panels[0])) == 1
    assert _texts(panels[1])[:2] == ["1.00 K", "RMSE=1.00 K"]
    assert _texts(panels[2])[:2] == ["-2.00 K", "RMSE=7.50 K"]  # recorded metric
    # one colorbar for the reference, one for the bias panels
    assert len(fig.axes) - len(panels) == 2
    assert panels[0].get_ylabel() == "Pressure (hPa)"
    assert panels[1].get_ylabel() == ""
    assert {ax.get_xlabel() for ax in panels} == {"latitude [\N{DEGREE SIGN}N]"}


def test_zonal_profile_without_reference_is_a_grid_of_absolute_panels() -> None:
    data_df = _pa_profile_df(
        {f"M{i}": ("to_benchmark", PROFILE + i) for i in range(4)},
    )
    fig = build_static_zonal_profile_figures(data_df, TA_VARIABLES)["ta"]
    panels = [ax for ax in fig.axes if ax.get_yscale() == "log"]
    assert [ax.get_title() for ax in panels] == ["M0", "M1", "M2", "M3"]
    assert len(fig.axes) - len(panels) == 1
    assert fig.get_suptitle() == "Air Temperature"
    # 2 x 3 grid: only the last row names the x-axis, only the first column y
    assert [bool(ax.get_xlabel()) for ax in panels] == [False, False, False, True]
    assert [bool(ax.get_ylabel()) for ax in panels] == [True, False, False, True]
    assert all(len(_texts(ax)) == 1 for ax in panels)


def test_zonal_profile_without_common_grid_points_reports_no_statistics() -> None:
    ref = _pa_profile_df({"ERA5": ("reference", PROFILE)})
    model = grid_frame(
        "air_pressure",
        [100000.0, 50000.0],
        "latitude",
        [-45.0, 15.0, 45.0],
        {"MODEL": ("to_benchmark", PROFILE)},
        var="ta",
    )
    fig = build_static_zonal_profile_figures(pd.concat([ref, model]), TA_VARIABLES)[
        "ta"
    ]
    bias_ax = next(ax for ax in fig.axes if MINUS in ax.get_title())
    assert _texts(bias_ax) == ["\N{EM DASH}"]


def test_scalar_bars_skip_variables_and_datasets_without_values() -> None:
    data_df = scalar_frame(
        {"MODEL": ("to_benchmark", 3.0), "GAP": ("other", None)},
        var="ecs",
    )
    data_df["empty"] = np.nan
    figures = build_static_bar_figures(data_df, VARIABLES_DF)
    assert set(figures) == {"ecs"}
    axes = figures["ecs"].axes[0]
    assert [t.get_text() for t in axes.get_yticklabels()] == ["MODEL"]
    assert [bar.get_width() for bar in axes.patches] == [3.0]
    assert axes.get_xlabel() == "ecs"
    assert axes.get_title() == "ecs"


HOV_TIMES = [pd.Timestamp(f"2000-{month:02d}-15") for month in (1, 2, 3)]


def _hovmoller_df(datasets: dict[str, tuple[str, object]]) -> pd.DataFrame:
    return grid_frame("time", HOV_TIMES, "longitude", [0.0, 180.0], datasets, var="pr")


def test_hovmoller_skips_datasets_and_variables_it_cannot_draw() -> None:
    field = np.array([[1.0, 2], [3, 4], [-5, -6]])
    data_df = _hovmoller_df(
        {
            "MODEL": ("to_benchmark", field),
            "NO-DATA": ("other", field * np.nan),
            "NO-LON": ("other", field),
        },
    )
    data_df.loc[data_df["data_id"] == "NO-LON", "longitude"] = np.nan
    data_df["tas"] = np.nan
    figures = build_static_hovmoller_figures(data_df, VARIABLES_DF)
    assert set(figures) == {"pr"}
    fig = figures["pr"]
    assert [ax.get_title() for ax in fig.axes if ax.get_title()] == ["MODEL"]
    mesh = fig.axes[0].collections[0]
    np.testing.assert_allclose(mesh.get_array(), field)
    vabs = max(abs(np.percentile(field, 2)), abs(np.percentile(field, 98)))
    assert mesh.get_clim() == pytest.approx((-vabs, vabs))
    assert fig.axes[0].get_xlabel() == "Longitude"

    # nothing drawable at all
    only_bad = data_df[data_df["data_id"] == "NO-LON"]
    assert build_static_hovmoller_figures(only_bad, VARIABLES_DF) == {}


@pytest.mark.parametrize("value", [0.0, np.inf])
def test_hovmoller_degenerate_fields_get_a_unit_colour_range(value: float) -> None:
    data_df = _hovmoller_df({"MODEL": ("to_benchmark", np.full((3, 2), value))})
    fig = build_static_hovmoller_figures(data_df, VARIABLES_DF)["pr"]
    assert fig.axes[0].collections[0].get_clim() == (-1.0, 1.0)


QBO_TIMES = [pd.Timestamp(f"2000-{month:02d}-01") for month in (1, 2, 3, 4)]
QBO_WIND = np.array([[1.0, -1, 1, -1], [2, -2, 2, -2], [3, -3, 3, -3]])


def _qbo_df(
    datasets: dict[str, tuple[str, object]],
    plevs: tuple[float, float, float] = (10000.0, 5000.0, 1000.0),
) -> pd.DataFrame:
    return grid_frame("air_pressure", plevs, "time", QBO_TIMES, datasets, var="ua")


def test_qbo_index_is_the_wind_at_50_hpa() -> None:
    data_df = _qbo_df(
        {
            "MODEL": ("to_benchmark", QBO_WIND),
            "NO-DATA": ("other", QBO_WIND * np.nan),
            "NO-LEVELS": ("other", QBO_WIND),
        },
    )
    data_df.loc[data_df["data_id"] == "NO-LEVELS", "air_pressure"] = np.nan
    data_df["va"] = np.nan
    figures = build_static_qbo_figures(data_df, UA_VARIABLES)
    assert set(figures) == {"ua"}
    by_title = {ax.get_title(): ax for ax in figures["ua"].axes if ax.get_title()}
    assert set(by_title) == {"MODEL", "Amplitude", "QBO index (~50 hPa)"}

    (index_line,) = by_title["QBO index (~50 hPa)"].get_lines()
    assert index_line.get_label() == "MODEL"
    assert list(index_line.get_ydata()) == [2, -2, 2, -2]
    (amplitude,) = by_title["Amplitude"].get_lines()
    unit_std = np.std([1.0, -1, 1, -1], ddof=1)
    assert list(amplitude.get_ydata()) == [10.0, 50.0, 100.0]
    np.testing.assert_allclose(amplitude.get_xdata(), unit_std * np.array([3, 2, 1]))
    heatmap = by_title["MODEL"]
    assert heatmap.get_yscale() == "log"
    assert heatmap.get_ylim() == (100.0, 10.0)  # pressure decreases upward
    assert by_title["QBO index (~50 hPa)"].get_ylabel() == "ua [m s-1]"

    # nothing drawable at all
    only_bad = data_df[data_df["data_id"] == "NO-LEVELS"]
    assert build_static_qbo_figures(only_bad, UA_VARIABLES) == {}


def test_qbo_without_a_50_hpa_level_has_an_empty_index_panel() -> None:
    data_df = _qbo_df(
        {"MODEL": ("to_benchmark", QBO_WIND * 0)},
        plevs=(10000.0, 3000.0, 1000.0),
    )
    fig = build_static_qbo_figures(data_df, UA_VARIABLES)["ua"]
    by_title = {ax.get_title(): ax for ax in fig.axes if ax.get_title()}
    index_axes = by_title["QBO index (~50 hPa)"]
    assert index_axes.get_lines() == []
    assert index_axes.get_legend() is None
    # an all-zero wind still gets a usable colour range
    assert by_title["MODEL"].collections[0].get_clim() == (-1.0, 1.0)


def test_portrait_returns_none_when_no_model_column_is_left() -> None:
    frames = [("Tier2", "map", _metrics_df({"ERA5": 0.5}))]
    assert build_static_portrait_figure(frames, exclude_datasets={"ERA5"}) is None
    # rows that name no dataset cannot be placed in the matrix
    nameless = pd.DataFrame(
        [{"var_id": "tas", "data_id": None, "weighted_rmse": 1.0}],
    )
    assert build_static_portrait_figure([("Tier2", "map", nameless)]) is None
    # neither can rows without an RMSE
    no_rmse = _metrics_df({"M1": float("nan")})
    assert build_static_portrait_figure([("Tier2", "map", no_rmse)]) is None
    assert build_static_portrait_figure([("Tier2", "map", None)]) is None  # type: ignore[list-item]


def test_portrait_disambiguates_variables_shared_by_several_tiers() -> None:
    frames = [
        ("Tier2", "map", _metrics_df({"M1": 1.0, "M2": 3.0})),
        ("Tier3", "map", _metrics_df({"M1": 2.0, "M2": 2.0})),
        ("Tier3", "zonal", _metrics_df({"M1": 4.0, "M2": 12.0}, "pr")),
    ]
    fig = build_static_portrait_figure(frames)
    assert fig is not None
    axes = fig.axes[0]
    assert [t.get_text() for t in axes.get_yticklabels()] == [
        "pr",
        "tas (Tier2)",
        "tas (Tier3)",
    ]
    data = axes.get_images()[0].get_array()
    # (rmse - median) / median per row
    np.testing.assert_allclose(data, [[-0.5, 0.5], [-0.5, 0.5], [0.0, 0.0]])
    assert axes.get_title() == "Overall model evaluation"
    assert fig.axes[1].get_ylabel() == "Relative RMSE"


def test_safe_filename_keeps_only_portable_characters() -> None:
    assert (
        _safe_filename("Tier2 atmos/monthly (v1).ddb") == "Tier2_atmos_monthly__v1_.ddb"
    )
    assert _safe_filename("tas_850-hPa.png") == "tas_850-hPa.png"


def test_generate_static_plots_renders_every_drawable_diagnostic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved: list[Figure] = []
    original = Figure.savefig

    def _recording_savefig(self: Figure, *args: object, **kwargs: object) -> None:
        saved.append(self)
        original(self, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", _recording_savefig)

    metrics_df = metrics_frame(
        [("tas", "MODEL", "ERA5", 1.5), ("tas", "ERA5", "ERA5", 0.0)],
    )
    map_df = grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"ERA5": ("reference", FIELD), "MODEL": ("to_benchmark", FIELD + 1)},
    )
    timeseries_df = _timeseries_df({"ERA5": "reference", "MODEL": "to_benchmark"})
    db_path = write_database(
        tmp_path / "Tier2 odd.name.ddb",
        {
            "map": {
                "raw_output": map_df,
                "metrics": metrics_df,
                "variables": VARIABLES_DF,
            },
            "timeseries": {"raw_output": timeseries_df, "variables": VARIABLES_DF},
            # metrics only: counts for the portrait, has nothing to draw
            "performance_metrics": {"metrics": metrics_df},
            "no_rows": {"raw_output": timeseries_df.iloc[0:0]},
            # coordinates that match no figure type
            "unknown": {
                "raw_output": pd.DataFrame(
                    {
                        "data_id": ["MODEL"],
                        "data_type": ["to_benchmark"],
                        "longitude": [0.0],
                        "tas": [1.0],
                    },
                ),
            },
        },
    )
    empty_db = tmp_path / "empty.ddb"
    ibis.duckdb.connect(empty_db).disconnect()
    out_dir = tmp_path / "out" / "figs"

    written = generate_static_plots(
        [empty_db, db_path],
        out_dir,
        dpi=50,
        display_names={"MODEL": "ESM <x>"},
    )

    assert sorted(written) == sorted(
        [
            out_dir / "Tier2_odd.name" / "map" / "tas.png",
            out_dir / "Tier2_odd.name" / "timeseries" / "tas.png",
            out_dir / "portrait_plot.png",
        ],
    )
    for path in written:
        assert path.read_bytes().startswith(b"\x89PNG")
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "Tier2_odd.name",
        "portrait_plot.png",
    ]
    assert len(saved) == 3

    # display names reach the map titles; the time series keeps the real id
    map_fig = next(fig for fig in saved if _map_axes(fig))
    assert {ax.get_title() for ax in _map_axes(map_fig)} == {
        "ESM <x>",
        "ERA5",
        f"ESM <x> {MINUS} ERA5",
    }
    line_fig = next(fig for fig in saved if fig.axes[0].get_lines())
    assert _line_labels(line_fig.axes[0]) == ["MODEL", "ERA5"]
    # the portrait compares models: the reference is not a column
    portrait = saved[-1]
    assert [t.get_text() for t in portrait.axes[0].get_xticklabels()] == ["MODEL"]
    assert "1.5" in _texts(portrait.axes[0])


def test_generate_static_plots_without_names_or_metrics(tmp_path: Path) -> None:
    map_df = grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"MODEL": ("to_benchmark", FIELD)},
    )
    db_path = write_database(
        tmp_path / "Tier1.ddb",
        {"map": {"raw_output": map_df, "variables": VARIABLES_DF}},
    )
    written = generate_static_plots([db_path], tmp_path / "figs", dpi=50)
    assert written == [tmp_path / "figs" / "Tier1" / "map" / "tas.png"]
    assert not (tmp_path / "figs" / "portrait_plot.png").exists()

    # nothing to read: nothing written, and no output directory is needed
    empty_db = tmp_path / "empty.ddb"
    ibis.duckdb.connect(empty_db).disconnect()
    assert generate_static_plots([empty_db], tmp_path / "none") == []
    assert not (tmp_path / "none").exists()
