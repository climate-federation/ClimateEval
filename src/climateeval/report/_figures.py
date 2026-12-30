"""All build_*_figures functions and related helpers for the benchmarking report."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if TYPE_CHECKING:
    from collections.abc import Callable

    import pandas as pd

from climateeval.report._common import (
    _combine_pivots,
    _data_range,
    _get_ref_dataset,
    _get_ref_datasets,
    _sort_datasets,
    _prettify_name,
    _var_label,
    _variable_row,
    _weighted_mean,
)
from climateeval.report._db import get_density_cols, get_var_cols
from climateeval.report._style import (
    _AXIS_STYLE,
    _OTHER_COLORS,
    _OTHER_DASHES,
    _OTHER_LINE_COLOR,
    _PLOT_FONT,
    _REFERENCE_COLORS,
    _SEABORN_COLORS,
    _bias_colorscale_for,
    _colorscale_for,
    _hovmoller_colorscale_for,
)

# ---------------------------------------------------------------------------
# Coastline extraction (cartopy, cached)
# ---------------------------------------------------------------------------

_COASTLINES: tuple[list, list] | None = None


def _extract_coastlines(simplify_deg: float = 0.5) -> tuple[list, list]:
    """Return (lons, lats) coastline coords with None breaks between segments."""
    try:
        import cartopy.feature as cfeature
    except ImportError:
        return [], []
    lons: list = []
    lats: list = []
    for geom in cfeature.COASTLINE.geometries():
        parts = list(geom.geoms) if hasattr(geom, "geoms") else [geom]
        for part in parts:
            part = part.simplify(simplify_deg, preserve_topology=False)
            coords = list(part.coords)
            if len(coords) < 2:
                continue
            lons.extend([c[0] for c in coords] + [None])
            lats.extend([c[1] for c in coords] + [None])
    return lons, lats


def _coastlines() -> tuple[list, list]:
    global _COASTLINES
    if _COASTLINES is None:
        _COASTLINES = _extract_coastlines()
    return _COASTLINES


# ---------------------------------------------------------------------------
# Shared plot helpers
# ---------------------------------------------------------------------------


def _sync_subplot_axes(fig: go.Figure) -> None:
    """Link all subplot axes so zoom, pan and reset apply to every panel.

    Only valid for figures whose panels all share the same axis semantics
    (e.g. the lon×lat map grid); the first subplot's axes are the targets.
    """
    fig.update_xaxes(matches="x")
    fig.update_yaxes(matches="y")


def _tag_responsive_grid(
    fig: go.Figure,
    nrows: int,
    ncols: int,
    *,
    aspect: float,
    wide_min_width: int,
    margin_wide: dict[str, int],
    margin_narrow: dict[str, int],
) -> None:
    """Describe a subplot grid in ``layout.meta`` so the page can re-flow it.

    The report's JavaScript reads this to lay the panels out side by side when
    the card is at least ``wide_min_width`` pixels wide, and stacked in one
    column with the colorbars along the bottom when it is narrower. Each
    panel is listed with its axis names, its grid cell and the index of its
    subplot-title annotation; colorbar-bearing traces are listed by index.
    """
    panels: list[dict[str, Any]] = []
    anns = list(fig.layout.annotations)
    for r in range(1, nrows + 1):
        for c in range(1, ncols + 1):
            sp = fig.get_subplot(r, c)
            if sp is None:
                continue
            x0, x1 = sp.xaxis.domain
            _y0, y1 = sp.yaxis.domain
            ann_idx = next(
                (
                    i
                    for i, a in enumerate(anns)
                    if a.xref == "paper"
                    and a.yref == "paper"
                    and abs(a.x - (x0 + x1) / 2) < 1e-6
                    and abs(a.y - y1) < 1e-6
                ),
                None,
            )
            panels.append(
                {
                    "x": sp.xaxis.plotly_name,
                    "y": sp.yaxis.plotly_name,
                    "row": r,
                    "col": c,
                    "ann": ann_idx,
                },
            )
    colorbars = [i for i, tr in enumerate(fig.data) if getattr(tr, "showscale", False)]
    fig.layout.meta = {
        **(fig.layout.meta or {}),
        "responsive": {
            "rows": nrows,
            "cols": ncols,
            "aspect": aspect,
            "wideMinWidth": wide_min_width,
            "marginWide": margin_wide,
            "marginNarrow": margin_narrow,
            "panels": panels,
            "colorbars": colorbars,
        },
    }


def _get_line_properties(dtype: str, idx: int) -> dict:
    """Return line styling for 1D plots based on data type.

    Args:
        dtype: One of "reference", "to_benchmark", or "other"
        idx: Position of the dataset among those of the same type

    Returns
    -------
        dict with line, showlegend, zorder
    """
    if dtype == "reference":
        return {
            "line": {
                "color": _REFERENCE_COLORS[idx % len(_REFERENCE_COLORS)],
                "dash": "solid",
                "width": 2.2,
            },
            "showlegend": True,
            "zorder": 1,
            "meta": {"role": dtype},
        }
    if dtype == "to_benchmark":
        return {
            "line": {
                "color": _SEABORN_COLORS[idx % len(_SEABORN_COLORS)],
                "dash": "solid",
                "width": 2.6,
            },
            "showlegend": True,
            "zorder": 2,
            "meta": {"role": dtype},
        }
    # "other": a compared model, thin with its own colour + dash pair; listed
    # in the legend so every drawn line is explained (_finish_legends
    # collapses a big bundle into one entry)
    return {
        "line": {
            "color": _OTHER_COLORS[idx % len(_OTHER_COLORS)],
            "dash": _OTHER_DASHES[idx % len(_OTHER_DASHES)],
            "width": 1.5,
        },
        "showlegend": True,
        "zorder": 0,
        "meta": {"role": "other"},
    }


def _line_styles(data_df: pd.DataFrame, datasets: list) -> dict:
    """Line properties per dataset, numbered within each data type.

    Assigned once per figure so a dataset keeps its style in every panel
    (main and bias) whatever is skipped in between.
    """
    dtypes = data_df.drop_duplicates("data_id").set_index("data_id")["data_type"]
    counts: dict[str, int] = {}
    styles = {}
    for dataset in datasets:
        dtype = str(dtypes.get(dataset, "other"))
        styles[dataset] = _get_line_properties(dtype, counts.get(dtype, 0))
        counts[dtype] = counts.get(dtype, 0) + 1
    return styles


# Legend centred below the axes, as in the static figures. Plotly grows the
# bottom margin to fit however many rows the dataset names need; the paper
# offset is recomputed per figure by _finish_legends so that the gap between
# the plot and the legend stays at least _LEGEND_GAP_PX (room for the tick
# labels and the x-axis title) for legends up to _LEGEND_MAX_PX tall.
_LEGEND_GAP_PX = 62
_LEGEND_MAX_PX = 80  # four rows of entries
_LEGEND_BELOW = {
    "orientation": "h",
    "yanchor": "top",
    "y": -0.2,
    "xanchor": "center",
    "x": 0.5,
    "bgcolor": "rgba(255,255,255,0.85)",
    "bordercolor": "#ddd",
    "borderwidth": 1,
    "font": {"size": 11},
}

# More comparison datasets than this share a single legend entry.
_MAX_OTHER_LEGEND = 8


def _is_other_trace(trace: Any) -> bool:
    meta = getattr(trace, "meta", None)
    return isinstance(meta, dict) and meta.get("role") == "other"


def _place_legend_below(fig: go.Figure) -> None:
    """Turn a below-the-axes legend's pixel gap into the paper offset Plotly wants."""
    legend = fig.layout.legend
    height = fig.layout.height
    if legend.orientation != "h" or legend.y is None or legend.y >= 0 or not height:
        return
    # Plotly sets the bottom margin to legend height + offset, where the
    # offset is this paper fraction of the plot height that remains; solving
    # that for the fraction gives a fixed pixel gap below the plot.
    margin = fig.layout.margin
    top = margin.t if margin.t is not None else 100
    available = height - top
    legend.y = -_LEGEND_GAP_PX / max(available - _LEGEND_MAX_PX - _LEGEND_GAP_PX, 50)


def _drop_figure_title(fig: go.Figure) -> None:
    """Remove the in-figure title: the report card already names the variable.

    The top margin that made room for it shrinks accordingly, in the
    responsive-grid hints (``layout.meta.responsive``) too.
    """
    if not fig.layout.title.text:
        return
    fig.layout.title.text = ""
    margin = fig.layout.margin
    top = margin.t if margin.t is not None else 100
    fig.layout.margin.t = max(top - 40, 44)
    meta = fig.layout.meta
    if isinstance(meta, dict) and "responsive" in meta:
        for key in ("marginWide", "marginNarrow"):
            hint = meta["responsive"].get(key)
            if hint and "t" in hint:
                hint["t"] = max(hint["t"] - 40, 44)
        fig.layout.meta = meta


def _finish_legends(figures: dict[str, go.Figure]) -> dict[str, go.Figure]:
    """Make every drawn line explainable from the legend, drop in-figure titles.

    Traces that share a legend group (a dataset's main and bias panel lines)
    keep one entry. When the grey dashed comparison bundle has more than
    ``_MAX_OTHER_LEGEND`` datasets, its entries are replaced by a single
    "n other datasets" entry that toggles the whole bundle.
    """
    for fig in figures.values():
        _drop_figure_title(fig)
        _place_legend_below(fig)
        others: list[str] = []
        for trace in fig.data:
            if _is_other_trace(trace):
                key = trace.legendgroup or trace.name or ""
                if key not in others:
                    others.append(key)
        collapse = len(others) > _MAX_OTHER_LEGEND
        seen: set[str] = set()
        for trace in fig.data:
            if trace.showlegend is False:
                continue
            key = trace.legendgroup or trace.name
            if not key:
                continue
            if collapse and _is_other_trace(trace):
                trace.legendgroup = "other"
                trace.showlegend = False
                continue
            trace.showlegend = key not in seen
            seen.add(key)
        if collapse:
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="lines",
                    name=f"{len(others)} other datasets",
                    legendgroup="other",
                    showlegend=True,
                    hoverinfo="skip",
                    line={"color": _OTHER_LINE_COLOR, "dash": "dash", "width": 1.5},
                    meta={"role": "other"},
                )
            )
    return figures


def _with_finished_legends(
    builder: Callable[..., dict[str, go.Figure]],
) -> Callable[..., dict[str, go.Figure]]:
    def build(*args: Any, **kwargs: Any) -> dict[str, go.Figure]:
        return _finish_legends(builder(*args, **kwargs))

    build.__name__ = builder.__name__
    build.__doc__ = builder.__doc__
    return build


def _base_layout(**kwargs: Any) -> dict:
    base = {
        "font": _PLOT_FONT,
        "paper_bgcolor": "white",
        "plot_bgcolor": "white",
        "hoverlabel": {"font": {"family": _PLOT_FONT["family"], "size": 12}},
        "legend": {
            "bgcolor": "rgba(255,255,255,0.9)",
            "bordercolor": "#e3e3df",
            "borderwidth": 1,
            "font": {"size": 11},
        },
        "colorway": _SEABORN_COLORS,
    }
    base.update(kwargs)
    return base


def _plot_hlines(figure: go.Figure, variables_df: pd.DataFrame, var_id: str) -> None:
    """Plot horizontal lines.

    Call it after the traces are added: Plotly's ``add_hline`` skips a
    subplot that has no trace yet, so on a figure with a bias panel the
    guides would otherwise be dropped silently.
    """
    variables_row = _variable_row(var_id, variables_df)
    for col in ("reasonable_min", "reasonable_max"):
        if variables_row.empty or col not in variables_row:
            continue
        val = variables_row[col].array[0]
        if np.isnan(val):
            continue
        figure.add_hline(y=val, line_dash="dash")


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def build_map_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Heatmap maps with coastlines; reference + bias (model − reference) layout when possible."""
    coast_lons, coast_lats = _coastlines()
    figures: dict[str, go.Figure] = {}
    var_cols = get_var_cols(data_df)
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_datasets_all = _get_ref_datasets(data_df, metrics_df)

    for var_id in var_cols:
        long_name, units = _var_label(var_id, variables_df)
        vmin, vmax = _data_range(data_df[var_id], var_id)
        cs = _colorscale_for(var_id)
        bias_cs = _bias_colorscale_for(var_id)

        valid_datasets = [
            ds
            for ds in all_datasets
            if not data_df[data_df["data_id"] == ds][var_id].isna().all()
        ]
        if not valid_datasets:
            continue

        def _pivot_for(dataset: str) -> pd.DataFrame | None:
            sub = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            sv = sub[["latitude", "longitude", var_id]].copy()
            if sv.empty:
                return None
            sv["lon"] = sv["longitude"].apply(lambda x: x - 360 if x > 180 else x)
            p = (
                sv.groupby(["latitude", "lon"], as_index=False)[var_id]
                .mean()
                .pivot(index="latitude", columns="lon", values=var_id)
                .sort_index(axis=1)
            )
            return p if not p.empty else None

        valid_refs = [r for r in ref_datasets_all if r in valid_datasets]
        ref_pivots_list = [(r, _pivot_for(r)) for r in valid_refs]
        ref_pivots_list = [(r, p) for r, p in ref_pivots_list if p is not None]
        if ref_pivots_list:
            ref_pivot = _combine_pivots([p for _, p in ref_pivots_list])
            ref_label = (
                ref_pivots_list[0][0] if len(ref_pivots_list) == 1 else "Multi-obs mean"
            )
        else:
            ref_pivot = None
            ref_label = None
        non_ref = [ds for ds in valid_datasets if ds not in valid_refs]
        has_bias = ref_pivot is not None and bool(non_ref)
        # No reference at all: keep the model | reference | bias layout, with
        # the two missing columns as labelled placeholders, so the reader sees
        # that the comparison is absent rather than a different kind of figure.
        placeholders = ref_pivot is None and bool(non_ref)

        if has_bias:
            ncols = 3
            n_model_rows = len(non_ref)
            show_ref_section = len(valid_refs) > 1
            n_ref_rows = (
                (len(valid_refs) + ncols - 1) // ncols if show_ref_section else 0
            )
            nrows = n_ref_rows + n_model_rows
            titles: list[str] = []
            for r in range(n_ref_rows):
                for c in range(ncols):
                    idx = r * ncols + c
                    if idx < len(valid_refs):
                        titles.append(f"<b>{valid_refs[idx]}</b>")
            # Model | observations | bias, left to right (user request
            # 2026-09-24): the eye compares the first two, the third carries
            # the number.  Matches the static three-panel layout.
            for ds in non_ref:
                mp_t = _pivot_for(ds)
                bias_note = ""
                if mp_t is not None:
                    bmean = _weighted_mean(
                        mp_t.subtract(ref_pivot).dropna(how="all"),
                    )
                    if np.isfinite(bmean):
                        bias_note = (
                            f"<br><span style='font-weight:400'>mean "
                            f"{bmean:+.3g}{f' {units}' if units else ''}</span>"
                        )
                titles += [
                    f"<b>{ds}</b>",
                    f"<b>{ref_label}</b>",
                    f"<b>{ds}</b> − {ref_label}{bias_note}",
                ]
            # Compute shared symmetric bias range across all non-ref datasets
            bias_vals: list[float] = []
            for ds in non_ref:
                mp = _pivot_for(ds)
                if mp is not None:
                    bv = mp.subtract(ref_pivot).values
                    bias_vals.extend(bv[np.isfinite(bv)].tolist())
            arr = np.array(bias_vals) if bias_vals else np.array([0.0, 1.0])
            bias_abs = float(
                max(
                    abs(float(np.percentile(arr, 2))),
                    abs(float(np.percentile(arr, 98))),
                ),
            )
            if bias_abs == 0:
                bias_abs = 1.0
        elif placeholders:
            ncols = 3
            nrows = len(non_ref)
            titles = []
            for ds in non_ref:
                titles += [f"<b>{ds}</b>", "Reference", f"<b>{ds}</b> − reference"]
        else:
            ncols = min(len(valid_datasets), 3)
            nrows = max(1, (len(valid_datasets) + ncols - 1) // ncols)
            titles = [str(ds) for ds in valid_datasets]

        if has_bias:
            specs: list[list[dict | None]] = []
            for r in range(n_ref_rows):
                row_specs: list[dict | None] = []
                for c in range(ncols):
                    idx = r * ncols + c
                    row_specs.append({} if idx < len(valid_refs) else None)
                specs.append(row_specs)
            for _ in range(n_model_rows):
                specs.append([{}, {}, {}])
        else:
            specs = None
        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=titles,
            specs=specs,
            horizontal_spacing=0.05,
            vertical_spacing=(min(0.08, 0.5 / (nrows - 1)) if nrows > 1 else 0),
        )

        lon_ticks = {
            "tickvals": [-120, -60, 0, 60, 120],
            "ticktext": ["120°W", "60°W", "0°", "60°E", "120°E"],
        }
        lat_ticks = {
            "tickvals": [-60, -30, 0, 30, 60],
            "ticktext": ["60°S", "30°S", "0°", "30°N", "60°N"],
        }

        def _add_panel(
            pivot: pd.DataFrame,
            row: int,
            col: int,
            colorscale: str,
            zmin: float,
            zmax: float,
            cb_dict: dict | None,
            name: str,
        ) -> None:
            fig.add_trace(
                go.Heatmap(
                    z=pivot.values,
                    x=pivot.columns.tolist(),
                    y=pivot.index.tolist(),
                    colorscale=colorscale,
                    zmin=zmin,
                    zmax=zmax,
                    colorbar=cb_dict,
                    showscale=cb_dict is not None,
                    name=name,
                    hovertemplate=(
                        "lon %{x:.1f}°  lat %{y:.1f}°"
                        f"<br><b>{var_id}</b>: %{{z:.4g}} {units}"
                        "<extra>" + str(name) + "</extra>"
                    ),
                ),
                row=row,
                col=col,
            )
            if coast_lons:
                fig.add_trace(
                    go.Scatter(
                        x=coast_lons,
                        y=coast_lats,
                        mode="lines",
                        line={"color": "rgba(20,20,20,0.80)", "width": 0.6},
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=row,
                    col=col,
                )
            fig.update_xaxes(
                range=[-180, 180],
                showgrid=True,
                gridcolor="#ececea",
                zeroline=True,
                zerolinecolor="rgba(150,150,150,0.4)",
                zerolinewidth=1,
                linecolor="#bbb",
                linewidth=1,
                mirror=True,
                tickfont={"size": 9},
                title_text="Longitude" if row == nrows else "",
                **lon_ticks,
                row=row,
                col=col,
            )
            fig.update_yaxes(
                range=[-90, 90],
                showgrid=True,
                gridcolor="#ececea",
                zeroline=True,
                zerolinecolor="rgba(150,150,150,0.4)",
                zerolinewidth=1,
                linecolor="#bbb",
                linewidth=1,
                mirror=True,
                tickfont={"size": 9},
                title_text="Latitude" if col == 1 else "",
                **lat_ticks,
                row=row,
                col=col,
            )

        def _add_placeholder(row: int, col: int, text: str) -> None:
            """Add an empty, framed panel saying why there is no map in this cell."""
            # an (invisible) trace gives the axes a home; Plotly cannot place
            # the frame of a subplot that no trace refers to
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=row,
                col=col,
            )
            fig.add_shape(
                type="rect",
                x0=-180,
                x1=180,
                y0=-90,
                y1=90,
                fillcolor="#f6f6f4",
                line={"width": 0},
                layer="below",
                row=row,
                col=col,
            )
            fig.add_annotation(
                text=text,
                x=0,
                y=0,
                showarrow=False,
                font={"size": 12, "color": "#7a7a74"},
                row=row,
                col=col,
            )
            frame = {
                "showgrid": False,
                "zeroline": False,
                "showticklabels": False,
                "ticks": "",
                "linecolor": "#cfcfca",
                "linewidth": 1,
                "mirror": True,
                "title_text": "",
            }
            fig.update_xaxes(range=[-180, 180], **frame, row=row, col=col)
            fig.update_yaxes(range=[-90, 90], **frame, row=row, col=col)

        if has_bias:
            ref_cb_shown = False
            bias_cb_shown = False
            if show_ref_section:
                for idx, r_name in enumerate(valid_refs):
                    rrow = idx // ncols + 1
                    rcol = idx % ncols + 1
                    piv = _pivot_for(r_name)
                    if piv is None:
                        continue
                    r_cb = (
                        {
                            "title": {"text": units, "side": "right"},
                            "thickness": 14,
                            "len": 0.85,
                            "x": 1.01,
                            "tickfont": {"size": 10},
                            "outlinewidth": 0,
                        }
                        if not ref_cb_shown
                        else None
                    )
                    _add_panel(piv, rrow, rcol, cs, vmin, vmax, r_cb, r_name)
                    ref_cb_shown = True
            for i, ds in enumerate(non_ref):
                row = n_ref_rows + i + 1
                ref_cb = (
                    {
                        "title": {"text": units, "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.01,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if not ref_cb_shown
                    else None
                )
                ref_name = "" if ref_label is None else ref_label
                mp = _pivot_for(ds)
                if mp is not None:
                    _add_panel(mp, row, 1, cs, vmin, vmax, None, str(ds))
                _add_panel(ref_pivot, row, 2, cs, vmin, vmax, ref_cb, ref_name)
                ref_cb_shown = True
                if mp is None:
                    continue

                bp = mp.subtract(ref_pivot).dropna(how="all").dropna(axis=1, how="all")
                if bp.empty:
                    continue
                bias_cb = (
                    {
                        "title": {"text": f"Δ{units}", "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.09,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if not bias_cb_shown
                    else None
                )
                _add_panel(
                    bp,
                    row,
                    3,
                    bias_cs,
                    -bias_abs,
                    bias_abs,
                    bias_cb,
                    f"{ds} − {ref_label}",
                )
                bias_cb_shown = True
        elif placeholders:
            for i, ds in enumerate(non_ref):
                row = i + 1
                piv = _pivot_for(ds)
                cb = (
                    {
                        "title": {"text": units, "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.01,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if i == 0
                    else None
                )
                if piv is not None:
                    _add_panel(piv, row, 1, cs, vmin, vmax, cb, str(ds))
                _add_placeholder(row, 2, "No reference data")
                _add_placeholder(row, 3, "No bias: no reference data")
        else:
            show_cb = True
            for i, ds in enumerate(valid_datasets):
                row = i // ncols + 1
                col = i % ncols + 1
                piv = _pivot_for(ds)
                if piv is None:
                    continue
                cb = (
                    {
                        "title": {"text": units, "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.01,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if show_cb
                    else None
                )
                _add_panel(piv, row, col, cs, vmin, vmax, cb, ds)
                show_cb = False

        _sync_subplot_axes(fig)

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        # Each map panel should be ~2:1 (width:height) to match 360°×180° lon/lat.
        # Set explicit width so the aspect ratio is correct regardless of browser width.
        _panel_w = 440  # px per column
        _panel_h = 260  # px per row  (440/2 + room for axis labels)
        _h_margin = 130  # t=80 + b=50
        _w_margin = 260 if has_bias else 180  # l + r + colorbars
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                },
                plot_bgcolor="#dce9f5",
                height=nrows * _panel_h + _h_margin,
                width=ncols * _panel_w + _w_margin,
                autosize=False,
                margin={"t": 80, "b": 50, "l": 60, "r": 150 if has_bias else 90},
                # panels are labelled by subplot titles + colorbars; heatmap
                # legend entries render as meaningless color swatches
                showlegend=False,
            ),
        )
        ref_title_texts = {f"<b>{r}</b>" for r in valid_refs} if has_bias else set()
        ref_title_texts.add(f"<b>{ref_label}</b>" if has_bias else "")
        for ann in fig.layout.annotations:
            if ann.xref != "paper":
                continue  # placeholder notes keep their own font
            if has_bias and ann.text in ref_title_texts:
                ann.font = {"size": 11, "color": "#a07000"}
                ann.bgcolor = "rgba(192,134,10,0.08)"
                ann.bordercolor = "#c0860a"
                ann.borderwidth = 1
                ann.borderpad = 3
            else:
                ann.font = {"size": 11, "color": "#333"}

        # In the page the grid re-flows with the card width (see _JS); the
        # explicit width above is the fallback for figures shown elsewhere.
        _tag_responsive_grid(
            fig,
            nrows,
            ncols,
            aspect=0.5,
            wide_min_width=ncols * 250 + (190 if has_bias else 120),
            margin_wide={"t": 80, "b": 50, "l": 50, "r": 125 if has_bias else 75},
            margin_narrow={"t": 80, "b": 50, "l": 50, "r": 30},
        )

        figures[var_id] = fig

    return figures


def build_timeseries_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Annual time series, one figure per variable, all datasets overlaid.

    When a single reference dataset is available, a second panel shows the bias
    (dataset − reference) over the overlapping time range for every non-reference
    dataset.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_dataset = _get_ref_dataset(data_df, metrics_df)

    def _series_for(dataset: str, var_id: str) -> pd.Series | None:
        grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
        sub = grp[["time", var_id]].sort_values("time")
        if sub.empty:
            return None
        return sub.set_index("time")[var_id]

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)

        ref_series = _series_for(ref_dataset, var_id) if ref_dataset else None
        non_ref = [d for d in all_datasets if d != ref_dataset]
        has_bias = ref_series is not None and any(
            _series_for(d, var_id) is not None for d in non_ref
        )

        if has_bias:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.65, 0.35],
                subplot_titles=("", f"Bias (dataset − {ref_dataset})"),
            )
        else:
            fig = go.Figure()

        # Use markers when there are too few points for a visible line.
        n_times = data_df["time"].nunique()
        ts_mode = "lines+markers" if n_times < 3 else "lines"

        styles = _line_styles(data_df, all_datasets)
        for dataset in all_datasets:
            series = _series_for(dataset, var_id)
            if series is None:
                continue
            grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            grp["data_type"].iloc[0]

            trace = go.Scatter(
                x=series.index,
                y=series.values,
                mode=ts_mode,
                name=str(dataset),
                legendgroup=str(dataset),
                **styles[dataset],
            )
            if has_bias:
                fig.add_trace(trace, row=1, col=1)
            else:
                fig.add_trace(trace)

        if has_bias:
            for dataset in all_datasets:
                if dataset == ref_dataset:
                    continue
                series = _series_for(dataset, var_id)
                if series is None:
                    continue
                grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
                grp["data_type"].iloc[0]
                common = series.index.intersection(ref_series.index)
                if common.empty:
                    continue
                bias = series.loc[common] - ref_series.loc[common]
                bias = bias.dropna()
                if bias.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=bias.index,
                        y=bias.values,
                        mode=ts_mode,
                        name=str(dataset),
                        legendgroup=str(dataset),
                        hovertemplate=(
                            f"<b>{dataset} − {ref_dataset}</b><br>"
                            f"%{{x|%Y-%m}}<br>"
                            f"Δ{var_id}: %{{y:.4g}} {units}"
                            "<extra></extra>"
                        ),
                        **styles[dataset],
                    ),
                    row=2,
                    col=1,
                )
            fig.add_hline(
                y=0,
                line={"color": "rgba(0,0,0,0.45)", "width": 1, "dash": "dot"},
                row=2,
                col=1,
            )
        _plot_hlines(fig, variables_df, var_id)

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        layout_kwargs = {
            "title": {
                "text": title_str,
                "font": {"size": 14},
                "x": 0.02,
                "xanchor": "left",
            },
            "legend": _LEGEND_BELOW,
            "margin": {"t": 80, "b": 60, "l": 70, "r": 30},
        }
        if has_bias:
            fig.update_xaxes(**_AXIS_STYLE, row=1, col=1)
            fig.update_xaxes(title_text="Date", **_AXIS_STYLE, row=2, col=1)
            fig.update_yaxes(title_text=units, **_AXIS_STYLE, row=1, col=1)
            fig.update_yaxes(title_text=f"Δ{units}", **_AXIS_STYLE, row=2, col=1)
            layout_kwargs["height"] = 580
        else:
            layout_kwargs["xaxis"] = dict(title_text="Date", **_AXIS_STYLE)
            layout_kwargs["yaxis"] = dict(title_text=units, **_AXIS_STYLE)
            layout_kwargs["height"] = 440
        fig.update_layout(**_base_layout(**layout_kwargs))
        figures[var_id] = fig

    return figures


def build_annual_cycle_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Monthly climatology (annual cycle), one figure per variable, all datasets overlaid.

    When a single reference dataset is available, a second panel shows the bias
    (dataset − reference) for every non-reference dataset.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_dataset = _get_ref_dataset(data_df, metrics_df)

    month_names = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]

    def _series_for(dataset: str, var_id: str) -> pd.Series | None:
        grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
        sub = grp[["month_number", var_id]]
        if sub.empty:
            return None
        return sub.groupby("month_number")[var_id].mean().sort_index()

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)

        ref_series = _series_for(ref_dataset, var_id) if ref_dataset else None
        non_ref = [d for d in all_datasets if d != ref_dataset]
        has_bias = ref_series is not None and any(
            _series_for(d, var_id) is not None for d in non_ref
        )

        if has_bias:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.65, 0.35],
                subplot_titles=("", f"Bias (dataset − {ref_dataset})"),
            )
        else:
            fig = go.Figure()

        styles = _line_styles(data_df, all_datasets)
        for dataset in all_datasets:
            series = _series_for(dataset, var_id)
            if series is None:
                continue
            grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            grp["data_type"].iloc[0]

            trace = go.Scatter(
                x=series.index.tolist(),
                y=series.values.tolist(),
                mode="lines+markers",
                name=str(dataset),
                marker={"size": 6},
                legendgroup=str(dataset),
                hovertemplate=(
                    f"<b>{dataset}</b><br>"
                    f"Month: %{{x:.0f}}<br>"
                    f"{var_id}: %{{y:.4g}} {units}"
                    "<extra></extra>"
                ),
                **styles[dataset],
            )
            if has_bias:
                fig.add_trace(trace, row=1, col=1)
            else:
                fig.add_trace(trace)

        if has_bias:
            for dataset in all_datasets:
                if dataset == ref_dataset:
                    continue
                series = _series_for(dataset, var_id)
                if series is None:
                    continue
                grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
                grp["data_type"].iloc[0]

                aligned = series.reindex(ref_series.index)
                bias = (aligned - ref_series).dropna()
                if bias.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=bias.index.tolist(),
                        y=bias.values.tolist(),
                        mode="lines+markers",
                        name=str(dataset),
                        marker={"size": 5},
                        legendgroup=str(dataset),
                        hovertemplate=(
                            f"<b>{dataset} − {ref_dataset}</b><br>"
                            f"Month: %{{x:.0f}}<br>"
                            f"Δ{var_id}: %{{y:.4g}} {units}"
                            "<extra></extra>"
                        ),
                        **styles[dataset],
                    ),
                    row=2,
                    col=1,
                )
            fig.add_hline(
                y=0,
                line={"color": "rgba(0,0,0,0.45)", "width": 1, "dash": "dot"},
                row=2,
                col=1,
            )
        _plot_hlines(fig, variables_df, var_id)

        x_kwargs = {
            "title_text": "Month",
            "tickvals": list(range(1, 13)),
            "ticktext": month_names,
            **_AXIS_STYLE,
        }
        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        layout_kwargs = {
            "title": {
                "text": title_str,
                "font": {"size": 14},
                "x": 0.02,
                "xanchor": "left",
            },
            "legend": _LEGEND_BELOW,
            "margin": {"t": 80, "b": 60, "l": 70, "r": 30},
        }
        if has_bias:
            fig.update_xaxes(
                **{k: v for k, v in x_kwargs.items() if k != "title_text"},
                row=1,
                col=1,
            )
            fig.update_xaxes(**x_kwargs, row=2, col=1)
            fig.update_yaxes(title_text=units, **_AXIS_STYLE, row=1, col=1)
            fig.update_yaxes(title_text=f"Δ{units}", **_AXIS_STYLE, row=2, col=1)
            layout_kwargs["height"] = 560
        else:
            layout_kwargs["xaxis"] = x_kwargs
            layout_kwargs["yaxis"] = dict(title_text=units, **_AXIS_STYLE)
            layout_kwargs["height"] = 420
        fig.update_layout(**_base_layout(**layout_kwargs))
        figures[var_id] = fig

    return figures


def build_diurnal_cycle_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Hourly climatology (dirunaly cycle), one figure per variable, all datasets overlaid.

    When a single reference dataset is available, a second panel shows the bias
    (dataset − reference) for every non-reference dataset.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_dataset = _get_ref_dataset(data_df, metrics_df)

    def _series_for(dataset: str, var_id: str) -> pd.Series | None:
        grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
        sub = grp[["hour", var_id]]
        if sub.empty:
            return None
        return sub.groupby("hour")[var_id].mean().sort_index()

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)

        ref_series = _series_for(ref_dataset, var_id) if ref_dataset else None
        non_ref = [d for d in all_datasets if d != ref_dataset]
        has_bias = ref_series is not None and any(
            _series_for(d, var_id) is not None for d in non_ref
        )

        if has_bias:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.65, 0.35],
                subplot_titles=("", f"Bias (dataset − {ref_dataset})"),
            )
        else:
            fig = go.Figure()

        styles = _line_styles(data_df, all_datasets)
        for dataset in all_datasets:
            series = _series_for(dataset, var_id)
            if series is None:
                continue
            grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            grp["data_type"].iloc[0]

            trace = go.Scatter(
                x=series.index.tolist(),
                y=series.values.tolist(),
                mode="lines+markers",
                name=str(dataset),
                marker={"size": 6},
                legendgroup=str(dataset),
                hovertemplate=(
                    f"<b>{dataset}</b><br>"
                    f"Hour: %{{x:.0f}}<br>"
                    f"{var_id}: %{{y:.4g}} {units}"
                    "<extra></extra>"
                ),
                **styles[dataset],
            )
            if has_bias:
                fig.add_trace(trace, row=1, col=1)
            else:
                fig.add_trace(trace)

        if has_bias:
            for dataset in all_datasets:
                if dataset == ref_dataset:
                    continue
                series = _series_for(dataset, var_id)
                if series is None:
                    continue
                grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
                grp["data_type"].iloc[0]

                aligned = series.reindex(ref_series.index)
                bias = (aligned - ref_series).dropna()
                if bias.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=bias.index.tolist(),
                        y=bias.values.tolist(),
                        mode="lines+markers",
                        name=str(dataset),
                        marker={"size": 5},
                        legendgroup=str(dataset),
                        hovertemplate=(
                            f"<b>{dataset} − {ref_dataset}</b><br>"
                            f"Hour: %{{x:.0f}}<br>"
                            f"Δ{var_id}: %{{y:.4g}} {units}"
                            "<extra></extra>"
                        ),
                        **styles[dataset],
                    ),
                    row=2,
                    col=1,
                )
            fig.add_hline(
                y=0,
                line={"color": "rgba(0,0,0,0.45)", "width": 1, "dash": "dot"},
                row=2,
                col=1,
            )
        _plot_hlines(fig, variables_df, var_id)

        x_kwargs = {
            "title_text": "Hour",
            "tickvals": list(range(24)),
            "ticktext": list(range(24)),
            **_AXIS_STYLE,
        }
        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        layout_kwargs = {
            "title": {
                "text": title_str,
                "font": {"size": 14},
                "x": 0.02,
                "xanchor": "left",
            },
            "legend": _LEGEND_BELOW,
            "margin": {"t": 80, "b": 60, "l": 70, "r": 30},
        }
        if has_bias:
            fig.update_xaxes(
                **{k: v for k, v in x_kwargs.items() if k != "title_text"},
                row=1,
                col=1,
            )
            fig.update_xaxes(**x_kwargs, row=2, col=1)
            fig.update_yaxes(title_text=units, **_AXIS_STYLE, row=1, col=1)
            fig.update_yaxes(title_text=f"Δ{units}", **_AXIS_STYLE, row=2, col=1)
            layout_kwargs["height"] = 560
        else:
            layout_kwargs["xaxis"] = x_kwargs
            layout_kwargs["yaxis"] = dict(title_text=units, **_AXIS_STYLE)
            layout_kwargs["height"] = 420
        fig.update_layout(**_base_layout(**layout_kwargs))
        figures[var_id] = fig

    return figures


def build_zonal_line_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Zonal mean line plots, one figure per variable, all datasets overlaid.

    When a single reference dataset is available, a second panel shows the bias
    (dataset − reference) as a function of latitude for every non-reference
    dataset.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_dataset = _get_ref_dataset(data_df, metrics_df)

    def _series_for(dataset: str, var_id: str) -> pd.Series | None:
        grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
        sub = grp[["latitude", var_id]]
        if sub.empty:
            return None
        return sub.groupby("latitude")[var_id].mean().sort_index()

    lat_tickvals = [-90, -60, -30, 0, 30, 60, 90]
    lat_ticktext = ["90°S", "60°S", "30°S", "0°", "30°N", "60°N", "90°N"]

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)

        ref_series = _series_for(ref_dataset, var_id) if ref_dataset else None
        non_ref = [d for d in all_datasets if d != ref_dataset]
        has_bias = ref_series is not None and any(
            _series_for(d, var_id) is not None for d in non_ref
        )

        if has_bias:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=True,
                vertical_spacing=0.08,
                row_heights=[0.65, 0.35],
                subplot_titles=("", f"Bias (dataset − {ref_dataset})"),
            )
        else:
            fig = go.Figure()

        styles = _line_styles(data_df, all_datasets)
        for dataset in all_datasets:
            series = _series_for(dataset, var_id)
            if series is None:
                continue
            grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            grp["data_type"].iloc[0]

            trace = go.Scatter(
                x=series.index.tolist(),
                y=series.values.tolist(),
                mode="lines",
                name=str(dataset),
                legendgroup=str(dataset),
                hovertemplate=(
                    f"<b>{dataset}</b><br>lat: %{{x:.1f}}°<br>"
                    f"{var_id}: %{{y:.4g}} {units}<extra></extra>"
                ),
                **styles[dataset],
            )
            if has_bias:
                fig.add_trace(trace, row=1, col=1)
            else:
                fig.add_trace(trace)

        if has_bias:
            for dataset in all_datasets:
                if dataset == ref_dataset:
                    continue
                series = _series_for(dataset, var_id)
                if series is None:
                    continue
                grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
                grp["data_type"].iloc[0]

                common = series.index.intersection(ref_series.index)
                if common.empty:
                    continue
                bias = (series.loc[common] - ref_series.loc[common]).dropna()
                if bias.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=bias.index.tolist(),
                        y=bias.values.tolist(),
                        mode="lines",
                        name=str(dataset),
                        legendgroup=str(dataset),
                        hovertemplate=(
                            f"<b>{dataset} − {ref_dataset}</b><br>"
                            f"lat: %{{x:.1f}}°<br>"
                            f"Δ{var_id}: %{{y:.4g}} {units}"
                            "<extra></extra>"
                        ),
                        **styles[dataset],
                    ),
                    row=2,
                    col=1,
                )
            fig.add_hline(
                y=0,
                line={"color": "rgba(0,0,0,0.45)", "width": 1, "dash": "dot"},
                row=2,
                col=1,
            )
        _plot_hlines(fig, variables_df, var_id)

        # Drawn after the traces: add_vline skips a subplot without traces.
        for lat_ref, label in [(0, "Equator"), (23.5, "N Tropic"), (-23.5, "S Tropic")]:
            line_kwargs = {
                "x": lat_ref,
                "line": {"color": "rgba(150,150,150,0.45)", "width": 1, "dash": "dot"},
            }
            if has_bias:
                fig.add_vline(
                    row=1,
                    col=1,
                    annotation={
                        "text": label,
                        "font": {"size": 8, "color": "#aaa"},
                        "y": 0.02,
                    },
                    **line_kwargs,
                )
                fig.add_vline(row=2, col=1, **line_kwargs)
            else:
                fig.add_vline(
                    annotation={
                        "text": label,
                        "font": {"size": 8, "color": "#aaa"},
                        "y": 0.02,
                    },
                    **line_kwargs,
                )

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        layout_kwargs = {
            "title": {
                "text": title_str,
                "font": {"size": 14},
                "x": 0.02,
                "xanchor": "left",
            },
            "legend": _LEGEND_BELOW,
            "margin": {"t": 80, "b": 60, "l": 70, "r": 30},
        }
        x_kwargs_full = dict(
            title_text="Latitude (°)",
            tickvals=lat_tickvals,
            ticktext=lat_ticktext,
            **_AXIS_STYLE,
        )
        if has_bias:
            fig.update_xaxes(
                tickvals=lat_tickvals,
                ticktext=lat_ticktext,
                **_AXIS_STYLE,
                row=1,
                col=1,
            )
            fig.update_xaxes(**x_kwargs_full, row=2, col=1)
            fig.update_yaxes(title_text=units, **_AXIS_STYLE, row=1, col=1)
            fig.update_yaxes(title_text=f"Δ{units}", **_AXIS_STYLE, row=2, col=1)
            layout_kwargs["height"] = 560
        else:
            layout_kwargs["xaxis"] = x_kwargs_full
            layout_kwargs["yaxis"] = dict(title_text=units, **_AXIS_STYLE)
            layout_kwargs["height"] = 420
        fig.update_layout(**_base_layout(**layout_kwargs))
        figures[var_id] = fig

    return figures


def build_depth_profile_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Depth profile line plots, one figure per variable, all datasets overlaid.

    When a single reference dataset is available, a second panel shows the bias
    (dataset − reference) as a function of depth for every non-reference
    dataset.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_dataset = _get_ref_dataset(data_df, metrics_df)

    def _series_for(dataset: str, var_id: str) -> pd.Series | None:
        grp = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
        cols = list(dict.fromkeys(["depth", var_id]))
        sub = grp[cols]
        if sub.empty:
            return None
        return sub.groupby("depth")[var_id].mean().sort_index()

    # Depth axis ticks: derived from the depth values actually present.
    unique_depths = sorted(data_df["depth"].dropna().unique())
    if unique_depths:
        max_d = max(unique_depths)
        if max_d > 1000:
            step = 1000 if max_d > 2000 else 500
            depth_tickvals = list(range(0, int(max_d) + step, step))
        else:
            depth_tickvals = [0, 200, 400, 600, 800, 1000]
        depth_ticktext = [f"{d}" for d in depth_tickvals]
    else:
        depth_tickvals = [0, 1000, 2000, 3000, 4000, 5000]
        depth_ticktext = ["0", "1000", "2000", "3000", "4000", "5000"]

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue

        long_name, units = _var_label(var_id, variables_df)

        ref_series = _series_for(ref_dataset, var_id) if ref_dataset else None
        non_ref = [d for d in all_datasets if d != ref_dataset]
        has_bias = ref_series is not None and any(
            _series_for(d, var_id) is not None for d in non_ref
        )

        if has_bias:
            fig = make_subplots(
                rows=2,
                cols=1,
                shared_xaxes=False,
                shared_yaxes=True,
                vertical_spacing=0.2,  # both panels have their own x axis title
                row_heights=[0.65, 0.35],
                subplot_titles=("", f"Bias (dataset − {ref_dataset})"),
            )
        else:
            fig = go.Figure()

        try:
            _plot_hlines(fig, variables_df, var_id)
            if hasattr(fig, "layout") and fig.layout.shapes:
                for shape in fig.layout.shapes:
                    if (
                        shape.type == "line"
                        and shape.y0 is not None
                        and shape.y1 is not None
                    ):
                        shape.x0, shape.x1 = shape.y0, shape.y1
                        shape.y0, shape.y1 = 0, 1
                        shape.xref = "x"
                        shape.yref = "y domain"
        except IndexError:
            pass

        styles = _line_styles(data_df, all_datasets)
        for dataset in all_datasets:
            series = _series_for(dataset, var_id)
            if series is None:
                continue

            trace = go.Scatter(
                x=series.values.tolist(),
                y=series.index.tolist(),
                mode="lines",
                name=str(dataset),
                legendgroup=str(dataset),
                hovertemplate=(
                    f"<b>{dataset}</b><br>depth: %{{y:.1f}}m<br>"
                    f"{var_id}: %{{x:.4g}} {units}<extra></extra>"
                ),
                **styles[dataset],
            )
            if has_bias:
                fig.add_trace(trace, row=1, col=1)
            else:
                fig.add_trace(trace)

        if has_bias:
            for dataset in all_datasets:
                if dataset == ref_dataset:
                    continue
                series = _series_for(dataset, var_id)
                if series is None:
                    continue

                common = series.index.intersection(ref_series.index)
                if common.empty:
                    continue
                bias = (series.loc[common] - ref_series.loc[common]).dropna()
                if bias.empty:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=bias.values.tolist(),
                        y=bias.index.tolist(),
                        mode="lines",
                        name=str(dataset),
                        legendgroup=str(dataset),
                        hovertemplate=(
                            f"<b>{dataset} − {ref_dataset}</b><br>"
                            f"depth: %{{y:.1f}}m<br>"
                            f"Δ{var_id}: %{{x:.4g}} {units}"
                            "<extra></extra>"
                        ),
                        **styles[dataset],
                    ),
                    row=2,
                    col=1,
                )
            fig.add_vline(
                x=0,
                line={"color": "rgba(0,0,0,0.45)", "width": 1, "dash": "dot"},
                row=2,
                col=1,
            )

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        layout_kwargs = {
            "title": {
                "text": title_str,
                "font": {"size": 14},
                "x": 0.02,
                "xanchor": "left",
            },
            "legend": _LEGEND_BELOW,
            "margin": {"t": 80, "b": 60, "l": 70, "r": 30},
        }

        y_kwargs_full = dict(
            title_text="Depth [m]",
            tickvals=depth_tickvals,
            ticktext=depth_ticktext,
            autorange="reversed",
            **_AXIS_STYLE,
        )

        if has_bias:
            fig.update_yaxes(**y_kwargs_full, row=1, col=1)
            fig.update_yaxes(
                autorange="reversed",
                tickvals=depth_tickvals,
                ticktext=depth_ticktext,
                **_AXIS_STYLE,
                row=2,
                col=1,
            )
            fig.update_xaxes(title_text=units, **_AXIS_STYLE, row=1, col=1)
            fig.update_xaxes(title_text=f"Δ{units}", **_AXIS_STYLE, row=2, col=1)
            layout_kwargs["height"] = 560
        else:
            layout_kwargs["yaxis"] = y_kwargs_full
            layout_kwargs["xaxis"] = dict(title_text=units, **_AXIS_STYLE)
            layout_kwargs["height"] = 420

        fig.update_layout(**_base_layout(**layout_kwargs))
        figures[var_id] = fig

    return figures


def build_zonal_profile_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Zonal mean profile heatmaps (pressure × latitude); reference + bias layout when possible."""
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    ref_datasets_all = _get_ref_datasets(data_df, metrics_df)

    for var_id in get_var_cols(data_df):
        long_name, units = _var_label(var_id, variables_df)
        vmin, vmax = _data_range(data_df[var_id], var_id)
        cs = _colorscale_for(var_id)
        bias_cs = _bias_colorscale_for(var_id)

        valid_datasets = [
            ds
            for ds in all_datasets
            if not data_df[data_df["data_id"] == ds][var_id].isna().all()
        ]
        if not valid_datasets:
            continue

        plev_ticks = [1000, 700, 500, 300, 200, 100, 50, 20, 10]
        lat_ticks = {
            "tickvals": [-60, -30, 0, 30, 60],
            "ticktext": ["60°S", "30°S", "0°", "30°N", "60°N"],
        }

        def _pivot_for(dataset: str) -> pd.DataFrame | None:
            sub = data_df[data_df["data_id"] == dataset].dropna(subset=[var_id])
            try:
                p = sub.pivot_table(
                    index="air_pressure",
                    columns="latitude",
                    values=var_id,
                    aggfunc="mean",
                )
                p = p.dropna(how="all").dropna(axis=1, how="all")
            except Exception:
                return None
            if p.empty:
                return None
            p.index = p.index / 100
            return p

        valid_refs = [r for r in ref_datasets_all if r in valid_datasets]
        ref_pivots_list = [(r, _pivot_for(r)) for r in valid_refs]
        ref_pivots_list = [(r, p) for r, p in ref_pivots_list if p is not None]
        if ref_pivots_list:
            ref_pivot = _combine_pivots([p for _, p in ref_pivots_list])
            ref_label = (
                ref_pivots_list[0][0] if len(ref_pivots_list) == 1 else "Multi-obs mean"
            )
        else:
            ref_pivot = None
            ref_label = None
        non_ref = [ds for ds in valid_datasets if ds not in valid_refs]
        has_bias = ref_pivot is not None and bool(non_ref)

        if has_bias:
            nrows, ncols = len(non_ref), 2
            titles: list[str] = []
            for ds in non_ref:
                titles += [f"<b>{ref_label}</b>", f"<b>{ds}</b> − {ref_label}"]
            bias_vals: list[float] = []
            for ds in non_ref:
                mp = _pivot_for(ds)
                if mp is not None:
                    bv = mp.subtract(ref_pivot).values
                    bias_vals.extend(bv[np.isfinite(bv)].tolist())
            arr = np.array(bias_vals) if bias_vals else np.array([0.0, 1.0])
            bias_abs = float(
                max(
                    abs(float(np.percentile(arr, 2))),
                    abs(float(np.percentile(arr, 98))),
                ),
            )
            if bias_abs == 0:
                bias_abs = 1.0
        else:
            ncols = min(len(valid_datasets), 3)
            nrows = max(1, (len(valid_datasets) + ncols - 1) // ncols)
            titles = [str(ds) for ds in valid_datasets]

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=titles,
            vertical_spacing=0.12,
            horizontal_spacing=0.07,
        )

        def _add_panel(
            pivot: pd.DataFrame,
            row: int,
            col: int,
            colorscale: str,
            zmin: float,
            zmax: float,
            cb_dict: dict | None,
            name: str,
        ) -> None:
            fig.add_trace(
                go.Heatmap(
                    z=pivot.values,
                    x=pivot.columns.tolist(),
                    y=pivot.index.tolist(),
                    colorscale=colorscale,
                    zmin=zmin,
                    zmax=zmax,
                    colorbar=cb_dict,
                    showscale=cb_dict is not None,
                    name=name,
                    hovertemplate=(
                        "lat: %{x:.1f}°<br>pressure: %{y:.0f} hPa"
                        f"<br><b>{var_id}</b>: %{{z:.4g}} {units}"
                        "<extra>" + str(name) + "</extra>"
                    ),
                ),
                row=row,
                col=col,
            )
            fig.update_yaxes(
                type="log",
                autorange="reversed",
                tickvals=plev_ticks,
                ticktext=[str(p) for p in plev_ticks],
                title_text="Pressure (hPa)" if col == 1 else "",
                **_AXIS_STYLE,
                row=row,
                col=col,
            )
            fig.update_xaxes(
                title_text="Latitude" if row == nrows else "",
                **lat_ticks,
                **_AXIS_STYLE,
                row=row,
                col=col,
            )

        if has_bias:
            ref_cb_shown = False
            bias_cb_shown = False
            for i, ds in enumerate(non_ref):
                row = i + 1
                ref_cb = (
                    {
                        "title": {"text": units, "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.01,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if not ref_cb_shown
                    else None
                )
                ref_name = "" if ref_label is None else ref_label
                _add_panel(ref_pivot, row, 1, cs, vmin, vmax, ref_cb, ref_name)
                ref_cb_shown = True

                mp = _pivot_for(ds)
                if mp is None:
                    continue
                bp = mp.subtract(ref_pivot).dropna(how="all").dropna(axis=1, how="all")
                if bp.empty:
                    continue
                bias_cb = (
                    {
                        "title": {"text": f"Δ{units}", "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.09,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if not bias_cb_shown
                    else None
                )
                _add_panel(
                    bp,
                    row,
                    2,
                    bias_cs,
                    -bias_abs,
                    bias_abs,
                    bias_cb,
                    f"{ds} − {ref_label}",
                )
                bias_cb_shown = True
        else:
            show_cb = True
            for i, ds in enumerate(valid_datasets):
                row = i // ncols + 1
                col = i % ncols + 1
                piv = _pivot_for(ds)
                if piv is None:
                    continue
                cb = (
                    {
                        "title": {"text": units, "side": "right"},
                        "thickness": 14,
                        "len": 0.85,
                        "x": 1.01,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    }
                    if show_cb
                    else None
                )
                _add_panel(piv, row, col, cs, vmin, vmax, cb, ds)
                show_cb = False

        _sync_subplot_axes(fig)

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                },
                height=max(400 * nrows + 120, 520),
                margin={"t": 80, "b": 60, "l": 80, "r": 150 if has_bias else 90},
                showlegend=False,
            ),
        )
        for ann in fig.layout.annotations:
            if has_bias and ann.text and ref_label in ann.text and "−" not in ann.text:
                ann.font = {"size": 11, "color": "#a07000"}
                ann.bgcolor = "rgba(192,134,10,0.08)"
                ann.bordercolor = "#c0860a"
                ann.borderwidth = 1
                ann.borderpad = 3
            else:
                ann.font = {"size": 11, "color": "#333"}
        figures[var_id] = fig

    return figures


def build_bar_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    _metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Horizontal bar chart for scalar (0-D) diagnostics, one figure per variable.

    Each dataset appears as one bar, sorted by value.  The ``to_benchmark``
    dataset is highlighted in blue; reference datasets in gold; all other datasets
    (e.g. the CMIP6 ensemble used for context) in light grey.
    """
    type_color = {
        "to_benchmark": "#4C72B0",
        "reference": "#c0860a",
        "other": "#aaaaaa",
    }
    figures: dict[str, go.Figure] = {}

    for var_id in get_var_cols(data_df):
        sub = data_df[["data_id", "data_type", var_id]].dropna(subset=[var_id]).copy()
        if sub.empty:
            continue
        long_name, units = _var_label(var_id, variables_df)

        # Sort: to_benchmark always on top; within each type sort by value
        type_order = {"to_benchmark": 0, "reference": 1, "other": 2}
        sub["_type_rank"] = sub["data_type"].map(type_order).fillna(3)
        sub = sub.sort_values(["_type_rank", var_id], ascending=[True, True])

        colors = [type_color.get(str(t), "#aaaaaa") for t in sub["data_type"]]
        # Strip long id prefixes for display (keep the model name after last _)
        y_labels = sub["data_id"].tolist()

        # The bars start at zero, else their lengths would mislead; pad the
        # ends with a bar so text labels are not clipped
        x_vals = sub[var_id].tolist()
        x_min, x_max = min(0.0, *x_vals), max(0.0, *x_vals)
        x_pad = ((x_max - x_min) or 1.0) * 0.15
        x_range = [x_min - x_pad if x_min < 0 else 0.0, x_max + x_pad]
        if x_min < 0 and x_max == 0:
            x_range[1] = 0.0

        bars = go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3g}" for v in x_vals],
            textposition="outside",
            cliponaxis=False,
            showlegend=False,
            hovertemplate="%{y}: %{x:.4g}<extra></extra>",
        )

        # Legend pseudo-traces (invisible, just for legend)
        legend_traces = []
        for dtype, color in type_color.items():
            if dtype in sub["data_type"].values:
                legend_traces.append(
                    go.Bar(
                        x=[None],
                        y=[None],
                        orientation="h",
                        name={
                            "to_benchmark": "Model",
                            "reference": "Reference",
                            "other": "Other",
                        }.get(dtype, dtype),
                        marker_color=color,
                        showlegend=True,
                    ),
                )

        fig = go.Figure([bars, *legend_traces])
        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                },
                height=max(150 + 34 * len(sub), 220),
                margin={"t": 70, "b": 50, "l": 240, "r": 80},
                legend=_LEGEND_BELOW,
            ),
            xaxis={
                **_AXIS_STYLE,
                "title": {"text": units or var_id},
                "range": x_range,
            },
            # Horizontal bars draw the first category at the bottom; reversed,
            # the benchmarked model (sorted first) ends up on top.
            yaxis={**_AXIS_STYLE, "title": "", "autorange": "reversed"},
            barmode="overlay",
        )
        figures[var_id] = fig

    return figures


def build_histogram_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    _metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Histogram diagnostics, one figure per density variable, all datasets overlaid.

    Each density variable (e.g., density_pr_global) is plotted as a line chart
    showing density vs bin center. Reference datasets are shown in black; the
    model being benchmarked in blue (with the seaborn palette for multiple
    benchmark models); all other datasets in grey.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())
    density_cols = get_density_cols(data_df)

    for density_col in density_cols:
        var_id = density_col.replace("density_", "")
        sub = data_df[["data_id", "data_type", var_id, density_col]].dropna(
            subset=[density_col],
        )
        if sub.empty:
            continue
        long_name, units = _var_label(var_id, variables_df)

        fig = go.Figure()
        styles = _line_styles(data_df, all_datasets)

        for dataset in all_datasets:
            ds_sub = sub[sub["data_id"] == dataset].sort_values(var_id)
            if ds_sub.empty:
                continue

            fig.add_trace(
                go.Scatter(
                    x=ds_sub[var_id].values,
                    y=ds_sub[density_col].values,
                    mode="lines",
                    name=str(dataset),
                    legendgroup=str(dataset),
                    line=styles[dataset]["line"],
                    meta=styles[dataset]["meta"],
                    hovertemplate=(
                        f"<b>{dataset}</b><br>"
                        f"{var_id}: %{{x:.4g}} {units}<br>"
                        f"density: %{{y:.4g}}<extra></extra>"
                    ),
                ),
            )

        title_str = f"<b>{long_name}</b>" + (f"  [{units}]" if units else "")
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                },
                legend=_LEGEND_BELOW,
                margin={"t": 80, "b": 60, "l": 70, "r": 30},
                height=440,
            ),
            xaxis={
                **_AXIS_STYLE,
                "title": {"text": units or var_id},
            },
            yaxis={
                **_AXIS_STYLE,
                "title": {"text": "Density"},
            },
        )
        figures[var_id] = fig

    return figures


def build_hovmoller_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
) -> dict[str, go.Figure]:
    """Hovmöller diagrams: longitude × time heatmaps of meridional-mean anomalies.

    One figure per variable; one heatmap per dataset (stacked vertically).
    Default: x-axis = longitude, y-axis = time.
    An axis-swap toggle button is embedded in the figure.
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())

    lon_ticks = {
        "tickvals": [0, 60, 120, 180, 240, 300, 360],
        "ticktext": ["0°", "60°E", "120°E", "180°", "120°W", "60°W", "360°"],
    }

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)
        cs = _hovmoller_colorscale_for(var_id)

        valid_datasets = [
            ds
            for ds in all_datasets
            if not data_df[data_df["data_id"] == ds][var_id].isna().all()
        ]
        if not valid_datasets:
            continue

        def _pivot_for(dataset: str, _vid: str = var_id) -> pd.DataFrame | None:
            sub = data_df[data_df["data_id"] == dataset].dropna(subset=[_vid])
            try:
                p = sub.pivot_table(
                    index="time",  # rows = time
                    columns="longitude",  # columns = longitude
                    values=_vid,
                    aggfunc="mean",
                )
                p = p.dropna(how="all").dropna(axis=1, how="all")
                p.index = p.index.astype(str).str[:10]  # YYYY-MM-DD
            except Exception:
                return None
            return p if not p.empty else None

        # Collect pivot tables in dataset order
        pivots: list[pd.DataFrame] = []
        ds_order: list[str] = []
        for ds in valid_datasets:
            pv = _pivot_for(ds)
            if pv is not None:
                pivots.append(pv)
                ds_order.append(ds)
        if not pivots:
            continue

        all_vals: list[float] = []
        for pv in pivots:
            v = pv.values[np.isfinite(pv.values)]
            all_vals.extend(v.tolist())
        arr = np.array(all_vals)
        abs_max = float(
            max(abs(float(np.percentile(arr, 2))), abs(float(np.percentile(arr, 98)))),
        )
        if abs_max == 0:
            abs_max = 1.0
        zmin, zmax = -abs_max, abs_max

        nrows = len(pivots)
        # Do NOT share or match axes here: the transpose buttons swap each
        # panel's x/y between numeric (lon) and categorical (time), which a
        # matched-axis group would break.
        fig = make_subplots(
            rows=nrows,
            cols=1,
            shared_xaxes=False,
            vertical_spacing=0.06,
            subplot_titles=[str(ds) for ds in ds_order],
        )

        for row_i, (dataset, pv) in enumerate(zip(ds_order, pivots), start=1):
            fig.add_trace(
                go.Heatmap(
                    x=pv.columns.tolist(),  # longitude (default)
                    y=pv.index.tolist(),  # time strings (default)
                    z=pv.values.tolist(),
                    colorscale=cs,
                    zmin=zmin,
                    zmax=zmax,
                    colorbar={
                        "title": {"text": units or var_id, "side": "right"},
                        "len": 1 / nrows,
                        "y": 1 - (row_i - 0.5) / nrows,
                        "yanchor": "middle",
                        "thickness": 14,
                        "tickfont": {"size": 10},
                    },
                    showscale=(row_i == 1),
                    hovertemplate=(
                        "lon: %{x:.1f}°<br>time: %{y}<br>"
                        f"{var_id}: %{{z:.4g}} {units}<extra>{dataset}</extra>"
                    ),
                ),
                row=row_i,
                col=1,
            )
            fig.update_yaxes(
                title_text="Time",
                autorange="reversed",
                **_AXIS_STYLE,
                row=row_i,
                col=1,
            )
            fig.update_xaxes(
                title_text="Longitude" if row_i == nrows else "",
                **lon_ticks,
                **_AXIS_STYLE,
                row=row_i,
                col=1,
            )

        # ---- Axis-swap toggle button ------------------------------------
        # Axis layout keys: row 1 → "xaxis"/"yaxis", row 2 → "xaxis2"/"yaxis2", …
        def _ax(prefix: str, i: int) -> str:
            return prefix if i == 0 else f"{prefix}{i + 1}"

        # Extents of the two coordinates, for the page's range controls
        # (sliders + text boxes above the plot; see _renderRanges in _JS).
        lon_lo = float(min(pv.columns.min() for pv in pivots))
        lon_hi = float(max(pv.columns.max() for pv in pivots))
        time_lo = min(str(pv.index.min()) for pv in pivots)
        time_hi = max(str(pv.index.max()) for pv in pivots)
        ranges_meta = {
            "lon": {"label": "Longitude", "min": lon_lo, "max": lon_hi, "unit": "°"},
            "time": {"label": "Time", "min": time_lo, "max": time_hi, "type": "date"},
            "panels": [
                {"x": _ax("xaxis", i), "y": _ax("yaxis", i)} for i in range(nrows)
            ],
        }

        # Trace-data args for each orientation
        lon_x_trace = {
            "x": [pv.columns.tolist() for pv in pivots],
            "y": [pv.index.tolist() for pv in pivots],
            "z": [pv.values.tolist() for pv in pivots],
            "hovertemplate": [
                f"lon: %{{x:.1f}}°<br>time: %{{y}}<br>{var_id}: %{{z:.4g}} {units}<extra>{ds}</extra>"
                for ds in ds_order
            ],
        }
        time_x_trace = {
            "x": [pv.index.tolist() for pv in pivots],
            "y": [pv.columns.tolist() for pv in pivots],
            "z": [pv.values.T.tolist() for pv in pivots],
            "hovertemplate": [
                f"time: %{{x}}<br>lon: %{{y:.1f}}°<br>{var_id}: %{{z:.4g}} {units}<extra>{ds}</extra>"
                for ds in ds_order
            ],
        }

        # Layout args for each (orientation × longitude-direction) combination.
        # Each button is fully self-contained so no client-side state is needed.
        lon_x_layout_we: dict[str, Any] = {}  # Lon × Time, W → E (default)
        lon_x_layout_ew: dict[str, Any] = {}  # Lon × Time, E → W
        time_x_layout_we: dict[str, Any] = {}  # Time × Lon, W → E
        time_x_layout_ew: dict[str, Any] = {}  # Time × Lon, E → W
        for i in range(nrows):
            xa, ya = _ax("xaxis", i), _ax("yaxis", i)
            _lon_we = {
                "title": {"text": "Longitude"},
                "autorange": True,
                **lon_ticks,
                **_AXIS_STYLE,
            }
            _lon_ew = {
                "title": {"text": "Longitude"},
                "autorange": "reversed",
                **lon_ticks,
                **_AXIS_STYLE,
            }
            _time_rv = {
                "title": {"text": "Time"},
                "autorange": "reversed",
                **_AXIS_STYLE,
            }
            _time_fw = {"title": {"text": "Time"}, "autorange": True, **_AXIS_STYLE}
            lon_x_layout_we[xa] = _lon_we
            lon_x_layout_we[ya] = _time_rv
            lon_x_layout_ew[xa] = _lon_ew
            lon_x_layout_ew[ya] = _time_rv
            time_x_layout_we[xa] = _time_fw
            time_x_layout_we[ya] = _lon_we
            time_x_layout_ew[xa] = _time_fw
            time_x_layout_ew[ya] = _lon_ew

        _btn_style = {
            "type": "buttons",
            "direction": "left",
            "pad": {"t": 8, "b": 4},
            "bgcolor": "#eef3fa",
            "bordercolor": "#aab8cc",
            "borderwidth": 1,
            "font": {"size": 11, "color": "#1e2535"},
        }
        title_str = f"<b>{long_name}</b> — Hovmöller (meridional-mean anomaly)" + (
            f"  [{units}]" if units else ""
        )
        panel_height = max(400, 320 * nrows)
        # buttons sit just above the panel titles, below the figure title
        _btn_y = 1.0 + 22.0 / max(panel_height - 170, 100)
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                    "y": 0.985,
                    "yanchor": "top",
                },
                margin={"t": 110, "b": 60, "l": 90, "r": 90},
                height=panel_height,
                showlegend=False,
            ),
            updatemenus=[
                {
                    **_btn_style,
                    "x": 0.0,
                    "xanchor": "left",
                    "y": _btn_y,
                    "yanchor": "bottom",
                    "buttons": [
                        {
                            "label": " Lon × Time ",
                            "method": "update",
                            "args": [lon_x_trace, lon_x_layout_we],
                        },
                        {
                            "label": " Lon × Time  E→W ",
                            "method": "update",
                            "args": [lon_x_trace, lon_x_layout_ew],
                        },
                    ],
                },
                {
                    **_btn_style,
                    "x": 0.55,
                    "xanchor": "left",
                    "y": _btn_y,
                    "yanchor": "bottom",
                    "buttons": [
                        {
                            "label": " Time × Lon ",
                            "method": "update",
                            "args": [time_x_trace, time_x_layout_we],
                        },
                        {
                            "label": " Time × Lon  E→W ",
                            "method": "update",
                            "args": [time_x_trace, time_x_layout_ew],
                        },
                    ],
                },
            ],
            # The page replaces the four Plotly buttons with two segmented
            # toggles (axes, direction); each combination maps onto one of the
            # buttons above, so the arguments are stored only once.
            meta={
                "toggles": {
                    "groups": [
                        {"label": "Axes", "options": ["Lon × Time", "Time × Lon"]},
                        {"label": "Direction", "options": ["W → E", "E → W"]},
                    ],
                    "buttons": [[[0, 0], [0, 1]], [[1, 0], [1, 1]]],
                },
                "ranges": ranges_meta,
            },
        )
        figures[var_id] = fig

    return figures


def build_qbo_figures(
    data_df: pd.DataFrame,
    variables_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,  # noqa: ARG001
) -> dict[str, go.Figure]:
    """QBO: equatorial stratospheric ua on a time × pressure heatmap.

    Layout (per variable):
      Left 80%:  QBO heatmap — x = time, y = pressure (log, 100 → 1 hPa), one row per dataset
      Right 20%: QBO amplitude profile — std(ua) vs pressure, all datasets overlaid
      Bottom:    QBO index — ua at ~50 hPa vs time, all datasets overlaid
    """
    figures: dict[str, go.Figure] = {}
    all_datasets = _sort_datasets(data_df, data_df["data_id"].unique().tolist())

    # Pressure axis ticks in hPa
    plev_ticks_hpa = [100, 70, 50, 30, 20, 10, 5, 1]

    for var_id in get_var_cols(data_df):
        if data_df[var_id].isna().all():
            continue
        long_name, units = _var_label(var_id, variables_df)
        cs = _colorscale_for(var_id)  # ua → "PuOr" (diverging)

        valid_datasets = [
            ds
            for ds in all_datasets
            if not data_df[data_df["data_id"] == ds][var_id].isna().all()
        ]
        if not valid_datasets:
            continue

        # Symmetric colour range across all datasets
        all_vals = data_df[var_id].dropna().tolist()
        arr = np.array(all_vals)
        abs_max = float(
            max(abs(float(np.percentile(arr, 2))), abs(float(np.percentile(arr, 98))))
        )
        if abs_max == 0:
            abs_max = 1.0
        zmin, zmax = -abs_max, abs_max

        # Build pivot: index = air_pressure (Pa→hPa), columns = time → heatmap z
        def _pivot_for(ds: str, _vid: str = var_id) -> pd.DataFrame | None:
            sub = data_df[data_df["data_id"] == ds].dropna(subset=[_vid])
            if sub.empty:
                return None
            try:
                p = sub.pivot_table(
                    index="air_pressure",
                    columns="time",
                    values=_vid,
                    aggfunc="mean",
                )
                p = p.dropna(how="all").dropna(axis=1, how="all")
                p.index = (p.index / 100).round(1)  # Pa → hPa
                p.columns = p.columns.astype(str).str[:7]  # YYYY-MM
            except Exception:
                return None
            return p if not p.empty else None

        pivots = []
        ds_order = []
        for ds in valid_datasets:
            pv = _pivot_for(ds)
            if pv is not None:
                pivots.append(pv)
                ds_order.append(ds)
        if not pivots:
            continue

        n_ds = len(ds_order)
        nrows = n_ds + 1  # n_ds heatmap rows + 1 QBO-index row
        ncols = 2

        # specs: right col spans all heatmap rows; bottom row spans both cols
        specs: list[list] = []
        for i in range(n_ds):
            right = {"rowspan": n_ds} if i == 0 else None
            specs.append([{"type": "heatmap"}, right])
        specs.append([{"colspan": 2}, None])

        heatmap_frac = 0.65
        row_heights = [heatmap_frac / n_ds] * n_ds + [1.0 - heatmap_frac]

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            specs=specs,
            column_widths=[0.80, 0.20],
            row_heights=row_heights,
            vertical_spacing=0.08,
            horizontal_spacing=0.04,
        )

        # ---- QBO heatmaps (left column) ------------------------------------
        for row_i, (ds, pv) in enumerate(zip(ds_order, pivots), start=1):
            show_cb = row_i == 1
            fig.add_trace(
                go.Heatmap(
                    x=pv.columns.tolist(),  # time (YYYY-MM)
                    y=pv.index.tolist(),  # pressure (hPa)
                    z=pv.values.tolist(),
                    colorscale=cs,
                    zmin=zmin,
                    zmax=zmax,
                    showscale=show_cb,
                    colorbar={
                        "title": {"text": units or var_id, "side": "right"},
                        "len": heatmap_frac,
                        "y": 1.0 - heatmap_frac / 2,
                        "yanchor": "middle",
                        "thickness": 14,
                        "tickfont": {"size": 10},
                        "outlinewidth": 0,
                    },
                    hovertemplate=(
                        f"time: %{{x}}<br>pressure: %{{y:.0f}} hPa<br>"
                        f"{var_id}: %{{z:.3g}} {units}<extra>{ds}</extra>"
                    ),
                ),
                row=row_i,
                col=1,
            )
            fig.update_yaxes(
                type="log",
                autorange="reversed",
                tickvals=plev_ticks_hpa,
                ticktext=[str(p) for p in plev_ticks_hpa],
                title_text="Pressure (hPa)" if row_i == 1 else "",
                **_AXIS_STYLE,
                row=row_i,
                col=1,
            )
            fig.update_xaxes(
                # The time axis is shared: label it once, below the last panel
                showticklabels=row_i == n_ds,
                **_AXIS_STYLE,
                row=row_i,
                col=1,
            )
            # Dataset label annotation
            fig.add_annotation(
                text=f"<b>{ds}</b>",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=1.04,
                xanchor="center",
                yanchor="bottom",
                showarrow=False,
                font={"size": 11, "color": "#333"},
                row=row_i,
                col=1,
            )

        # Link the stacked heatmap rows so zoom/pan/reset applies to all
        # datasets; the amplitude and index panels have different axis
        # semantics and stay independent.
        for row_i in range(2, n_ds + 1):
            fig.update_xaxes(matches="x", row=row_i, col=1)
            fig.update_yaxes(matches="y", row=row_i, col=1)

        # ---- Amplitude profile (right column, spans all heatmap rows) ------
        styles = _line_styles(data_df, ds_order)
        for ds in ds_order:
            sub = data_df[data_df["data_id"] == ds].dropna(subset=[var_id])
            sub["data_type"].iloc[0]
            std_profile = (
                sub.assign(plev_hpa=lambda df: (df["air_pressure"] / 100).round(1))
                .groupby("plev_hpa")[var_id]
                .std()
                .sort_index()
            )
            if std_profile.empty:
                continue
            lp = styles[ds]
            fig.add_trace(
                go.Scatter(
                    x=std_profile.values.tolist(),
                    y=std_profile.index.tolist(),
                    mode="lines",
                    name=str(ds),
                    legendgroup=str(ds),
                    showlegend=False,
                    line=lp["line"],
                    meta=lp["meta"],
                    hovertemplate=(
                        f"<b>{ds}</b><br>pressure: %{{y:.0f}} hPa<br>"
                        f"σ({var_id}): %{{x:.3g}} {units}<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )
        fig.update_yaxes(
            type="log",
            autorange="reversed",
            tickvals=plev_ticks_hpa,
            ticktext=[str(p) for p in plev_ticks_hpa],
            title_text="",
            **_AXIS_STYLE,
            row=1,
            col=2,
        )
        fig.update_xaxes(
            title_text=f"σ [{units}]",
            rangemode="tozero",
            **_AXIS_STYLE,
            row=1,
            col=2,
        )
        fig.add_annotation(
            text="<b>Amplitude</b>",
            xref="x domain",
            yref="y domain",
            x=0.5,
            y=1.04,
            xanchor="center",
            yanchor="bottom",
            showarrow=False,
            font={"size": 10, "color": "#555"},
            row=1,
            col=2,
        )

        # ---- QBO index: ua at ~50 hPa vs time (bottom full-width row) ------
        styles = _line_styles(data_df, ds_order)
        _50hpa_pa = 5000.0
        for ds in ds_order:
            # A row without a pressure coordinate must not win the argmin.
            sub = data_df[data_df["data_id"] == ds].dropna(
                subset=[var_id, "air_pressure"]
            )
            sub["data_type"].iloc[0]
            avail = sub["air_pressure"].unique()
            target = avail[int(np.argmin(np.abs(avail - _50hpa_pa)))]
            idx_sub = sub[sub["air_pressure"] == target][["time", var_id]].sort_values(
                "time"
            )
            if idx_sub.empty:
                continue
            label_hpa = round(target / 100)
            lp = styles[ds]
            fig.add_trace(
                go.Scatter(
                    x=idx_sub["time"].astype(str).str[:7].tolist(),
                    y=idx_sub[var_id].tolist(),
                    mode="lines",
                    name=str(ds),
                    legendgroup=str(ds),
                    showlegend=True,
                    line=lp["line"],
                    meta=lp["meta"],
                    hovertemplate=(
                        f"<b>{ds}</b><br>%{{x}}<br>"
                        f"{var_id} @ {label_hpa} hPa: %{{y:.3g}} {units}<extra></extra>"
                    ),
                ),
                row=nrows,
                col=1,
            )
        fig.add_hline(
            y=0,
            line={"color": "rgba(0,0,0,0.40)", "width": 1, "dash": "dot"},
            row=nrows,
            col=1,
        )
        fig.update_xaxes(title_text="Date", **_AXIS_STYLE, row=nrows, col=1)
        fig.update_yaxes(
            title_text=f"{var_id} @ 50 hPa [{units}]",
            **_AXIS_STYLE,
            row=nrows,
            col=1,
        )

        title_str = f"<b>{long_name}</b> — QBO (equatorial zonal mean)" + (
            f"  [{units}]" if units else ""
        )
        panel_height = max(600, 280 * n_ds + 220)
        fig.update_layout(
            **_base_layout(
                title={
                    "text": title_str,
                    "font": {"size": 14},
                    "x": 0.02,
                    "xanchor": "left",
                },
                margin={"t": 80, "b": 60, "l": 80, "r": 90},
                height=panel_height,
                legend=_LEGEND_BELOW,
            ),
        )
        figures[var_id] = fig

    return figures


_FIGURE_BUILDERS = {
    name: _with_finished_legends(builder)
    for name, builder in {
        "Map": build_map_figures,
        "TimeSeries": build_timeseries_figures,
        "AnnualCycle": build_annual_cycle_figures,
        "DiurnalCycle": build_diurnal_cycle_figures,
        "ZonalLine": build_zonal_line_figures,
        "ZonalProfile": build_zonal_profile_figures,
        "Hovmoller": build_hovmoller_figures,
        "QBO": build_qbo_figures,
        "DepthProfile": build_depth_profile_figures,
        "Histogram": build_histogram_figures,
        "Scalar": build_bar_figures,
    }.items()
}

# Display names for diagnostics keyed by their `name:` in the suite, used for
# the toolbar tabs and card titles. Diagnostics not listed here get their
# name prettified (annual_cycle -> "Annual Cycle"); the plot type is shown
# separately as a chip, so several diagnostics of one type stay telling apart.
_DIAG_NAME_LABELS: dict[str, str] = {
    "amoc": "AMOC",
    "nino34": "Niño 3.4",
    "ohc": "Ocean Heat Content",
    "ecs": "ECS",
    "qbo": "QBO",
    "hovmoller": "Hovmöller",
    "timeseries": "Time Series",
    "annual_mean_timeseries": "Annual Mean Time Series",
    "zonal_line": "Zonal Mean",
    "zonal_profile": "Zonal Profile",
    "performance_metrics": "Performance Metrics",
}


def _diag_display_label(diag_name: str, dtype: str = "") -> str:
    """Human-readable label for a diagnostic: explicit, else prettified name."""
    key = diag_name.lower()
    if key in _DIAG_NAME_LABELS:
        return _DIAG_NAME_LABELS[key]
    return _prettify_name(diag_name) or _DIAG_LABELS.get(dtype, dtype)


_DIAG_LABELS = {
    "Map": "Map",
    "TimeSeries": "Time Series",
    "AnnualCycle": "Annual Cycle",
    "DiurnalCycle": "Diurnal Cycle",
    "ZonalLine": "Zonal Mean",
    "ZonalProfile": "Zonal Profile",
    "Hovmoller": "Hovmöller",
    "QBO": "QBO",
    "DepthProfile": "Depth Profile",
    "Histogram": "Histogram",
    "Scalar": "Scalar",
}

# Plot-type categories — group diagnostics by the kind of view they present, so
# related plots cluster together in the report (issue #17).
_DIAG_CATEGORIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Spatial maps & profiles", ("Map", "ZonalProfile", "ZonalLine", "DepthProfile")),
    (
        "Time series & cycles",
        ("TimeSeries", "AnnualCycle", "DiurnalCycle", "Hovmoller", "QBO"),
    ),
    ("Distributions", ("Histogram",)),
    ("Scalar metrics", ("Scalar",)),
)
_CATEGORY_ORDER: tuple[str, ...] = (*(name for name, _ in _DIAG_CATEGORIES), "Other")
_DTYPE_TO_CATEGORY: dict[str, str] = {
    dtype: name for name, dtypes in _DIAG_CATEGORIES for dtype in dtypes
}


def _diag_category(dtype: str) -> str:
    """Return the plot-type category label for a diagnostic type."""
    return _DTYPE_TO_CATEGORY.get(dtype, "Other")
