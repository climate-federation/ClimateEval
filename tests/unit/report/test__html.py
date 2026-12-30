from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING

import ibis
import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import pytest

from climateeval.report import _figures, build_html_shell, generate_portable_html
from climateeval.report._db import detect_diag_type, read_database
from climateeval.report._figures import _FIGURE_BUILDERS
from climateeval.report._html import (
    _build_detail_html,
    _css_gradient,
    _grouped_diag_sections,
    _plotly_js_tag,
    _render_app_header,
    _render_sidebar,
    _render_toolbar,
    _render_var_nav,
    _section_header,
    _stem_to_label,
    _var_title,
    _wrap_sections_by_category,
    render_diagnostic_section,
    render_leaderboard_section,
)
from climateeval.report._leaderboard import dataset_roles
from tests.unit.report._figure_test_data import (
    VARIABLES_DF,
    data_sources_frame,
    grid_frame,
    histogram_frame,
    line_frame,
    metrics_frame,
    parse_page,
    scalar_frame,
    write_database,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from tests.unit.report._figure_test_data import PageParser

NO_VARIABLES = pd.DataFrame(columns=["id", "long_name", "units"])
CDN_TAG = '<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>'
MODEL_NAME = "<script>alert('m')</script> & co"
MODEL_NAME_ESCAPED = "&lt;script&gt;alert(&#x27;m&#x27;)&lt;/script&gt; &amp; co"
RUN_INFO = {"Model path": "/data/<run>&1", "Period": "1979-2014", "Skipped": ""}

YEARS = [pd.Timestamp(f"{year}-07-01") for year in (2000, 2001, 2002)]
LATS = [-30.0, 0.0, 30.0]
LONS = [0.0, 90.0, 180.0, 270.0]
FIELD = np.arange(12.0).reshape(3, 4)


@pytest.fixture(autouse=True)
def _small_coastline(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the map figures independent of the Natural Earth coastline data."""
    monkeypatch.setattr(
        _figures,
        "_COASTLINES",
        ([0.0, 10.0, None], [0.0, 10.0, None]),
    )


def _timeseries(model: str = "MODEL") -> pd.DataFrame:
    data_df = line_frame(
        "time",
        YEARS,
        {"ERA5": ("reference", [1, 2, 3]), model: ("to_benchmark", [2, 4, 6])},
    )
    data_df["pr"] = [0.5, 0.5, 0.5, 1.0, 2.0, 3.0]
    return data_df


def _map(model: str = "MODEL") -> pd.DataFrame:
    return grid_frame(
        "latitude",
        LATS,
        "longitude",
        LONS,
        {"ERA5": ("reference", FIELD), model: ("to_benchmark", FIELD + 1)},
    )


def _sources(model: str = "MODEL") -> pd.DataFrame:
    return data_sources_frame(
        [
            ("ERA5", "ERA5 reanalysis", "ECMWF", "https://doi.org/era5 https://x.org"),
            (model, "My <Model>", "Inst & Co", ""),
        ],
    )


def _tier2_tables(model: str = "MODEL") -> dict[str, dict[str, pd.DataFrame]]:
    metrics_df = metrics_frame(
        [("tas", model, "ERA5", 1.0), ("pr", model, "ERA5", 2.0)],
    )
    return {
        "annual_mean_timeseries": {
            "raw_output": _timeseries(model),
            "metrics": metrics_df,
            "variables": VARIABLES_DF,
            "data_sources": _sources(model),
        },
        "map": {
            "raw_output": _map(model),
            "metrics": metrics_df.iloc[:1],
            "variables": VARIABLES_DF,
            "data_sources": _sources(model),
        },
        # metrics only, as AnnualCycleSpatialDistribution writes
        "performance_metrics": {"metrics": metrics_df, "variables": VARIABLES_DF},
        # a diagnostic that produced no rows
        "empty_diag": {
            "raw_output": _timeseries(model).iloc[0:0],
            "variables": VARIABLES_DF,
        },
        # coordinates that match no figure type
        "odd": {
            "raw_output": pd.DataFrame(
                {
                    "data_id": [model],
                    "data_type": ["to_benchmark"],
                    "longitude": [1.0],
                    "tas": [1.0],
                },
            ),
            "variables": VARIABLES_DF,
        },
    }


def _tier3_tables() -> dict[str, dict[str, pd.DataFrame]]:
    return {
        "ecs": {
            "raw_output": scalar_frame(
                {"MODEL": ("to_benchmark", 3.0), "CMIP6-X": ("other", 4.0)},
            ),
            "variables": VARIABLES_DF,
        },
    }


@pytest.fixture(scope="module")
def tier2_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tier2") / "Tier2_atmos.ddb"
    return write_database(path, _tier2_tables())


@pytest.fixture(scope="module")
def tier3_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("tier3") / "Tier3_dynamics.ddb"
    return write_database(path, _tier3_tables())


@pytest.fixture(scope="module")
def empty_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("empty") / "nothing.ddb"
    ibis.duckdb.connect(path).disconnect()
    return path


@pytest.fixture(scope="module")
def portable_html(tier2_db: Path, tier3_db: Path) -> Iterator[str]:
    patch = pytest.MonkeyPatch()
    patch.setattr(_figures, "_COASTLINES", ([0.0, 10.0, None], [0.0, 10.0, None]))
    yield generate_portable_html(
        [tier2_db, tier3_db],
        offline=False,
        model_name=MODEL_NAME,
        user_name="A. <User>",
        developer="Dev & Sons",
        run_info=RUN_INFO,
    )
    patch.undo()


@pytest.fixture(scope="module")
def page(portable_html: str) -> PageParser:
    return parse_page(portable_html)


def _tier(tier_id: str, label: str, db_path: Path) -> dict:
    """One tier as the report server hands it to ``build_html_shell``."""
    db_data = read_database(db_path)
    return {
        "id": tier_id,
        "label": label,
        "db_path": db_path,
        "db_data": db_data,
        "diag_types": {
            name: detect_diag_type(tables["raw_output"].columns.tolist())
            for name, tables in db_data.items()
            if "raw_output" in tables
        },
    }


def _figdata(page: PageParser) -> dict[str, dict]:
    """Return the embedded figures, ``{graph id: parsed Plotly JSON}``."""
    return {
        attrs["id"].removeprefix("figdata-"): json.loads(text)
        for attrs, text in page.scripts
        if attrs.get("type") == "application/json"
    }


# ---------------------------------------------------------------------------
# generate_portable_html
# ---------------------------------------------------------------------------


def test_portable_page_is_a_complete_html_document(
    portable_html: str,
    page: PageParser,
) -> None:
    assert portable_html.startswith("<!DOCTYPE html>")
    assert portable_html.rstrip().endswith("</html>")
    assert page.text_by_class["header-title"][0].startswith("ClimateEval")
    titles = [text for attrs, text in page.scripts if not attrs]
    assert titles  # inline page script present
    assert ("html", {"lang": "en"}) in page.elements
    assert [name for name, _ in page.elements].count("main") == 1


def test_portable_header_shows_escaped_run_metadata(
    portable_html: str,
    page: PageParser,
) -> None:
    chips = page.text_by_class["header-chip"]
    assert chips[:5] == [
        f"Model {MODEL_NAME}",
        "User A. <User>",
        "Model path /data/<run>&1",
        "Period 1979-2014",
        "Tool Dev & Sons",
    ]
    assert re.fullmatch(r"Generated \d{4}-\d\d-\d\d \d\d:\d\d UTC", chips[5])
    assert len(chips) == 6  # the empty run-info entry is left out

    # nothing user-supplied reaches the page unescaped
    assert f"<strong>{MODEL_NAME_ESCAPED}</strong>" in portable_html
    assert "<script>alert" not in portable_html
    assert "A. &lt;User&gt;" in portable_html
    assert "/data/&lt;run&gt;&amp;1" in portable_html
    assert "Dev &amp; Sons" in portable_html
    assert "<run>" not in portable_html
    assert "<User>" not in portable_html


def test_portable_sidebar_lists_the_leaderboard_and_one_entry_per_database(
    page: PageParser,
) -> None:
    items = page.with_class("sidebar-item")
    assert [item["data-section"] for item in items] == [
        "leaderboard",
        "tier0",
        "tier1",
    ]
    assert "active" in items[0]["class"]
    assert page.text_by_class["sidebar-item-text"] == [
        "Leaderboard",
        "Tier 2 Atmos",
        "Tier 3 Dynamics",
    ]
    assert page.text_by_class["tier-badge"] == ["T2", "T3"]
    panels = [attrs["id"] for attrs in page.with_class("content-panel")]
    assert panels == ["panel-leaderboard", "panel-tier0", "panel-tier1"]


def test_portable_page_has_one_section_per_diagnostic_with_raw_output(
    page: PageParser,
) -> None:
    sections = page.with_class("diag-section")
    # grouped by plot type: maps, then time series, then everything else;
    # the metrics-only diagnostic has nothing to plot
    assert [(s["id"], s["data-diag"]) for s in sections] == [
        ("diag-sec-tier0-map", "map"),
        ("diag-sec-tier0-annual_mean_timeseries", "annual_mean_timeseries"),
        ("diag-sec-tier0-empty_diag", "empty_diag"),
        ("diag-sec-tier0-odd", "odd"),
        ("diag-sec-tier1-ecs", "ecs"),
    ]
    assert page.text_by_class["diag-section-title"] == [
        "Map",
        "Annual Mean Time Series",
        "Empty Diag",
        "Odd",
        "ECS",
    ]
    # the plot-type chip is left out where it would repeat the title
    assert page.text_by_class["diag-type-chip"] == [
        "Time Series",
        "Time Series",
        "Unknown",
        "Scalar",
    ]
    # the second database holds a single plot type: no category header
    assert page.text_by_class["diag-category-header"] == [
        "Spatial maps & profiles",
        "Time series & cycles",
        "Other",
    ]
    assert len(page.with_class("diag-category")) == 4


def test_portable_page_survives_empty_and_unknown_diagnostics(
    page: PageParser,
) -> None:
    assert page.text_by_class["empty-note"] == ["No data available."] * 2
    for name in ("empty_diag", "odd"):
        assert "No data available." in page.text_by_id[f"diag-sec-tier0-{name}"]
    assert "diag-tier0-empty_diag" not in page.text_by_id
    assert "diag-tier0-odd" not in page.text_by_id


def test_portable_page_embeds_the_figures_the_builders_return(
    page: PageParser,
    tier2_db: Path,
    tier3_db: Path,
) -> None:
    embedded = _figdata(page)
    expected: dict[str, go.Figure] = {}
    for tier_id, db_path in (("tier0", tier2_db), ("tier1", tier3_db)):
        for diag_name, tables in read_database(db_path).items():
            if diag_name in ("performance_metrics", "empty_diag", "odd"):
                continue
            data_df = tables["raw_output"]
            figures = _FIGURE_BUILDERS[detect_diag_type(list(data_df.columns))](
                data_df,
                tables["variables"],
                tables.get("metrics", pd.DataFrame()),
            )
            for var_id, fig in figures.items():
                expected[f"graph-{tier_id}-{diag_name}-{var_id}"] = fig

    assert set(expected) == {
        "graph-tier0-annual_mean_timeseries-tas",
        "graph-tier0-annual_mean_timeseries-pr",
        "graph-tier0-map-tas",
        "graph-tier1-ecs-tas",
    }
    assert set(embedded) == {*expected, "scoreboard-graph-main"}
    for graph_id, fig in expected.items():
        assert embedded[graph_id] == json.loads(fig.to_json()), graph_id
        # the placeholder the figure is drawn into has the figure's height
        style = page.by_id(graph_id)["style"]
        assert style == f"height:{fig.layout.height}px;width:100%;"

    # spot-check the numbers that travelled database -> figure -> page
    model, ref, bias = embedded["graph-tier0-annual_mean_timeseries-tas"]["data"]
    assert (model["name"], ref["name"], bias["name"]) == ("MODEL", "ERA5", "MODEL")
    assert bias["yaxis"] == "y2"


def test_portable_variable_tabs_and_panels(page: PageParser) -> None:
    scope = "tier0-annual_mean_timeseries"
    pills = [pill for pill in page.with_class("var-pill") if scope in pill["onclick"]]
    assert [(p["data-var"], p["aria-pressed"]) for p in pills] == [
        ("tas", "true"),
        ("pr", "false"),
    ]
    assert pills[0]["title"] == "Near-Surface Air Temperature [K]"
    assert pills[1]["title"] == "Precipitation [mm day-1]"
    assert "active" in pills[0]["class"].split()
    assert "active" not in pills[1]["class"].split()

    panels = {p["id"]: p for p in page.with_class("plot-panel")}
    tas = panels[f"plot-{scope}-tas"]
    assert "active" in tas["class"].split()
    assert tas["data-graph"] == f"graph-{scope}-tas"
    # long and standard names are searchable
    assert tas["data-search"] == "tas near-surface air temperature air_temperature"
    assert "active" not in panels[f"plot-{scope}-pr"]["class"].split()
    assert page.text_by_class["plot-title-text"][:1] == [
        "Near-Surface Air Temperature tas [K]",
    ]
    # few variables: the tab row is not collapsed
    assert page.text_by_class.get("var-nav-more") is None


def test_portable_dataset_info_box_lists_metadata_and_provenance(
    portable_html: str,
    page: PageParser,
) -> None:
    detail = page.text_by_id["detail-tier0-annual_mean_timeseries-tas"]
    for expected in (
        "Variable Metadata",
        "Variable IDtas",
        "Long NameNear-Surface Air Temperature",
        "CF Standard Nameair_temperature",
        "UnitsK",
        "Datasets",
        "MODELmodel",
        "My <Model>",
        "Provider: Inst & Co",
        "ERA5ref",
        "ERA5 reanalysis",
        "Provider: ECMWF",
        "Reference: https://doi.org/era5",
    ):
        assert expected in detail, expected
    assert "https://x.org" not in detail  # only the first reference is linked
    assert detail.index("MODELmodel") < detail.index("ERA5ref")
    links = {a["href"] for name, a in page.elements if name == "a"}
    assert links == {"https://doi.org/era5"}
    assert "<em>My &lt;Model&gt;</em>" in portable_html
    assert "Provider: Inst &amp; Co" in portable_html
    button = next(
        attrs
        for attrs in page.with_class("detail-toggle-btn")
        if attrs["aria-controls"] == "detail-tier0-annual_mean_timeseries-tas"
    )
    assert button["aria-expanded"] == "false"


def test_portable_legend_notes_match_the_plot_type(page: PageParser) -> None:
    line_note = "Benchmarked model: solid, thick"
    assert line_note in page.text_by_id["diag-tier0-annual_mean_timeseries"]
    assert line_note in page.text_by_id["diag-tier1-ecs"]
    map_text = page.text_by_id["diag-tier0-map"]
    assert line_note not in map_text
    assert "Model (left column)" in map_text
    assert "Bias = model \N{MINUS SIGN} observations (right column)" in map_text
    swatches = page.with_class("ln-data-swatch") + page.with_class("ln-bias-swatch")
    assert len(swatches) == 3
    assert all(
        s["style"].startswith("background:linear-gradient(to right, ") for s in swatches
    )


def test_portable_toolbar_filters_and_database_name(
    page: PageParser,
) -> None:
    buttons = [
        b for b in page.with_class("diag-filter-btn") if '"tier0"' in b["onclick"]
    ]
    assert [b["data-diag"] for b in buttons] == [
        "all",
        "map",
        "annual_mean_timeseries",
        "empty_diag",
        "odd",
    ]
    assert buttons[0]["aria-pressed"] == "true"
    assert {b["aria-pressed"] for b in buttons[1:]} == {"false"}
    separators = [s["title"] for s in page.with_class("diag-filter-sep")]
    assert separators == ["Time series & cycles", "Other"]
    assert page.text_by_class["toolbar-db"] == ["Tier2_atmos.ddb", "Tier3_dynamics.ddb"]
    # Reports can be public, so the tooltip has no path either
    assert page.with_class("toolbar-db")[0]["title"] == "Tier2_atmos.ddb"
    assert page.by_id("toolbar-tier0")["style"] == "display:none"


def test_portable_leaderboard_names_the_datasets_and_embeds_the_scoreboard(
    page: PageParser,
) -> None:
    leaderboard = page.text_by_id["panel-leaderboard"]
    assert "Leaderboard" in leaderboard
    assert "Performance scoreboard" in leaderboard
    assert "Overall ranking" in leaderboard
    assert "Full metrics table" in leaderboard
    compare = page.text_by_class["lb-compare"][0]
    assert "Benchmarked modelMy <Model>" in compare
    assert "ReferencesERA5 reanalysis" in compare
    assert "Compared withCMIP6-X" in compare
    scoreboard = _figdata(page)["scoreboard-graph-main"]
    assert scoreboard["data"]
    assert {"lb-summary-main", "lb-detail-main"} <= {
        attrs.get("id") for name, attrs in page.elements if name == "table"
    }


def test_portable_offline_embeds_plotly_and_online_references_it(
    tier3_db: Path,
) -> None:
    plotly_js = (
        Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    ).read_text()
    embedded_tag = f"<script>{plotly_js}</script>"

    # Booleans are computed first: pytest must not diff multi-megabyte strings.
    offline = generate_portable_html([tier3_db], offline=True)
    is_embedded = embedded_tag in offline
    references_cdn = CDN_TAG in offline
    assert is_embedded
    assert not references_cdn

    online = generate_portable_html([tier3_db], offline=False)
    assert CDN_TAG in online
    assert len(online) < len(plotly_js)
    # the two pages differ only in how Plotly.js is loaded
    stamp = re.compile(r"Generated</span> <strong>[^<]*</strong>")
    same_page = stamp.sub("", offline.replace(embedded_tag, CDN_TAG)) == stamp.sub(
        "",
        online,
    )
    assert same_page
    # offline is the default
    default_is_offline = embedded_tag in generate_portable_html([tier3_db])
    assert default_is_offline


def test_plotly_tag_falls_back_to_the_cdn_without_the_bundled_script(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _plotly_js_tag(offline=False) == CDN_TAG
    assert _plotly_js_tag(offline=True).startswith("<script>/**")
    monkeypatch.setattr(Path, "exists", lambda _self: False)
    assert _plotly_js_tag(offline=True) == CDN_TAG


def test_portable_page_without_metrics_says_so(tier3_db: Path) -> None:
    page = parse_page(generate_portable_html([tier3_db], offline=False))
    assert "No metrics data found." in page.text_by_id["panel-leaderboard"]
    assert set(_figdata(page)) == {"graph-tier0-ecs-tas"}
    # only the generation time is shown when no run metadata is given
    (chip,) = page.text_by_class["header-chip"]
    assert chip.startswith("Generated ")


def test_portable_page_skips_databases_without_diagnostics(
    empty_db: Path,
    tier3_db: Path,
) -> None:
    page = parse_page(generate_portable_html([empty_db, tier3_db], offline=False))
    # tier ids follow the position on the command line
    assert [s["id"] for s in page.with_class("diag-section")] == ["diag-sec-tier1-ecs"]
    assert [i["data-section"] for i in page.with_class("sidebar-item")] == [
        "leaderboard",
        "tier1",
    ]

    with pytest.raises(ValueError, match="No diagnostic databases found"):
        generate_portable_html([empty_db], offline=False)
    with pytest.raises(ValueError, match="No diagnostic databases found"):
        generate_portable_html([], offline=False)


def test_portable_page_escapes_hostile_dataset_names(tmp_path: Path) -> None:
    evil = "M<b>&1</script><script>alert(1)</script>"
    db_path = write_database(tmp_path / "Tier1_evil.ddb", _tier2_tables(evil))
    html = generate_portable_html([db_path], offline=False, model_name="m")
    page = parse_page(html)
    assert "<script>alert(1)" not in html
    assert "M<b>" not in html
    # the id is still shown, as text, and the figures still carry it
    assert evil in page.text_by_id["detail-tier0-map-tas"]
    figure = _figdata(page)["graph-tier0-annual_mean_timeseries-tas"]
    assert figure["data"][0]["name"] == evil


# ---------------------------------------------------------------------------
# Section and fragment renderers
# ---------------------------------------------------------------------------


def _figure(height: int | None = None) -> go.Figure:
    fig = go.Figure(go.Scatter(x=[1, 2], y=[3, 4]))
    if height:
        fig.update_layout(height=height)
    return fig


def test_diagnostic_section_without_figures_is_an_empty_note() -> None:
    assert render_diagnostic_section("tier0-x", {}) == (
        "<p class='empty-note'>No data available.</p>"
    )


def test_diagnostic_section_without_metadata_uses_variable_ids() -> None:
    html = render_diagnostic_section(
        "s",
        {"tas": _figure(), "pr": _figure(300)},
        NO_VARIABLES,
    )
    page = parse_page(html)
    assert [p["title"] for p in page.with_class("var-pill")] == ["tas", "pr"]
    assert page.text_by_class["plot-title-text"] == ["tas", "pr"]
    assert [p["data-search"] for p in page.with_class("plot-panel")] == ["tas", "pr"]
    # Plotly's default height where the figure does not set one
    assert page.by_id("graph-s-tas")["style"].startswith("height:440px")
    assert page.by_id("graph-s-pr")["style"].startswith("height:300px")
    # no metadata, no datasets: no info box
    assert page.with_class("plot-detail-footer") == []
    assert "Benchmarked model" in page.text_by_class["legend-note"][0]
    assert _figdata(page)["graph-s-pr"] == json.loads(_figure(300).to_json())


def test_diagnostic_section_renders_with_its_default_arguments() -> None:
    page = parse_page(render_diagnostic_section("s", {"tas": _figure()}))
    assert page.text_by_class["plot-title-text"] == ["tas"]


def test_diagnostic_section_collapses_a_long_variable_row() -> None:
    def _nav(n_vars: int) -> PageParser:
        figures = {f"v{i}": _figure() for i in range(n_vars)}
        return parse_page(render_diagnostic_section("s", figures, NO_VARIABLES))

    page = _nav(14)
    assert page.with_class("many") == []
    assert page.with_class("var-nav-more") == []

    page = _nav(15)
    assert len(page.with_class("var-pill")) == 15
    assert [nav["class"] for nav in page.with_class("var-nav")] == ["var-nav many"]
    assert page.text_by_class["var-nav-more"] == ["Show all 15"]
    assert page.with_class("var-nav-more")[0]["aria-expanded"] == "false"


def test_diagnostic_section_zonal_profile_legend_has_two_columns() -> None:
    data_df = grid_frame(
        "air_pressure",
        [100000.0, 50000.0],
        "latitude",
        LATS,
        {"ERA5": ("reference", FIELD[:2, :3])},
        var="ta",
    )
    page = parse_page(
        render_diagnostic_section("s", {"ta": _figure()}, VARIABLES_DF, data_df),
    )
    note = page.text_by_class["legend-note"]
    assert note == [
        "Observations (left column)"
        "Bias = model \N{MINUS SIGN} observations (right column)",
    ]
    assert len(page.with_class("ln-data-swatch")) == 1
    assert len(page.with_class("ln-bias-swatch")) == 1
    assert page.text_by_class["plot-title-text"] == ["Air Temperature ta [K]"]


def test_detail_html_is_empty_without_metadata_or_datasets() -> None:
    assert _build_detail_html("tas", pd.DataFrame(columns=["id"]), pd.DataFrame()) == ""
    # a variable the diagnostic did not record
    assert _build_detail_html("zg", VARIABLES_DF, _timeseries()) == ""


def test_detail_html_skips_blank_metadata_and_tolerates_missing_sources() -> None:
    variables_df = pd.DataFrame(
        [
            {
                "id": "tas",
                "long_name": "",
                "units": "K",
                "realm": None,
                "vertical_level": np.nan,
                "min_lat": -90.0,
                "landsea_mask": "  ",
            },
        ],
    )
    data_df = scalar_frame(
        {
            "CMIP6-X": ("other", 1.0),
            "ERA5": ("reference", 2.0),
            "PROBE": ("probe", 3.0),
            "MODEL": ("to_benchmark", 4.0),
            "NO-VALUE": ("other", None),
        },
    )
    sources_df = data_sources_frame([("ERA5", "", "", "   ")])
    page = parse_page(_build_detail_html("tas", variables_df, data_df, sources_df))
    assert page.text_by_class["detail-meta-key"] == [
        "Variable ID",
        "Units",
        "Minimum Latitude",
    ]
    assert page.text_by_class["detail-meta-val"] == ["tas", "K", "-90.0"]
    # model first, then references, the compared datasets, then anything else
    assert page.text_by_class["detail-ds-header"] == [
        "MODELmodel",
        "ERA5ref",
        "CMIP6-Xother",
        "PROBEprobe",
    ]
    # nothing known about any of them: no description lines
    assert page.with_class("detail-ds-body") == []

    # without a data_sources table at all
    page = parse_page(_build_detail_html("tas", variables_df, data_df, None))
    assert len(page.with_class("detail-ds-item")) == 4
    # and without variable metadata only the datasets are listed
    page = parse_page(_build_detail_html("tas", VARIABLES_DF.iloc[0:0], data_df))
    assert page.text_by_class["detail-block-title"] == ["Datasets"]


@pytest.mark.parametrize(
    ("vid", "long_name", "units", "tooltip", "title_html"),
    [
        (
            "tas",
            "Air <Temp>",
            "K",
            "Air <Temp> [K]",
            "Air &lt;Temp&gt; <span class='var-id-chip'>tas</span>"
            " <span class='plot-title-units'>[K]</span>",
        ),
        ("tas", "tas", "", "tas", "tas"),
        ("tas", "", "K", "tas [K]", "tas <span class='plot-title-units'>[K]</span>"),
        (
            "a<b",
            "Long",
            "",
            "Long",
            "Long <span class='var-id-chip'>a&lt;b</span>",
        ),
    ],
)
def test_var_title(
    vid: str,
    long_name: str,
    units: str,
    tooltip: str,
    title_html: str,
) -> None:
    assert _var_title(vid, long_name, units) == (tooltip, title_html)


def test_section_header_adds_the_plot_type_chip_only_when_it_adds_something() -> None:
    page = parse_page(_section_header("AMOC <26N>", "TimeSeries"))
    assert page.text_by_class["diag-section-title"] == ["AMOC <26N>"]
    assert page.text_by_class["diag-type-chip"] == ["Time Series"]
    assert "diag-type-chip" not in _section_header("Time Series", "TimeSeries")
    assert "diag-type-chip" not in _section_header("Whatever", "")
    # an unregistered type is shown as it is
    page = parse_page(_section_header("Odd", "Unknown"))
    assert page.text_by_class["diag-type-chip"] == ["Unknown"]


def test_css_gradient_samples_the_colorscale_end_to_end() -> None:
    gradient = _css_gradient("Greys")
    assert gradient.startswith("linear-gradient(to right, ")
    colors = re.findall(r"rgb\((\d+), (\d+), (\d+)\)", gradient)
    assert len(colors) == 5
    brightness = [sum(map(int, color)) for color in colors]
    assert brightness == sorted(brightness, reverse=True)  # white to black
    assert colors[0] == ("255", "255", "255")
    assert colors[-1] == ("0", "0", "0")


@pytest.mark.parametrize(
    ("stem", "label"),
    [
        ("Tier2_atmosphere_monthly", "Tier 2 Atmosphere Monthly"),
        ("output", "Output"),
        ("tier3-ecs", "Tier 3 Ecs"),
        ("run_r1i1p1f1", "Run R 1I 1P 1F 1"),
    ],
)
def test_stem_to_label(stem: str, label: str) -> None:
    assert _stem_to_label(stem) == label


def test_grouped_diag_sections_follow_the_category_order() -> None:
    types = {
        "ecs": "Scalar",
        "ts": "TimeSeries",
        "map": "Map",
        "cycle": "AnnualCycle",
        "hist": "Histogram",
    }
    assert _grouped_diag_sections(["ecs", "ts", "mystery", "map", "cycle"], types) == [
        ("Spatial maps & profiles", ["map"]),
        ("Time series & cycles", ["ts", "cycle"]),
        ("Scalar metrics", ["ecs"]),
        ("Other", ["mystery"]),
    ]
    # a single category needs no header
    assert _grouped_diag_sections(["ts", "cycle"], types) == [(None, ["ts", "cycle"])]
    assert _grouped_diag_sections([], types) == []


def test_wrap_sections_by_category_reorders_and_labels_groups() -> None:
    sections = {"ecs": "<p>E</p>", "map": "<p>M</p>", "ts": "<p>T</p>"}
    types = {"ecs": "Scalar", "map": "Map", "ts": "Map"}
    html = _wrap_sections_by_category(sections, types)
    assert html == (
        "<div class='diag-category'>"
        "<div class='diag-category-header'>Spatial maps &amp; profiles</div>"
        "<p>M</p><p>T</p></div>"
        "<div class='diag-category'>"
        "<div class='diag-category-header'>Scalar metrics</div>"
        "<p>E</p></div>"
    )
    assert _wrap_sections_by_category({"map": "<p>M</p>"}, types) == (
        "<div class='diag-category'><p>M</p></div>"
    )


def test_toolbar_lists_diagnostics_by_category_and_escapes_labels() -> None:
    html = _render_toolbar(
        "tier7",
        Path("/data/a&b/Tier<7>.ddb"),
        [("ecs", "ECS"), ("zonal", "Zonal <Mean>")],
        {"ecs": "Scalar", "zonal": "ZonalLine"},
    )
    page = parse_page(html)
    buttons = page.with_class("diag-filter-btn")
    assert [b["data-diag"] for b in buttons] == ["all", "zonal", "ecs"]
    assert page.text_by_class["diag-filter-btn"] == ["All", "Zonal <Mean>", "ECS"]
    assert buttons[1]["onclick"] == 'filterDiag("tier7","zonal")'
    assert [s["title"] for s in page.with_class("diag-filter-sep")] == [
        "Scalar metrics",
    ]
    assert page.text_by_class["toolbar-db"] == ["Tier<7>.ddb"]
    assert page.with_class("toolbar-db")[0]["title"] == "Tier<7>.ddb"
    assert "Tier&lt;7&gt;.ddb" in html
    assert page.by_id("toolbar-tier7")["role"] == "toolbar"

    # without type information everything is one group: no separators
    page = parse_page(_render_toolbar("t", Path("x.ddb"), [("a", "A"), ("b", "B")]))
    assert page.with_class("diag-filter-sep") == []
    assert [b["data-diag"] for b in page.with_class("diag-filter-btn")] == [
        "all",
        "a",
        "b",
    ]


def test_var_nav_wraps_the_buttons() -> None:
    assert _render_var_nav("s", "<b>x</b>", 2) == (
        "<div class='var-nav-wrap'>"
        "<div class='var-nav' role='group' aria-label='Variables'>"
        "<b>x</b></div></div>"
    )


def test_sidebar_badges_fall_back_for_labels_without_a_tier_number() -> None:
    page = parse_page(
        _render_sidebar([("tier0", "Tier 1 Sanity"), ("tier1", "My <runs>")]),
    )
    assert page.text_by_class["tier-badge"] == ["T1", "\N{BULLET}"]
    assert page.text_by_class["sidebar-item-text"] == [
        "Leaderboard",
        "Tier 1 Sanity",
        "My <runs>",
    ]
    assert page.with_class("sidebar-item")[2]["onclick"] == 'sidebarNav("tier1")'


def test_app_header_without_metadata_shows_only_the_generation_time() -> None:
    page = parse_page(_render_app_header("", "", "", None, "2026-01-02 03:04 UTC"))
    assert page.text_by_class["header-chip"] == ["Generated 2026-01-02 03:04 UTC"]
    # the theme switch is part of the header
    buttons = [a for name, a in page.elements if "data-theme-pref" in a]
    assert [b["data-theme-pref"] for b in buttons] == ["auto", "light", "dark"]

    page = parse_page(
        _render_app_header("M", "", "", {"Seed": 7}, "now"),  # type: ignore[dict-item]
    )
    assert page.text_by_class["header-chip"] == ["Model M", "Seed 7", "Generated now"]


def test_leaderboard_section_without_metrics_is_a_note() -> None:
    html = render_leaderboard_section({})
    page = parse_page(html)
    assert page.text_by_class["section-heading"] == ["Leaderboard"]
    assert page.text_by_class["empty-note"] == ["No metrics data found."]
    assert render_leaderboard_section({"Tier 2": {"map": pd.DataFrame()}}) == html


def test_leaderboard_section_embeds_the_scoreboard_under_the_given_suffix() -> None:
    metrics_df = metrics_frame(
        [("tas", "MODEL", "ERA5", 1.0), ("tas", "CMIP6-X", "ERA5", 2.0)],
    )
    roles = {
        "MODEL": {"role": "to_benchmark", "name": "MODEL"},
        "CMIP6-X": {"role": "other", "name": "CMIP6-X"},
        "ERA5": {"role": "reference", "name": "ERA5"},
    }
    html = render_leaderboard_section(
        {"Tier 2": {"map": metrics_df}},
        table_suffix="-x",
        roles=roles,
        model_name="ignored",
    )
    page = parse_page(html)
    figure = _figdata(page)["scoreboard-graph-x"]
    assert figure["data"][0]["type"] == "heatmap"
    assert page.by_id("scoreboard-graph-x")["style"] == "width:100%;min-height:320px;"
    tables = {a["id"] for name, a in page.elements if name == "table"}
    assert tables == {"lb-summary-x", "lb-detail-x"}
    assert "Benchmarked modelMODEL" in page.text_by_class["lb-compare"][0]
    assert "Compared withCMIP6-X" in page.text_by_class["lb-compare"][0]
    assert "worse than median" in page.text_by_class["lb-legend"][0]
    # the inline script draws into the element the figure JSON is stored for
    draw = next(text for attrs, text in page.scripts if "_plotThemed" in text)
    assert "getElementById('scoreboard-graph-x')" in draw
    assert "getElementById('figdata-scoreboard-graph-x')" in draw


# ---------------------------------------------------------------------------
# build_html_shell
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def shell_html(tier2_db: Path, tier3_db: Path) -> str:
    tiers = [
        _tier("tier0", "Tier 2 Atmos", tier2_db),
        _tier("tier1", "Tier 3 Dynamics", tier3_db),
    ]
    return build_html_shell(
        tiers,
        {},
        model_name=MODEL_NAME,
        user_name="A. <User>",
        developer="Dev & Sons",
        run_info=RUN_INFO,
    )


@pytest.fixture(scope="module")
def shell(shell_html: str) -> PageParser:
    return parse_page(shell_html)


def _lb_meta(html: str) -> dict:
    match = re.search(r"^var _lbMeta = (.*);$", html, flags=re.MULTILINE)
    assert match
    return json.loads(match.group(1))


def test_shell_is_a_complete_document_that_loads_plotly_from_the_server(
    shell_html: str,
    shell: PageParser,
) -> None:
    assert shell_html.startswith("<!DOCTYPE html>")
    assert shell_html.rstrip().endswith("</html>")
    sources = [attrs["src"] for attrs, _ in shell.scripts if "src" in attrs]
    assert sources == ["/plotly.js"]
    assert "cdn.plot.ly" not in shell_html
    # nothing is embedded: figures and leaderboard are fetched on demand
    assert _figdata(shell) == {}
    assert len(shell_html) < 400_000
    assert "fetch('/api/leaderboard')" in shell_html
    for element_id in (
        "scoreboard-graph",
        "lb-summary-container",
        "lb-detail-container",
    ):
        assert shell.by_id(element_id)


def test_shell_header_and_sidebar_match_the_portable_page(
    shell_html: str,
    shell: PageParser,
    page: PageParser,
) -> None:
    assert (
        shell.text_by_class["header-chip"][:5] == page.text_by_class["header-chip"][:5]
    )
    assert f"<strong>{MODEL_NAME_ESCAPED}</strong>" in shell_html
    assert "<script>alert" not in shell_html
    assert shell.text_by_class["sidebar-item-text"] == [
        "Leaderboard",
        "Tier 2 Atmos",
        "Tier 3 Dynamics",
    ]
    assert shell.text_by_class["tier-badge"] == ["T2", "T3"]
    assert shell.text_by_class["toolbar-db"] == [
        "Tier2_atmos.ddb",
        "Tier3_dynamics.ddb",
    ]
    assert shell.text_by_class["lb-compare"] == page.text_by_class["lb-compare"]


def test_shell_panels_point_at_the_figure_api(shell: PageParser) -> None:
    sections = {s["data-diag"]: s["id"] for s in shell.with_class("diag-section")}
    # diagnostics without plottable variables get no section
    assert "empty_diag" not in sections
    assert "performance_metrics" not in sections
    assert sections["map"] == "diag-sec-tier0-map"
    assert sections["annual_mean_timeseries"] == (
        "diag-sec-tier0-annual_mean_timeseries"
    )
    assert sections["ecs"] == "diag-sec-tier1-ecs"

    graphs = {
        attrs["id"]: attrs for _, attrs in shell.elements if "data-api-url" in attrs
    }
    for graph_id, url, height in (
        (
            "graph-tier0-annual_mean_timeseries-tas",
            "/api/figure/tier0/annual_mean_timeseries/tas",
            450,
        ),
        (
            "graph-tier0-annual_mean_timeseries-pr",
            "/api/figure/tier0/annual_mean_timeseries/pr",
            450,
        ),
        ("graph-tier0-map-tas", "/api/figure/tier0/map/tas", 700),
        ("graph-tier1-ecs-tas", "/api/figure/tier1/ecs/tas", 450),
    ):
        assert graphs[graph_id]["data-api-url"] == url
        assert graphs[graph_id]["style"] == f"height:{height}px;width:100%;"

    scope = "tier0-annual_mean_timeseries"
    pills = [p for p in shell.with_class("var-pill") if scope in p["onclick"]]
    assert [(p["data-var"], p["aria-pressed"], p["title"]) for p in pills] == [
        ("tas", "true", "Near-Surface Air Temperature [K]"),
        ("pr", "false", "Precipitation [mm day-1]"),
    ]
    panels = {p["id"]: p for p in shell.with_class("plot-panel")}
    assert "active" in panels[f"plot-{scope}-tas"]["class"].split()
    assert "active" not in panels[f"plot-{scope}-pr"]["class"].split()
    assert panels[f"plot-{scope}-pr"]["data-search"] == "pr precipitation"
    assert panels[f"plot-{scope}-pr"]["data-graph"] == f"graph-{scope}-pr"
    assert "Precipitation pr [mm day-1]" in shell.text_by_id[f"plot-{scope}-pr"]
    assert "Annual Mean Time Series" in shell.text_by_class["diag-section-title"]
    assert "ECS" in shell.text_by_class["diag-section-title"]


def test_shell_hands_the_dataset_roles_to_the_leaderboard_script(
    shell_html: str,
    tier2_db: Path,
    tier3_db: Path,
) -> None:
    meta = _lb_meta(shell_html)
    assert meta["roles"] == dataset_roles(
        [read_database(tier2_db), read_database(tier3_db)],
    )
    assert meta["roles"]["MODEL"] == {"role": "to_benchmark", "name": "My <Model>"}
    assert meta["roles"]["ERA5"]["role"] == "reference"
    assert meta["roles"]["CMIP6-X"]["role"] == "other"
    assert set(meta["badges"]) == {"MODEL", "ERA5", "CMIP6-X"}
    assert "Model" in meta["badges"]["MODEL"]
    assert "Reference" in meta["badges"]["ERA5"]
    assert set(meta["headers"]) == {
        "data_id",
        "tier",
        "diagnostic",
        "var_id",
        "weighted_rmse",
        "weighted_pearsonr",
        "weighted_emd",
    }
    assert meta["overallHeader"]
    assert meta["unrankedNote"]


def test_shell_lists_only_plottable_variables() -> None:
    hist = histogram_frame(
        [0.5, 1.5],
        {"GPCP": ("reference", [0.6, 0.4]), "MODEL": ("to_benchmark", [0.7, 0.3])},
    )
    timeseries = _timeseries()
    timeseries["ua"] = np.nan
    all_missing = timeseries[["data_id", "data_type", "time", "ua"]]
    tier = {
        "id": "tier0",
        "label": "Custom",
        "db_path": "/somewhere/custom.ddb",
        "db_data": {
            "histogram": {"raw_output": hist, "variables": VARIABLES_DF},
            "timeseries": {"raw_output": timeseries, "variables": VARIABLES_DF},
            "nothing": {"raw_output": all_missing, "variables": VARIABLES_DF},
            "metrics_only": {"metrics": metrics_frame([("tas", "M", "R", 1.0)])},
            "undetected": {"raw_output": timeseries, "variables": VARIABLES_DF},
        },
        "diag_types": {
            "histogram": "Histogram",
            "timeseries": "TimeSeries",
            "nothing": "TimeSeries",
        },
    }
    shell = parse_page(build_html_shell([tier], {}))
    by_scope: dict[str, list[str]] = {}
    for pill in shell.with_class("var-pill"):
        scope = pill["onclick"].split('"')[1]
        by_scope.setdefault(scope, []).append(pill["data-var"])
    assert by_scope == {
        # the density column is the y-value of "pr", not a variable of its own
        "tier0-histogram": ["pr"],
        # all-NaN columns have nothing to show
        "tier0-timeseries": ["tas", "pr"],
        "tier0-undetected": ["tas", "pr"],
    }
    assert [s["data-diag"] for s in shell.with_class("diag-section")] == [
        "timeseries",
        "histogram",
        "undetected",
    ]
    # the first two are named after their plot type already
    assert shell.text_by_class["diag-section-title"] == [
        "Time Series",
        "Histogram",
        "Undetected",
    ]
    assert shell.text_by_class["diag-type-chip"] == ["Unknown"]
    assert shell.text_by_class["toolbar-db"] == ["custom.ddb"]
    assert shell.text_by_class["tier-badge"] == ["\N{BULLET}"]
    # no run metadata: just the generation time
    (chip,) = shell.text_by_class["header-chip"]
    assert chip.startswith("Generated ")
    assert "Benchmarked modelMODEL" in shell.text_by_class["lb-compare"][0]


def test_shell_without_tiers_still_renders_the_leaderboard_frame() -> None:
    html = build_html_shell([], {}, model_name="Solo")
    shell = parse_page(html)
    assert shell.with_class("diag-section") == []
    assert [p["id"] for p in shell.with_class("content-panel")] == ["panel-leaderboard"]
    assert "Benchmarked modelSolo" in shell.text_by_class["lb-compare"][0]
    assert _lb_meta(html)["roles"] == {}


def test_shell_escapes_hostile_dataset_names_in_the_leaderboard_script(
    tmp_path: Path,
) -> None:
    evil = "M<b>&1</script><script>alert(1)</script>"
    db_path = write_database(tmp_path / "Tier1_evil.ddb", _tier2_tables(evil))
    html = build_html_shell([_tier("tier0", "Tier 1 Evil", db_path)], {})
    shell = parse_page(html)
    assert "<script>alert(1)" not in html
    assert not [name for name, _ in shell.elements if name == "b"]
    assert evil in _lb_meta(html)["roles"]
