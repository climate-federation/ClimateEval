from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climateeval.report._leaderboard import (
    METRIC_INFO,
    SCORE_INFO,
    UNRANKED_NOTE,
    _render_detail_table,
    _render_summary_table,
    build_leaderboard_data,
    build_scoreboard_figure,
    dataset_roles,
    detail_header,
    info_icon,
    render_compare_line,
    role_badge,
)
from tests.unit.report._report_test_data import metrics_table

ROLES = {
    "MODEL": {"role": "to_benchmark", "name": "My Model"},
    "ERA5": {"role": "reference", "name": "ERA5"},
    "OTHER": {"role": "other", "name": "Other Model"},
}

# EMD of three datasets for two variables. Hand-computed scores:
#
#   min-max (summary)      x: A=1, B=0.5, C=0     y: A=0, B=1, C=8/9
#     -> A=0.5, B=0.75, C=4/9                     order B, A, C
#   1 - emd/median (board) x: A=0.5, B=0, C=-0.5  y: A=-4, B=0.5, C=0
#     -> A=-1.75, B=0.25, C=-0.25                 order B, C, A
DISAGREEING_EMD = metrics_table(
    [
        ("A", "x", 1.0),
        ("B", "x", 2.0),
        ("C", "x", 3.0),
        ("A", "y", 10.0),
        ("B", "y", 1.0),
        ("C", "y", 2.0),
    ],
)


def _scores(summary: pd.DataFrame) -> dict[str, float]:
    return dict(zip(summary["data_id"], summary["Overall Score"], strict=True))


def _ranks(summary: pd.DataFrame) -> dict[str, float]:
    return dict(zip(summary["data_id"], summary["Rank"], strict=True))


def _plain(labels: tuple[str, ...]) -> list[str]:
    return [label.replace("<b>", "").replace("</b>", "") for label in labels]


# ---------------------------------------------------------------------------
# info_icon / detail_header
# ---------------------------------------------------------------------------


def test_info_icon_escapes_text_in_label_and_tooltip() -> None:
    icon = info_icon("a < b & 'c'")

    assert icon.startswith("<span class='info-tip' tabindex='0' role='img'")
    assert "aria-label='a &lt; b &amp; &#x27;c&#x27;'" in icon
    assert (
        "<span class='tip' aria-hidden='true'>a &lt; b &amp; &#x27;c&#x27;</span>"
        in icon
    )
    assert "a < b" not in icon


@pytest.mark.parametrize(
    ("col", "label"),
    [
        ("weighted_rmse", "Weighted RMSE"),
        ("weighted_pearsonr", "Pearson r"),
        ("weighted_emd", "EMD"),
    ],
)
def test_detail_header_metric_has_label_and_explanation(col: str, label: str) -> None:
    assert detail_header(col) == label + info_icon(METRIC_INFO[col][1])


def test_detail_header_overall_uses_score_info() -> None:
    header = detail_header("overall")

    assert header == "Overall score" + info_icon(SCORE_INFO["overall"][1])


@pytest.mark.parametrize(
    ("col", "expected"),
    [
        ("data_id", "Dataset"),
        ("tier", "Tier"),
        ("diagnostic", "Diagnostic"),
        ("var_id", "Variable"),
        ("a<b", "a&lt;b"),
    ],
)
def test_detail_header_plain_columns(col: str, expected: str) -> None:
    assert detail_header(col) == expected


# ---------------------------------------------------------------------------
# dataset_roles
# ---------------------------------------------------------------------------


def _raw(pairs: dict[str, str]) -> pd.DataFrame:
    """Two raw_output rows per dataset, as a real table repeats the ids."""
    ids = [data_id for data_id in pairs for _ in range(2)]
    return pd.DataFrame(
        {
            "data_id": ids,
            "data_type": [pairs[data_id] for data_id in ids],
            "tas": np.arange(len(ids), dtype=float),
        },
    )


def test_dataset_roles_maps_roles_and_display_names() -> None:
    tier = {
        "map": {
            "raw_output": _raw(
                {"m1": "to_benchmark", "era": "reference", "o": "other"},
            ),
            "data_sources": pd.DataFrame(
                {"id": ["m1", "era"], "name": ["My Model", "ERA5"]},
            ),
        },
    }

    assert dataset_roles([tier]) == {
        "m1": {"role": "to_benchmark", "name": "My Model"},
        "era": {"role": "reference", "name": "ERA5"},
        "o": {"role": "other", "name": "o"},  # no data_sources row: id is the name
    }


@pytest.mark.parametrize("benchmarked_first", [True, False])
def test_dataset_roles_benchmarked_in_any_tier_wins(benchmarked_first: bool) -> None:
    as_model = {"map": {"raw_output": _raw({"m1": "to_benchmark"})}}
    as_other = {"map": {"raw_output": _raw({"m1": "other"})}}
    tiers = [as_model, as_other] if benchmarked_first else [as_other, as_model]

    assert dataset_roles(tiers)["m1"]["role"] == "to_benchmark"


def test_dataset_roles_keeps_first_non_benchmark_role() -> None:
    tiers = [
        {"map": {"raw_output": _raw({"d": "reference"})}},
        {"map": {"raw_output": _raw({"d": "other"})}},
    ]

    assert dataset_roles(tiers)["d"]["role"] == "reference"


def test_dataset_roles_fills_in_name_from_a_later_diagnostic() -> None:
    tier = {
        "first": {"raw_output": _raw({"m1": "to_benchmark"})},
        "second": {
            "raw_output": _raw({"m1": "to_benchmark"}),
            "data_sources": pd.DataFrame({"id": ["m1"], "name": ["My Model"]}),
        },
        "third": {
            "raw_output": _raw({"m1": "to_benchmark"}),
            "data_sources": pd.DataFrame({"id": ["m1"], "name": ["Renamed"]}),
        },
    }

    # The first real name sticks; a later, different one does not replace it.
    assert dataset_roles([tier])["m1"]["name"] == "My Model"


def test_dataset_roles_skips_diagnostics_without_usable_raw_output() -> None:
    tier = {
        "metrics_only": {"metrics": metrics_table([("ghost", "tas", 1.0)])},
        "empty": {"raw_output": _raw({"ghost": "other"}).iloc[0:0]},
        "no_type": {"raw_output": _raw({"ghost": "other"}).drop(columns="data_type")},
        "nameless_sources": {
            "raw_output": _raw({"m1": "to_benchmark"}),
            "data_sources": pd.DataFrame({"id": ["m1"]}),
        },
        "empty_sources": {
            "raw_output": _raw({"o": "other"}),
            "data_sources": pd.DataFrame({"id": [], "name": []}),
        },
    }

    assert dataset_roles([tier]) == {
        "m1": {"role": "to_benchmark", "name": "m1"},
        "o": {"role": "other", "name": "o"},
    }


def test_dataset_roles_without_tiers_is_empty() -> None:
    assert dataset_roles([]) == {}


# ---------------------------------------------------------------------------
# role_badge / render_compare_line
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data_id", "expected"),
    [
        ("MODEL", "<span class='lb-role lb-role-model'>Model</span>"),
        ("ERA5", "<span class='lb-role'>Reference</span>"),
        ("OTHER", "<span class='lb-role'>Comparison</span>"),
        ("unknown-id", ""),
    ],
)
def test_role_badge(data_id: str, expected: str) -> None:
    assert role_badge(data_id, ROLES) == expected


def test_role_badge_is_empty_for_unknown_role_or_missing_roles() -> None:
    assert role_badge("x", {"x": {"role": "mystery", "name": "x"}}) == ""
    assert role_badge("MODEL", None) == ""


def test_render_compare_line_lists_model_comparisons_and_references() -> None:
    roles = {
        "o2": {"role": "other", "name": "Zeta"},
        "o1": {"role": "other", "name": "Alpha"},
        "m_tier1": {"role": "to_benchmark", "name": "My Model"},
        "m_tier2": {"role": "to_benchmark", "name": "My Model"},  # same model
        "r": {"role": "reference", "name": "ERA5 <v2>"},
        "odd": {"role": "mystery", "name": "Ignored"},
    }

    assert render_compare_line(roles, model_name="unused") == (
        "<dl class='lb-compare'>"
        "<div><dt>Benchmarked model</dt><dd><strong>My Model</strong></dd></div>"
        "<div><dt>Compared with</dt><dd>Alpha, Zeta</dd></div>"
        "<div><dt>References</dt><dd>ERA5 &lt;v2&gt;</dd></div>"
        "</dl>"
    )


def test_render_compare_line_falls_back_to_model_name_then_placeholder() -> None:
    only_ref = {"r": {"role": "reference", "name": ""}}

    with_name = render_compare_line(only_ref, model_name="ICON <dev>")
    assert "<strong>ICON &lt;dev&gt;</strong>" in with_name
    assert "Compared with" not in with_name
    # An empty display name falls back to the dataset id.
    assert "<dt>References</dt><dd>r</dd>" in with_name

    assert render_compare_line(None) == (
        "<dl class='lb-compare'>"
        "<div><dt>Benchmarked model</dt><dd><strong>not identified</strong></dd></div>"
        "</dl>"
    )


# ---------------------------------------------------------------------------
# build_leaderboard_data: ranking arithmetic
# ---------------------------------------------------------------------------


def test_leaderboard_without_metrics_is_empty() -> None:
    cases: list[dict[str, dict[str, pd.DataFrame]]] = [
        {},
        {"Tier 1": {}},
        {"Tier 1": {"map": pd.DataFrame()}},
    ]
    for all_metrics in cases:
        summary, detail = build_leaderboard_data(all_metrics)
        assert summary.empty
        assert detail.empty


def test_leaderboard_lower_is_better_for_rmse_and_emd() -> None:
    for metric in ("weighted_rmse", "weighted_emd"):
        table = metrics_table(
            [("A", "tas", 1.0), ("B", "tas", 2.0), ("C", "tas", 5.0)],
            metric=metric,
        )

        summary, detail = build_leaderboard_data({"Tier 2": {"map": table}})

        assert summary["data_id"].tolist() == ["A", "B", "C"]
        assert summary["Rank"].tolist() == [1.0, 2.0, 3.0]
        # distance from the worst value 5, over the range 4
        assert summary["Overall Score"].tolist() == pytest.approx([1.0, 0.75, 0.0])
        assert detail[f"_score_{metric}"].tolist() == pytest.approx([1.0, 0.75, 0.0])


def test_leaderboard_higher_is_better_for_pearsonr() -> None:
    table = metrics_table(
        [("A", "tas", 0.2), ("B", "tas", 0.9), ("C", "tas", 0.55)],
        metric="weighted_pearsonr",
    )

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}})

    assert summary["data_id"].tolist() == ["B", "C", "A"]
    # distance from the worst value 0.2, over the range 0.7
    assert summary["Overall Score"].tolist() == pytest.approx([1.0, 0.5, 0.0])


def test_leaderboard_overall_score_is_mean_of_the_three_normalised_metrics() -> None:
    table = pd.DataFrame(
        {
            "var_id": ["tas"] * 3,
            "data_id": ["A", "B", "C"],
            "weighted_rmse": [1.0, 2.0, 3.0],  # scores 1, 0.5, 0
            "weighted_pearsonr": [0.5, 0.9, 0.7],  # scores 0, 1, 0.5
            "weighted_emd": [4.0, 2.0, 2.5],  # scores 0, 1, 0.75
        },
    )

    summary, detail = build_leaderboard_data({"Tier 2": {"map": table}})

    assert _scores(summary) == pytest.approx(
        {"B": 2.5 / 3, "C": 1.25 / 3, "A": 1.0 / 3},
    )
    assert summary["data_id"].tolist() == ["B", "C", "A"]
    assert _ranks(summary) == {"B": 1.0, "C": 2.0, "A": 3.0}
    assert detail["tier"].unique().tolist() == ["Tier 2"]
    assert detail["diagnostic"].unique().tolist() == ["map"]
    assert detail["_overall_score"].tolist() == pytest.approx(
        [1.0 / 3, 2.5 / 3, 1.25 / 3],
    )


def test_leaderboard_min_max_summary_order_for_reference_input() -> None:
    summary, _ = build_leaderboard_data({"Tier 2": {"map": DISAGREEING_EMD}})

    assert summary["data_id"].tolist() == ["B", "A", "C"]
    assert _scores(summary) == pytest.approx({"B": 0.75, "A": 0.5, "C": 4.0 / 9.0})


def test_leaderboard_normalises_per_tier_diagnostic_and_variable() -> None:
    # The same diagnostic and variable in two tiers must not be pooled: pooled,
    # A's 1 and 10 would be the two extremes of one group.
    tier1 = metrics_table([("A", "tas", 1.0), ("B", "tas", 2.0)])
    tier2 = metrics_table([("A", "tas", 10.0), ("B", "tas", 20.0)])
    two_vars = metrics_table(
        [("A", "tas", 5.0), ("B", "tas", 1.0), ("A", "pr", 5.0), ("B", "pr", 9.0)],
    )

    summary, detail = build_leaderboard_data(
        {"Tier 1": {"map": tier1}, "Tier 2": {"map": tier2, "zonal": two_vars}},
    )

    # A: 1, 1, 0 (tas), 1 (pr); B: 0, 0, 1, 0
    assert _scores(summary) == pytest.approx({"A": 0.75, "B": 0.25})
    assert detail["tier"].tolist() == ["Tier 1"] * 2 + ["Tier 2"] * 6
    assert detail["diagnostic"].tolist() == ["map"] * 4 + ["zonal"] * 4


def test_leaderboard_tied_datasets_get_equal_scores() -> None:
    table = metrics_table([("C", "tas", 1.0), ("B", "tas", 1.0), ("A", "tas", 3.0)])

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}})

    assert _scores(summary) == pytest.approx({"B": 1.0, "C": 1.0, "A": 0.0})
    assert summary["data_id"].tolist()[-1] == "A"
    assert sorted(summary["Rank"].tolist()) == [1.0, 2.0, 3.0]


def test_leaderboard_all_equal_metric_scores_one_half() -> None:
    table = metrics_table([("A", "tas", 2.0), ("B", "tas", 2.0)])

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}})

    assert _scores(summary) == pytest.approx({"A": 0.5, "B": 0.5})


def test_leaderboard_single_dataset_scores_one_half_and_ranks_first() -> None:
    table = pd.DataFrame(
        {
            "var_id": ["tas", "pr"],
            "data_id": ["A", "A"],
            "weighted_rmse": [1.0, 7.0],
            "weighted_pearsonr": [0.9, 0.1],
        },
    )

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}})

    assert summary["data_id"].tolist() == ["A"]
    assert summary["Rank"].tolist() == [1.0]
    assert summary["Overall Score"].tolist() == pytest.approx([0.5])


def test_leaderboard_ignores_missing_metric_of_one_dataset() -> None:
    table = pd.DataFrame(
        {
            "var_id": ["tas"] * 3,
            "data_id": ["A", "B", "C"],
            "weighted_rmse": [1.0, 2.0, 3.0],  # scores 1, 0.5, 0
            "weighted_emd": [np.nan, 1.0, 5.0],  # scores -, 1, 0
        },
    )

    summary, detail = build_leaderboard_data({"Tier 2": {"map": table}})

    # A is scored on RMSE alone; the NaN neither counts as 0 nor shifts the
    # min/max that B and C are normalised with.
    assert _scores(summary) == pytest.approx({"A": 1.0, "B": 0.75, "C": 0.0})
    assert summary["data_id"].tolist() == ["A", "B", "C"]
    assert np.isnan(detail.loc[detail["data_id"] == "A", "_score_weighted_emd"]).all()


def test_leaderboard_dataset_absent_from_one_diagnostic() -> None:
    full = metrics_table([("A", "tas", 1.0), ("B", "tas", 2.0), ("C", "tas", 3.0)])
    without_c = metrics_table([("A", "tas", 4.0), ("B", "tas", 2.0)])

    summary, _ = build_leaderboard_data(
        {"Tier 2": {"map": full, "zonal": without_c}},
    )

    # A: mean(1, 0); B: mean(0.5, 1); C: only the map, 0.
    assert _scores(summary) == pytest.approx({"A": 0.5, "B": 0.75, "C": 0.0})
    assert summary["data_id"].tolist() == ["B", "A", "C"]


def test_leaderboard_reference_rows_are_scored_but_not_ranked() -> None:
    table = metrics_table(
        [("OBS2", "tas", 1.0), ("M1", "tas", 2.0), ("M2", "tas", 3.0)],
    )
    roles = {
        "OBS2": {"role": "reference", "name": "OBS2"},
        "M1": {"role": "to_benchmark", "name": "M1"},
    }

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}}, roles)

    assert summary.columns.tolist() == ["Rank", "data_id", "Overall Score"]
    assert summary["data_id"].tolist() == ["OBS2", "M1", "M2"]
    assert np.isnan(summary["Rank"].iloc[0])
    assert summary["Rank"].tolist()[1:] == [1.0, 2.0]
    assert summary["Overall Score"].tolist() == pytest.approx([1.0, 0.5, 0.0])


def test_leaderboard_without_metric_columns_has_no_scores() -> None:
    table = pd.DataFrame({"var_id": ["tas", "tas"], "data_id": ["A", "B"]})

    summary, detail = build_leaderboard_data({"Tier 2": {"map": table}})

    assert sorted(summary["data_id"]) == ["A", "B"]
    assert summary["Overall Score"].isna().all()
    assert detail["_overall_score"].isna().all()


def test_leaderboard_unscored_dataset_is_not_ranked() -> None:
    table = pd.DataFrame(
        {
            "var_id": ["tas"] * 3,
            "data_id": ["A", "B", "C"],
            "weighted_rmse": [1.0, np.nan, 2.0],
            "weighted_emd": [1.0, np.nan, 3.0],
        },
    )

    summary, _ = build_leaderboard_data({"Tier 2": {"map": table}})

    ranked = summary.dropna(subset=["Rank"])
    assert ranked["data_id"].tolist() == ["A", "C"]
    assert "nan" not in _render_summary_table(summary, "lb")


@pytest.mark.xfail(
    strict=True,
    reason=(
        "the summary table (min-max normalised score) and the scoreboard "
        "(1 - metric/median) order the same EMD-only input differently"
    ),
)
def test_summary_and_scoreboard_agree_on_the_order() -> None:
    all_metrics = {"Tier 2": {"map": DISAGREEING_EMD}}

    summary, _ = build_leaderboard_data(all_metrics)
    fig = build_scoreboard_figure(all_metrics)

    assert fig is not None
    assert summary["data_id"].tolist() == list(fig.data[0].y)


# ---------------------------------------------------------------------------
# Summary / detail tables
# ---------------------------------------------------------------------------


def _summary(rows: list[tuple[float, str, float]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["Rank", "data_id", "Overall Score"])


def test_render_summary_table_rows() -> None:
    summary = _summary(
        [
            (np.nan, "ERA5", 0.987),
            (1.0, "OTHER", 0.75),
            (2.0, "MODEL", 0.5),
            (3.0, "c<d", 0.25),
            (4.0, "last", 0.0),
        ],
    )

    html = _render_summary_table(summary, "lb-main", ROLES)

    assert html.startswith("<div class='lb-table-wrap'><table class='lb' id='lb-main'>")
    assert "onclick='sortTable(\"lb-main\",2,true)'>Overall score" in html
    rows = html.split("<tbody>")[1].split("</tbody>")[0].split("</tr>")[:-1]
    assert len(rows) == 5
    # reference: no rank, muted row, role badge
    assert rows[0].startswith("<tr class='is-ref'><td class='rank '>\u2013</td>")
    assert "<td>ERA5<span class='lb-role'>Reference</span></td>" in rows[0]
    assert "style='width:98.7%;'" in rows[0]
    assert "<span class='bar-val'>98.7%</span>" in rows[0]
    # ranked rows carry medals for the first three places only
    assert rows[1].startswith("<tr class=''><td class='rank medal-1'>1</td>")
    assert rows[2].startswith("<tr class='is-model'><td class='rank medal-2'>2</td>")
    assert "<span class='lb-role lb-role-model'>Model</span>" in rows[2]
    assert rows[3].startswith("<tr class=''><td class='rank medal-3'>3</td>")
    assert "<td>c&lt;d</td>" in rows[3]
    assert rows[4].startswith("<tr class=''><td class='rank '>4</td>")
    assert "<span class='bar-val'>0.0%</span>" in rows[4]
    assert html.endswith(f"<p class='lb-note'>{UNRANKED_NOTE}</p>")


def test_render_summary_table_without_unranked_rows_has_no_note() -> None:
    html = _render_summary_table(_summary([(1.0, "A", 1.0)]), "lb")

    assert UNRANKED_NOTE not in html
    assert html.endswith("</table></div>")
    assert "is-model" not in html
    assert "lb-role" not in html


def test_render_summary_table_keeps_benchmarked_reference_highlighted() -> None:
    # An unranked row of the benchmarked model is shown as the model.
    html = _render_summary_table(_summary([(np.nan, "MODEL", 0.5)]), "lb", ROLES)

    assert "<tr class='is-model'><td class='rank '>\u2013</td>" in html


def _detail(tiers: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "var_id": ["tas", "p<r"],
            "data_id": ["MODEL", "OTHER"],
            "weighted_rmse": [1.23456, np.nan],
            "weighted_emd": [0.5, 2.0],
            "tier": tiers,
            "diagnostic": ["map", "map"],
            "_score_weighted_rmse": [1.0, 0.0],
            "_overall_score": [1.0, 0.0],
        },
    )


def test_render_detail_table_empty_is_blank() -> None:
    assert _render_detail_table(pd.DataFrame(), "detail") == ""


def test_render_detail_table_single_tier_hides_tier_column() -> None:
    html = _render_detail_table(_detail(["Tier 2", "Tier 2"]), "detail", ROLES)

    head = html.split("<thead><tr>")[1].split("</tr></thead>")[0]
    assert head.count("<th ") == 5
    assert "Tier" not in head
    # string columns sort as text, metric columns as numbers
    assert "onclick='sortTable(\"detail\",0,false)'>Dataset</th>" in head
    assert "onclick='sortTable(\"detail\",1,false)'>Diagnostic</th>" in head
    assert "onclick='sortTable(\"detail\",2,false)'>Variable</th>" in head
    assert "onclick='sortTable(\"detail\",3,true)'>Weighted RMSE<span" in head
    assert "onclick='sortTable(\"detail\",4,true)'>EMD<span" in head
    assert "Pearson" not in head
    assert "_score" not in html
    assert "_overall_score" not in html

    body = html.split("<tbody>")[1].split("</tbody>")[0]
    assert body == (
        "<tr class='is-model'><td>MODEL</td><td>map</td><td>tas</td>"
        "<td class='score-cell'>1.2346</td><td class='score-cell'>0.5000</td></tr>"
        "<tr class=''><td>OTHER</td><td>map</td><td>p&lt;r</td>"
        "<td>—</td><td class='score-cell'>2.0000</td></tr>"
    )


def test_render_detail_table_several_tiers_show_tier_column() -> None:
    html = _render_detail_table(_detail(["Tier 1", "Tier 2"]), "detail")

    assert "onclick='sortTable(\"detail\",1,false)'>Tier</th>" in html
    assert "<td>MODEL</td><td>Tier 1</td><td>map</td>" in html
    assert "is-model" not in html  # no roles given


def test_render_detail_table_tolerates_missing_columns() -> None:
    detail = _detail(["Tier 2", "Tier 2"]).drop(
        columns=["tier", "diagnostic", "weighted_emd"],
    )

    html = _render_detail_table(detail, "detail")

    head = html.split("<thead><tr>")[1].split("</tr></thead>")[0]
    assert head.count("<th ") == 3
    assert "<td>MODEL</td><td>tas</td><td class='score-cell'>1.2346</td>" in html


# ---------------------------------------------------------------------------
# build_scoreboard_figure
# ---------------------------------------------------------------------------


def test_scoreboard_is_none_without_usable_metrics() -> None:
    all_nan = metrics_table([("A", "tas", np.nan), ("B", "tas", np.nan)])
    rmse_only = metrics_table([("A", "tas", 1.0)], metric="weighted_rmse")

    assert build_scoreboard_figure({}) is None
    assert build_scoreboard_figure({"T": {"a": None, "b": pd.DataFrame()}}) is None  # type: ignore[dict-item]
    assert build_scoreboard_figure({"T": {"map": rmse_only}}) is None
    assert build_scoreboard_figure({"T": {"map": all_nan}}) is None


def test_scoreboard_relative_scores_and_order() -> None:
    roles = {"C": {"role": "to_benchmark", "name": "C"}}

    fig = build_scoreboard_figure({"Tier 2": {"map": DISAGREEING_EMD}}, roles=roles)

    assert fig is not None
    heatmap = fig.data[0]
    assert list(heatmap.x) == ["x", "y", "Mean relative score"]
    # best first; the benchmarked model's label is bold
    assert list(heatmap.y) == ["B", "<b>C</b>", "A"]
    np.testing.assert_allclose(
        np.array(heatmap.z, dtype=float),
        [[0.0, 0.5, 0.25], [-0.5, 0.0, -0.25], [0.5, -4.0, -1.75]],
    )
    assert [list(row) for row in heatmap.text] == [
        ["0.00", "0.50", "0.25"],
        ["-0.50", "0.00", "-0.25"],
        ["0.50", "-4.00", "-1.75"],
    ]
    assert (heatmap.zmin, heatmap.zmax) == (-1.0, 1.0)
    # A's -4 lies beyond the colour range: flagged on the lowest tick
    assert list(heatmap.colorbar.ticktext) == ["▼-1", "-0.5", "0", "0.5", "1.0"]
    assert list(heatmap.colorbar.tickvals) == [-1.0, -0.5, 0.0, 0.5, 1.0]
    assert heatmap.colorbar.title.text == "Relative score (blue = better)"
    assert "Relative score = 1 \u2212 EMD / median EMD" in fig.layout.title.text
    # the best dataset is drawn at the top
    assert fig.layout.yaxis.autorange == "reversed"
    # the box marks the "Mean relative score" column
    box = fig.layout.shapes[0]
    assert (box.x0, box.x1) == (1.5, 2.5)
    assert fig.layout.height == 340


def test_scoreboard_positive_scores_are_blue() -> None:
    fig = build_scoreboard_figure({"Tier 2": {"map": DISAGREEING_EMD}})

    assert fig is not None
    colorscale = fig.data[0].colorscale
    low, high = colorscale[0][1], colorscale[-1][1]
    assert _is_blue(high)
    assert not _is_blue(low)


def _is_blue(rgb: str) -> bool:
    red, _, blue = (int(part) for part in rgb.strip("rgb()").split(","))
    return blue > red


def test_scoreboard_averages_over_diagnostics_and_uses_requested_metric() -> None:
    first = metrics_table(
        [("A", "tas", 1.0), ("B", "tas", 2.0), ("C", "tas", 4.0)],
        metric="weighted_rmse",
    )
    # C has no "zonal" row; its NaN "pr" stays blank and out of its mean
    second = metrics_table(
        [("A", "tas", 3.0), ("B", "tas", 1.0), ("A", "pr", 2.0), ("B", "pr", 6.0)],
        metric="weighted_rmse",
    )

    fig = build_scoreboard_figure(
        {"Tier 1": {"map": first}, "Tier 2": {"zonal": second}},
        metric="weighted_rmse",
    )

    assert fig is not None
    heatmap = fig.data[0]
    assert list(heatmap.x) == ["pr", "tas", "Mean relative score"]
    # tas: map median 2 -> A .5, B 0, C -1; zonal median 2 -> A -.5, B .5
    # pr:  zonal median 4 -> A .5, B -.5
    # A: tas 0, pr .5 -> .25; B: tas .25, pr -.5 -> -.125; C: tas -1 -> -1
    assert list(heatmap.y) == ["A", "B", "C"]
    np.testing.assert_allclose(
        np.array(heatmap.z, dtype=float),
        [[0.5, 0.0, 0.25], [-0.5, 0.25, -0.125], [np.nan, -1.0, -1.0]],
    )
    assert list(heatmap.text[2]) == ["", "-1.00", "-1.00"]
    assert heatmap.colorbar.ticktext[0] == "-1"
    assert "1 \u2212 Weighted RMSE / median Weighted RMSE" in fig.layout.title.text


def test_scoreboard_grows_with_the_number_of_datasets() -> None:
    table = metrics_table([(f"M{i:02d}", "tas", float(i + 1)) for i in range(10)])

    fig = build_scoreboard_figure({"Tier 2": {"map": table}})

    assert fig is not None
    assert _plain(fig.data[0].y) == [f"M{i:02d}" for i in range(10)]
    assert fig.layout.height == 220 + 24 * 10


@pytest.mark.parametrize(("n_variables", "labelled"), [(5, True), (40, False)])
def test_scoreboard_numbers_only_if_they_fit(n_variables: int, labelled: bool) -> None:
    table = metrics_table(
        [(d, f"v{i}", i + 1.0) for d in ("A", "B") for i in range(n_variables)],
    )
    fig = build_scoreboard_figure({"Tier 2": {"map": table}})
    assert fig is not None
    assert bool(fig.data[0].texttemplate) is labelled


def test_scoreboard_single_dataset_shows_raw_metric() -> None:
    table = metrics_table([("A", "x", 1.0), ("A", "y", 10.0)])
    roles = {"A": {"role": "to_benchmark", "name": "A"}}

    fig = build_scoreboard_figure({"Tier 2": {"map": table}}, roles=roles)

    assert fig is not None
    heatmap = fig.data[0]
    assert list(heatmap.y) == ["<b>A</b>"]
    np.testing.assert_allclose(np.array(heatmap.z, dtype=float), [[1.0, 10.0, 5.5]])
    assert [list(row) for row in heatmap.text] == [["1", "10", "5.5"]]
    assert heatmap.zmin == 0
    # 98th percentile of (1, 5.5, 10)
    assert heatmap.zmax == pytest.approx(np.percentile([1.0, 5.5, 10.0], 98))
    assert heatmap.colorbar.title.text == "EMD<br>(lower = better)"
    assert heatmap.colorbar.tickvals is None
    assert "EMD per variable" in fig.layout.title.text


def test_scoreboard_single_dataset_with_zero_metric_keeps_a_colour_range() -> None:
    table = metrics_table([("A", "x", 0.0)])

    fig = build_scoreboard_figure({"Tier 2": {"map": table}})

    assert fig is not None
    assert (fig.data[0].zmin, fig.data[0].zmax) == (0, 1e-6)


def test_scoreboard_single_dataset_colours_lower_metric_blue() -> None:
    table = metrics_table([("A", "x", 1.0), ("A", "y", 10.0)])

    fig = build_scoreboard_figure({"Tier 2": {"map": table}})

    assert fig is not None
    heatmap = fig.data[0]
    assert "blue = lower = better" in fig.layout.title.text
    colorscale = list(heatmap.colorscale)
    if heatmap.reversescale:
        colorscale.reverse()
    assert _is_blue(colorscale[0][1])  # colour of zmin, the best value


@pytest.mark.xfail(
    strict=True,
    reason=(
        "a zero median metric makes the relative score -inf/NaN: every cell is "
        "blank and the dataset with the largest error is listed first"
    ),
)
def test_scoreboard_zero_median_keeps_worst_dataset_last() -> None:
    table = metrics_table([("A", "tas", 0.0), ("B", "tas", 0.0), ("C", "tas", 3.0)])

    fig = build_scoreboard_figure({"Tier 2": {"map": table}})

    assert fig is not None
    assert list(fig.data[0].y)[-1] == "C"
