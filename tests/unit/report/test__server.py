from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
import webbrowser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import ibis
import pandas as pd
import plotly
import pytest

from climateeval.report import _figures, _server
from tests.unit.report._report_test_data import (
    MODEL,
    OTHER,
    REFERENCE,
    demo_diagnostics,
    write_database,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

HOST = "127.0.0.1"
JOIN_TIMEOUT = 60.0
TAS = {"id": "tas", "long_name": "Near-Surface Air Temperature", "units": "K"}

# The real classes and builders, whatever a fixture has patched in meanwhile.
_REAL_SERVER = _server._Server
_REAL_BUILDERS = dict(_server._FIGURE_BUILDERS)

# No proxy: the requests must reach the local test server directly.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Response:
    def __init__(self, status: int, headers: Any, body: bytes) -> None:
        self.status = status
        self.content_type = headers["Content-Type"]
        self.headers = headers
        self.body = body

    def json(self) -> Any:
        return json.loads(self.body)


def _get(url: str) -> Response:
    try:
        with _OPENER.open(url, timeout=JOIN_TIMEOUT) as response:
            return Response(response.status, response.headers, response.read())
    except urllib.error.HTTPError as error:
        with error:
            return Response(error.code, error.headers, error.read())


def _join_helper_threads() -> None:
    """Wait for the figure pre-build and browser timer threads of ``serve``."""
    for thread in threading.enumerate():
        if thread.name == "fig-prebuild" or isinstance(thread, threading.Timer):
            thread.join(JOIN_TIMEOUT)
            assert not thread.is_alive()


@pytest.fixture(scope="module")
def demo_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("report_server") / "Tier2_demo.ddb"
    return write_database(path, demo_diagnostics())


@pytest.fixture(scope="module")
def empty_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("report_server_empty") / "Tier1_empty.ddb"
    ibis.connect(f"duckdb://{path}").disconnect()
    return path


def _isolate_state(patch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Give the server a fresh state; ``patch`` restores the previous one."""
    for key, value in list(_server._STATE.items()):
        patch.setitem(_server._STATE, key, value)
    patch.setitem(_server._STATE, "roles", _server._STATE.get("roles", {}))
    patch.setitem(_server._STATE, "fig_cache", {})
    patch.setattr(_server, "_Server", _REAL_SERVER)
    for dtype, builder in _REAL_BUILDERS.items():
        patch.setitem(_server._FIGURE_BUILDERS, dtype, builder)
    # Map figures draw coastlines; keep cartopy's Natural Earth lookup out.
    patch.setattr(_figures, "_COASTLINES", ([], []))
    return _server._STATE


def _count_builders(patch: pytest.MonkeyPatch) -> Counter[str]:
    """Count the calls of every figure builder, per figure type."""
    calls: Counter[str] = Counter()

    def counted(dtype: str, builder: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            calls[dtype] += 1
            return builder(*args, **kwargs)

        return wrapper

    for dtype, builder in _server._FIGURE_BUILDERS.items():
        patch.setitem(_server._FIGURE_BUILDERS, dtype, counted(dtype, builder))
    return calls


def _fail_histogram(patch: pytest.MonkeyPatch) -> Counter[str]:
    """Make the Histogram builder raise; count its calls."""
    calls: Counter[str] = Counter()

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        calls["Histogram"] += 1
        msg = "histogram exploded"
        raise RuntimeError(msg)

    patch.setitem(_server._FIGURE_BUILDERS, "Histogram", boom)
    return calls


@pytest.fixture
def state(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Return the module-level server state, restored after the test."""
    return _isolate_state(monkeypatch)


@pytest.fixture
def builder_calls(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    return _count_builders(monkeypatch)


@pytest.fixture
def failing_histogram(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    return _fail_histogram(monkeypatch)


@pytest.fixture
def loaded(state: dict[str, Any], demo_db: Path) -> dict[str, Any]:
    _server._load_state([demo_db], "ICON-test", "Jane Doe", "ClimateEval devs")
    return state


@pytest.fixture
def no_browser(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    opened: list[str] = []
    monkeypatch.setattr(webbrowser, "open", opened.append)
    return opened


@dataclass
class Served:
    """A running ``serve()`` and the builder call counts behind it."""

    url: str
    builder_calls: Counter[str]
    histogram_failures: Counter[str]


@pytest.fixture(scope="module")
def running_server(demo_db: Path) -> Iterator[Served]:
    """Run ``serve()`` once per module on an ephemeral local port."""
    servers: list[Any] = []
    bound = threading.Event()
    opened: list[str] = []

    class _RecordingServer(_REAL_SERVER):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            servers.append(self)
            bound.set()

    thread = threading.Thread(
        target=_server.serve,
        args=([demo_db],),
        kwargs={
            "model_name": "ICON-test",
            "user_name": "Jane Doe",
            "host": HOST,
            "port": 0,
            "open_browser": False,
        },
        name="report-serve-test",
        daemon=True,
    )
    with pytest.MonkeyPatch.context() as patch:
        _isolate_state(patch)
        builder_calls = _count_builders(patch)
        histogram_failures = _fail_histogram(patch)
        patch.setattr(webbrowser, "open", opened.append)
        patch.setattr(_server, "_Server", _RecordingServer)
        thread.start()
        try:
            while not bound.wait(0.05):
                assert thread.is_alive(), "serve() ended before starting a server"
            _join_helper_threads()  # the figure cache is warm from here on
            host, port = servers[0].server_address[:2]
            assert host == HOST
            yield Served(f"http://{HOST}:{port}", builder_calls, histogram_failures)
        finally:
            for server in servers:
                server.shutdown()
            thread.join(JOIN_TIMEOUT)
            for server in servers:
                server.server_close()
            _join_helper_threads()
    assert not thread.is_alive()
    assert servers[0].socket.fileno() == -1
    assert opened == []


@pytest.fixture
def served(
    running_server: Served,
    monkeypatch: pytest.MonkeyPatch,
) -> Served:
    """Return the running server, its state in place for this test."""
    assert _server._STATE["tiers"], "another test left the server state replaced"
    monkeypatch.setattr(_figures, "_COASTLINES", ([], []))
    return running_server


# ---------------------------------------------------------------------------
# State loading
# ---------------------------------------------------------------------------


def test_load_state_builds_tiers_metrics_and_roles(
    state: dict[str, Any],
    demo_db: Path,
    empty_db: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _server._load_state(
        [empty_db, demo_db],
        "ICON-test",
        "Jane Doe",
        "ClimateEval devs",
        {"Period": "2000-2010"},
    )

    assert f"[warn] No diagnostic data found in {empty_db}" in capsys.readouterr().err
    # the empty database is skipped but still counts for the tier numbering
    assert [tier["id"] for tier in state["tiers"]] == ["tier1"]
    tier = state["tiers"][0]
    assert tier["label"] == "Tier 2 Demo"
    assert tier["db_path"] == demo_db
    assert set(tier["db_data"]) == set(demo_diagnostics())
    assert tier["diag_types"] == {
        "map": "Map",
        "annual_cycle": "AnnualCycle",
        "histogram": "Histogram",
        "lonely": "Unknown",
        "all_nan": "AnnualCycle",
    }
    # metrics of every diagnostic with data; metrics-only diagnostics are left out
    metrics = state["all_metrics"]["Tier 2 Demo"]
    assert set(metrics) == {"map", "annual_cycle", "histogram", "lonely", "all_nan"}
    assert metrics["map"]["weighted_rmse"].tolist() == [1.0, 2.0]
    assert metrics["histogram"].empty
    assert state["roles"] == {
        MODEL: {"role": "to_benchmark", "name": "My Model"},
        REFERENCE: {"role": "reference", "name": "ERA5 reanalysis"},
        OTHER: {"role": "other", "name": "Other Model"},
    }
    for text in ("ICON-test", "Jane Doe", "ClimateEval devs", "2000-2010"):
        assert text in state["html_shell"]
    assert json.loads(state["lb_json"])["summary"][0]["data_id"] == MODEL


def test_load_state_skips_raw_output_without_rows(
    state: dict[str, Any],
    tmp_path: Path,
) -> None:
    raw = demo_diagnostics()["annual_cycle"]["raw_output"]
    db_path = write_database(
        tmp_path / "out.ddb",
        {
            "no_rows": {
                "raw_output": raw.iloc[0:0],
                "metrics": demo_diagnostics()["map"]["metrics"],
            },
        },
    )

    _server._load_state([db_path], "", "", "")

    assert state["tiers"][0]["diag_types"] == {"no_rows": "AnnualCycle"}
    assert state["all_metrics"] == {"Out": {}}
    assert state["roles"] == {}
    # nothing to rank, nothing to plot
    assert json.loads(state["lb_json"]) == {}
    assert json.loads(_server._build_structure()) == {
        "tiers": [{"id": "tier0", "label": "Out", "diagnostics": []}],
    }
    assert _server._get_figure_json("tier0", "no_rows", "tas") is None


def test_load_state_tolerates_missing_variables_table(
    state: dict[str, Any],
    tmp_path: Path,
) -> None:
    raw = demo_diagnostics()["annual_cycle"]["raw_output"]
    db_path = write_database(tmp_path / "out.ddb", {"cycle": {"raw_output": raw}})

    _server._load_state([db_path], "", "", "")

    assert state["tiers"][0]["diag_types"] == {"cycle": "AnnualCycle"}
    diagnostics = json.loads(_server._build_structure())["tiers"][0]["diagnostics"]
    # no metadata: the id stands in for the name
    assert diagnostics[0]["variables"] == [
        {"id": "tas", "long_name": "tas", "units": ""},
    ]


# ---------------------------------------------------------------------------
# Figure building and caching
# ---------------------------------------------------------------------------


def test_get_figure_json_builds_a_diagnostic_once(
    loaded: dict[str, Any],
    builder_calls: Counter[str],
) -> None:
    first = _server._get_figure_json("tier0", "annual_cycle", "tas")

    assert first is not None
    figure = json.loads(first)
    assert {trace["name"] for trace in figure["data"]} >= {MODEL}
    assert builder_calls == {"AnnualCycle": 1}
    assert list(loaded["fig_cache"]) == [("tier0", "annual_cycle", "tas", False)]

    assert _server._get_figure_json("tier0", "annual_cycle", "tas") is first
    assert builder_calls == {"AnnualCycle": 1}


@pytest.mark.parametrize(
    ("tier_id", "diag_name", "var_id"),
    [
        ("tier9", "map", "tas"),  # unknown tier
        ("tier0", "nope", "tas"),  # unknown diagnostic
        ("tier0", "performance_metrics", "tas"),  # metrics only, no raw_output
        ("tier0", "lonely", "tas"),  # no figure type for its coordinates
        ("tier0", "annual_cycle", "pr"),  # variable without data
        ("tier0", "annual_cycle", "nope"),  # unknown variable
    ],
)
def test_get_figure_json_is_none_when_there_is_no_figure(
    loaded: dict[str, Any],
    tier_id: str,
    diag_name: str,
    var_id: str,
) -> None:
    assert _server._get_figure_json(tier_id, diag_name, var_id) is None


def test_failing_builder_is_reported_and_retried(
    loaded: dict[str, Any],
    failing_histogram: Counter[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert _server._get_figure_json("tier0", "histogram", "tas") is None
    assert (
        "[warn] figure build failed for tier0/histogram: histogram exploded"
        in capsys.readouterr().err
    )
    assert loaded["fig_cache"] == {}

    # a failure is not cached
    assert _server._get_figure_json("tier0", "histogram", "tas") is None
    assert failing_histogram["Histogram"] == 2


def test_histogram_figure_is_keyed_by_the_binned_variable(
    loaded: dict[str, Any],
) -> None:
    assert _server._get_figure_json("tier0", "histogram", "tas") is not None
    assert list(loaded["fig_cache"]) == [("tier0", "histogram", "tas", False)]


def test_prebuild_all_figures_builds_only_what_is_missing(
    loaded: dict[str, Any],
    builder_calls: Counter[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    _server._get_figure_json("tier0", "map", "tas")
    assert builder_calls == {"Map": 1}

    _server._prebuild_all_figures()

    # map was built already, and all_nan has no variable with data
    assert builder_calls == {"Map": 1, "AnnualCycle": 1, "Histogram": 1}
    assert set(loaded["fig_cache"]) == {
        ("tier0", "map", "tas", False),
        ("tier0", "annual_cycle", "tas", False),
        ("tier0", "histogram", "tas", False),
    }
    assert "[server] figure cache warm." in capsys.readouterr().out


@pytest.fixture
def many_datasets(state: dict[str, Any], tmp_path: Path) -> list[str]:
    """Load maps of two variables with more datasets than are shown at first."""
    names = [f"CMIP6_other-{i:02d}" for i in range(_server._MAX_OTHER_ROWS + 3)]
    datasets = [(MODEL, "to_benchmark"), (REFERENCE, "reference")]
    datasets += [(name, "other") for name in names]
    raw = pd.DataFrame(
        [
            {
                "data_id": dataset,
                "data_type": dtype,
                "latitude": lat,
                "longitude": lon,
                "tas": 280.0 + i + lat,
                "pr": 1.0 + i,
            }
            for i, (dataset, dtype) in enumerate(datasets)
            for lat in (-45.0, 45.0)
            for lon in (90.0, 270.0)
        ],
    )
    db_path = write_database(tmp_path / "many.ddb", {"map": {"raw_output": raw}})
    _server._load_state([db_path], "", "", "")
    return names


def _drawn(figure: bytes | None) -> set[str]:
    assert figure is not None
    return {trace.get("name") for trace in json.loads(figure)["data"]}


def test_only_the_requested_variable_is_built(
    many_datasets: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[list[str]] = []
    builder = _server._FIGURE_BUILDERS["Map"]

    def record(data_df: pd.DataFrame, *args: Any) -> Any:
        built.append(_server.get_var_cols(data_df))
        return builder(data_df, *args)

    monkeypatch.setitem(_server._FIGURE_BUILDERS, "Map", record)

    assert _server._get_figure_json("tier0", "map", "pr") is not None
    assert built == [["pr"]]


def test_other_datasets_are_drawn_on_demand(many_datasets: list[str]) -> None:
    shown = many_datasets[: _server._MAX_OTHER_ROWS]
    hidden = many_datasets[_server._MAX_OTHER_ROWS :]

    figure = _server._get_figure_json("tier0", "map", "tas")
    assert _drawn(figure) >= {MODEL, REFERENCE, *shown}
    assert not _drawn(figure) & set(hidden)
    assert json.loads(figure or b"")["layout"]["meta"]["hiddenDatasets"] == len(hidden)

    figure = _server._get_figure_json("tier0", "map", "tas", all_datasets=True)
    assert _drawn(figure) >= {MODEL, REFERENCE, *many_datasets}
    assert "hiddenDatasets" not in json.loads(figure or b"")["layout"]["meta"]


def test_simultaneous_requests_build_a_figure_once(
    loaded: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: Counter[str] = Counter()
    started, finish = threading.Event(), threading.Event()
    builder = _server._FIGURE_BUILDERS["Map"]

    def slow(*args: Any) -> Any:
        calls["Map"] += 1
        started.set()
        assert finish.wait(JOIN_TIMEOUT)
        return builder(*args)

    monkeypatch.setitem(_server._FIGURE_BUILDERS, "Map", slow)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(_server._get_figure_json, "tier0", "map", "tas")
        assert started.wait(JOIN_TIMEOUT)
        second = pool.submit(_server._get_figure_json, "tier0", "map", "tas")
        # figures of other diagnostics do not have to wait
        assert _server._get_figure_json("tier0", "annual_cycle", "tas") is not None
        assert not first.done()
        finish.set()
        assert first.result(JOIN_TIMEOUT) is second.result(JOIN_TIMEOUT)

    assert calls == {"Map": 1}


def test_prebuild_waits_while_a_request_is_answered(
    loaded: dict[str, Any],
    builder_calls: Counter[str],
) -> None:
    thread = threading.Thread(target=_server._prebuild_all_figures)
    with _server._answering():
        thread.start()
        thread.join(0.2)
        assert thread.is_alive()
        assert not builder_calls
    thread.join(JOIN_TIMEOUT)
    assert not thread.is_alive()
    assert builder_calls["Map"] == 1


# ---------------------------------------------------------------------------
# Structure and leaderboard payloads
# ---------------------------------------------------------------------------


def _assert_demo_structure(structure: dict[str, Any]) -> None:
    assert [tier["id"] for tier in structure["tiers"]] == ["tier0"]
    tier = structure["tiers"][0]
    assert tier["label"] == "Tier 2 Demo"
    diagnostics = {diag["name"]: diag for diag in tier["diagnostics"]}
    # all_nan has no variable with data; performance_metrics has no raw_output
    assert set(diagnostics) == {"map", "annual_cycle", "histogram", "lonely"}
    assert {name: diag["type"] for name, diag in diagnostics.items()} == {
        "map": "Map",
        "annual_cycle": "AnnualCycle",
        "histogram": "Histogram",
        "lonely": "Unknown",
    }
    assert diagnostics["map"]["variables"] == [TAS]
    # pr holds no data in the annual cycle
    assert diagnostics["annual_cycle"]["variables"] == [TAS]
    # density_tas is the y-value of tas, not a variable
    assert diagnostics["histogram"]["variables"] == [TAS]
    assert diagnostics["lonely"]["variables"] == [TAS]
    assert diagnostics["annual_cycle"]["label"] == _figures._diag_display_label(
        "annual_cycle",
        "AnnualCycle",
    )


def test_build_structure(loaded: dict[str, Any]) -> None:
    _assert_demo_structure(json.loads(_server._build_structure()))


def _assert_demo_leaderboard(payload: dict[str, Any]) -> None:
    # map:          MODEL best on all three metrics       -> 1,   OTHER 0
    # annual_cycle: MODEL worse RMSE, better r and EMD    -> 2/3, OTHER 1/3
    assert [row["data_id"] for row in payload["summary"]] == [MODEL, OTHER]
    assert [row["Rank"] for row in payload["summary"]] == [1.0, 2.0]
    assert [row["Overall Score"] for row in payload["summary"]] == pytest.approx(
        [5.0 / 6.0, 1.0 / 6.0],
    )
    assert payload["detail"] == [
        {
            "data_id": data_id,
            "tier": "Tier 2 Demo",
            "diagnostic": diagnostic,
            "var_id": "tas",
            "weighted_rmse": rmse,
            "weighted_pearsonr": pearsonr,
            "weighted_emd": emd,
        }
        for diagnostic, data_id, rmse, pearsonr, emd in [
            # diagnostics come in the database's (alphabetical) order
            ("annual_cycle", MODEL, 2.0, 0.8, 1.0),
            ("annual_cycle", OTHER, 1.0, 0.6, 3.0),
            ("map", MODEL, 1.0, 0.9, 1.0),
            ("map", OTHER, 2.0, 0.5, 3.0),
        ]
    ]
    heatmap = payload["scoreboard"]["data"][0]
    assert heatmap["type"] == "heatmap"
    assert heatmap["x"] == ["tas", "Mean relative score"]
    assert heatmap["y"] == [f"<b>{MODEL}</b>", OTHER]
    # EMD 1 and 3 around a median of 2, in both diagnostics
    assert heatmap["z"] == [[0.5, 0.5], [-0.5, -0.5]]


def test_build_leaderboard_json(loaded: dict[str, Any]) -> None:
    payload = json.loads(_server._build_leaderboard_json())

    _assert_demo_leaderboard(payload)
    assert json.loads(loaded["lb_json"]) == payload


# ---------------------------------------------------------------------------
# HTTP endpoints of a running serve()
# ---------------------------------------------------------------------------


def test_root_serves_the_html_shell(served: Served) -> None:
    response = _get(f"{served.url}/")

    assert response.status == 200
    assert response.content_type == "text/html; charset=utf-8"
    assert response.headers["Cache-Control"] == "no-cache"
    assert int(response.headers["Content-Length"]) == len(response.body)
    html = response.body.decode()
    assert html == _server._STATE["html_shell"]
    assert "<html" in html
    assert "ICON-test" in html
    assert "Jane Doe" in html
    assert "Tier 2 Demo" in html


@pytest.mark.parametrize("path", ["/api/structure", "/api/structure/"])
def test_structure_endpoint(served: Served, path: str) -> None:
    response = _get(served.url + path)

    assert response.status == 200
    assert response.content_type == "application/json"
    _assert_demo_structure(response.json())


def test_leaderboard_endpoint(served: Served) -> None:
    response = _get(f"{served.url}/api/leaderboard?unused=1")

    assert response.status == 200
    assert response.content_type == "application/json"
    _assert_demo_leaderboard(response.json())


def test_figure_endpoint_serves_cached_figure_without_rebuilding(
    served: Served,
) -> None:
    # serve() pre-built every diagnostic once in the background:
    # map, and the two AnnualCycle diagnostics annual_cycle and all_nan
    assert served.builder_calls == {"Map": 1, "AnnualCycle": 1}

    first = _get(f"{served.url}/api/figure/tier0/map/tas")
    second = _get(f"{served.url}/api/figure/tier0/map/tas")
    cycle = _get(f"{served.url}/api/figure/tier0/annual_cycle/tas")

    assert first.status == 200
    assert first.content_type == "application/json"
    figure = first.json()
    assert set(figure) >= {"data", "layout"}
    assert figure["data"]
    assert second.body == first.body
    assert cycle.status == 200
    assert cycle.body != first.body
    assert served.builder_calls == {"Map": 1, "AnnualCycle": 1}


@pytest.mark.parametrize(
    "path",
    [
        "/api/figure/tier0/nope/tas",  # unknown diagnostic
        "/api/figure/tier9/map/tas",  # unknown tier
        "/api/figure/tier0/map/nope",  # unknown variable
        "/api/figure/tier0/performance_metrics/tas",  # nothing to plot
        "/api/figure/tier0/lonely/tas",  # unknown figure type
    ],
)
def test_figure_endpoint_unknown_figure_is_404(served: Served, path: str) -> None:
    response = _get(served.url + path)

    assert response.status == 404
    assert response.content_type == "application/json"
    assert response.json() == {"error": "not found"}


def test_figure_endpoint_failing_builder_is_404(
    served: Served,
    capsys: pytest.CaptureFixture[str],
) -> None:
    attempts = served.histogram_failures["Histogram"]
    assert attempts >= 1  # the background pre-build tried it first

    response = _get(f"{served.url}/api/figure/tier0/histogram/tas")

    assert response.status == 404
    assert response.json() == {"error": "not found"}
    # a failed build is not cached: the request tried again
    assert served.histogram_failures["Histogram"] == attempts + 1
    assert "figure build failed for tier0/histogram" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["/api/figure/tier0/map", "/api/figure/tier0"])
def test_figure_endpoint_incomplete_path_is_400(served: Served, path: str) -> None:
    response = _get(served.url + path)

    assert response.status == 400
    assert response.json() == {"error": "bad request"}


def test_plotly_js_endpoint_serves_the_bundled_library(served: Served) -> None:
    bundled = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"

    response = _get(f"{served.url}/plotly.js")

    assert response.status == 200
    assert response.content_type == "application/javascript"
    assert response.body == bundled.read_bytes()


@pytest.mark.parametrize("plotly_file", ["missing/plotly/__init__.py", None])
def test_plotly_js_endpoint_is_404_when_the_bundle_is_unavailable(
    served: Served,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    plotly_file: str | None,
) -> None:
    # a plotly without its bundle, and one whose location cannot be resolved
    location = None if plotly_file is None else str(tmp_path / plotly_file)
    monkeypatch.setattr(plotly, "__file__", location)

    response = _get(f"{served.url}/plotly.js")

    assert response.status == 404
    assert response.content_type == "application/javascript"
    assert response.body == b"// plotly.js not available"


@pytest.mark.parametrize("path", ["/nope", "/api", "/api/figure", "/index.html"])
def test_unknown_path_is_404(served: Served, path: str) -> None:
    response = _get(served.url + path)

    assert response.status == 404
    assert response.content_type == "application/json"
    assert response.json() == {"error": "not found"}


def test_requests_are_logged(
    served: Served,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _get(f"{served.url}/api/structure")
    _get(f"{served.url}/nope")

    out = capsys.readouterr().out
    assert f'  {HOST} "GET /api/structure HTTP/1.1" 200 -' in out
    assert f'  {HOST} "GET /nope HTTP/1.1" 404 -' in out


# ---------------------------------------------------------------------------
# serve(): the paths that do not keep a server running
# ---------------------------------------------------------------------------


def test_serve_save_html_writes_portable_report_and_starts_no_server(  # noqa: PLR0913
    state: dict[str, Any],
    demo_db: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    no_browser: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    def no_server(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("serve(save_html=...) must not start a server")

    monkeypatch.setattr(_server, "_Server", no_server)
    target = tmp_path / "report.html"
    threads_before = set(threading.enumerate())

    _server.serve(
        [demo_db],
        model_name="ICON-test",
        user_name="Jane Doe",
        developer="ClimateEval devs",
        run_info={"Period": "2000-2010"},
        save_html=target,
    )

    html = target.read_text(encoding="utf-8")
    assert "<html" in html
    for text in ("ICON-test", "Jane Doe", "2000-2010", "Tier 2 Demo"):
        assert text in html
    # self-contained: Plotly.js is embedded rather than fetched from the server
    bundled = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    assert len(html) > bundled.stat().st_size
    out = capsys.readouterr().out
    assert "Loaded 1 tier(s): ['Tier 2 Demo']" in out
    assert f"HTML saved to {target}" in out
    assert "Serving at" not in out
    assert [tier["label"] for tier in state["tiers"]] == ["Tier 2 Demo"]
    assert set(threading.enumerate()) == threads_before
    assert no_browser == []


def test_serve_opens_browser_and_stops_on_keyboard_interrupt(
    state: dict[str, Any],
    demo_db: Path,
    builder_calls: Counter[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    servers: list[Any] = []
    opened = threading.Event()
    urls: list[str] = []

    class _InterruptedServer(_REAL_SERVER):  # type: ignore[valid-type,misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            servers.append(self)

        def serve_forever(self, poll_interval: float = 0.5) -> None:  # noqa: ARG002
            raise KeyboardInterrupt

    def fake_open(url: str) -> bool:
        urls.append(url)
        opened.set()
        return True

    monkeypatch.setattr(_server, "_Server", _InterruptedServer)
    monkeypatch.setattr(webbrowser, "open", fake_open)
    threads_before = set(threading.enumerate())

    try:
        _server.serve([demo_db], host=HOST, port=0)  # returns: Ctrl-C is handled

        assert opened.wait(JOIN_TIMEOUT)
    finally:
        for server in servers:
            server.server_close()
        _join_helper_threads()

    assert len(servers) == 1
    assert servers[0].server_address[0] == HOST
    assert urls == [f"http://{HOST}:0"]
    out = capsys.readouterr().out
    assert f"Serving at http://{HOST}:0" in out
    assert "Stopped." in out
    # the background pre-build ran to completion
    assert builder_calls == {"Map": 1, "AnnualCycle": 1, "Histogram": 1}
    assert set(threading.enumerate()) == threads_before
