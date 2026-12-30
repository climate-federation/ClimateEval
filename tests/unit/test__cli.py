"""Tests for :mod:`climateeval._cli` (argument handling)."""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import threading
import time
import types
from typing import TYPE_CHECKING, Any, ClassVar

import pytest
from loguru import logger

from climateeval import _cli
from climateeval._cli import _full_user_name, _infer_model_name, main
from tests.unit.test__check import _make_cube, _save, _suite

if TYPE_CHECKING:
    from pathlib import Path


def test_no_command_errors() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 2


def test_help_exits_cleanly() -> None:
    with pytest.raises(SystemExit) as excinfo:
        main(["--help"])
    assert excinfo.value.code == 0


@pytest.mark.parametrize("command", ["benchmark", "check", "report", "verify"])
def test_subcommand_help(command: str) -> None:
    with pytest.raises(SystemExit) as excinfo:
        main([command, "--help"])
    assert excinfo.value.code == 0


def test_benchmark_missing_model_path(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Model path not found"):
        main(["benchmark", str(tmp_path / "nope"), "--name", "X"])


def test_benchmark_empty_model_dir(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No NetCDF data found"):
        main(["benchmark", str(tmp_path), "--name", "X"])


def test_report_missing_database(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Database not found"):
        main(["report", str(tmp_path / "nope.ddb")])


def test_infer_model_name_from_cmor_filename(tmp_path: Path) -> None:
    fname = "tas_Amon_MPI-ESM1-2-LR_historical_r1i1p1f1_gn_199001-200912.nc"
    (tmp_path / fname).touch()
    assert _infer_model_name(tmp_path) == "MPI-ESM1-2-LR"


def test_infer_model_name_from_single_file(tmp_path: Path) -> None:
    path = tmp_path / "pr_Amon_CESM2_historical_r1i1p1f1_gn_199001-200912.nc"
    path.touch()
    assert _infer_model_name(path) == "CESM2"


def test_infer_model_name_non_cmor_returns_none(tmp_path: Path) -> None:
    (tmp_path / "data.nc").touch()
    assert _infer_model_name(tmp_path) is None


def test_check_missing_model_path(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="Model path not found"):
        main(["check", str(tmp_path / "nope")])


def test_check_empty_model_dir(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No NetCDF data found"):
        main(["check", str(tmp_path)])


def _write_check_fixture(tmp_path: Path, var_name: str) -> tuple[str, str]:
    """Save one synthetic cube and a single-variable suite; return CLI args."""
    data = tmp_path / "data"
    _save(_make_cube(var_name), data)
    suite = _suite(tmp_path, [{"id": "tas", "var_name": "tas", "frequency": "mon"}])
    return str(data), str(suite)


def test_check_passing_data(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, suite = _write_check_fixture(tmp_path, "tas")
    main(["check", data, "--suite", suite, "--timerange", "20000101/20011231"])
    out = capsys.readouterr().out
    assert "PASS" in out
    assert "Summary:" in out


def test_check_failing_data_exits_1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, suite = _write_check_fixture(tmp_path, "t2m")
    with pytest.raises(SystemExit) as excinfo:
        main(["check", data, "--suite", suite, "--timerange", "20000101/20011231"])
    assert excinfo.value.code == 1
    assert "FAIL" in capsys.readouterr().out


def test_check_json_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data, suite = _write_check_fixture(tmp_path, "tas")
    main(
        ["check", data, "--suite", suite, "--timerange", "20000101/20011231", "--json"],
    )
    report = json.loads(capsys.readouterr().out)
    assert report["passed"] is True


def test_suites_list(capsys: pytest.CaptureFixture[str]) -> None:
    main(["suites", "list"])
    out = capsys.readouterr().out
    assert "Tier2_atmosphere_monthly" in out
    # The listing now expands each suite into its diagnostics: the diagnostic
    # name, its class and a variable count.
    assert "6 diagnostics" in out
    assert "annual_cycle" in out  # a diagnostic name
    assert "Map" in out  # a diagnostic class
    assert "vars" in out


def test_suites_list_filter(capsys: pytest.CaptureFixture[str]) -> None:
    main(["suites", "list", "Tier3"])
    out = capsys.readouterr().out
    assert "Tier3_dynamics" in out
    assert "Tier2_atmosphere_monthly" not in out


def test_suites_list_no_match(capsys: pytest.CaptureFixture[str]) -> None:
    main(["suites", "list", "does-not-exist"])
    assert "No suites match" in capsys.readouterr().out


def test_bare_suites_defaults_to_list(capsys: pytest.CaptureFixture[str]) -> None:
    main(["suites"])
    assert "Tier1_sanity_checks" in capsys.readouterr().out


def test_report_share_requires_html(tmp_path: Path) -> None:
    db = tmp_path / "results.ddb"
    db.touch()  # exists, so it clears the file-existence check
    with pytest.raises(SystemExit, match="requires --html"):
        main(["report", str(db), "--share"])


def test_spinner_is_noop_without_tty() -> None:
    # Under pytest stderr is not a TTY, so the spinner must be a pass-through
    # that leaves the log sink (and thus level) untouched.
    before = _cli._LOG_SINK_ID
    with _cli._spinner("working"):
        pass
    assert before == _cli._LOG_SINK_ID


# --- Time ranges ------------------------------------------------------------


@pytest.mark.parametrize(
    ("suite", "timerange", "expected"),
    [
        ("Tier2_atmosphere_monthly", None, _cli.DEFAULT_TIMERANGE),
        ("Tier2_land_monthly", None, "19800101/20131231"),
        ("/some/dir/Tier2_land_monthly.yml", None, "19800101/20131231"),
        ("Tier2_land_monthly", "20000101/20011231", "20000101/20011231"),
    ],
)
def test_suite_timerange(suite: str, timerange: str | None, expected: str) -> None:
    assert _cli._suite_timerange(suite, timerange) == expected


def test_land_suite_default_timerange_within_fluxcom_coverage() -> None:
    """FLUXCOM (1980-2013) is dropped as reference outside its coverage."""
    start, end = _cli.SUITE_DEFAULT_TIMERANGES["Tier2_land_monthly"].split("/")
    assert start >= "19800101"
    assert end <= "20131231"


def test_check_suites_with_different_default_timeranges(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="different default time ranges"):
        main(
            [
                "check",
                str(tmp_path),
                "--suite",
                "Tier2_atmosphere_monthly",
                "--suite",
                "Tier2_land_monthly",
            ],
        )


class _RecordingSuite:
    """Record how the benchmark command runs its suites."""

    runs: ClassVar[list[dict[str, Any]]] = []

    def __init__(self, name: str, **kwargs: Any) -> None:
        self._run = {"suite": name, **kwargs}

    def get_database(self, cubes: Any, _info: Any, **kwargs: Any) -> None:
        self.runs.append({**self._run, "cubes": cubes, **kwargs})


def test_benchmark_uses_suite_default_timeranges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import climateeval._loader  # noqa: PLC0415
    import climateeval.report  # noqa: PLC0415
    import climateeval.suites  # noqa: PLC0415

    monkeypatch.setattr(_RecordingSuite, "runs", [])
    monkeypatch.setattr(climateeval.suites, "Suite", _RecordingSuite)
    monkeypatch.setattr(
        climateeval._loader,
        "load_cmor_dir",
        lambda _path, timerange: [f"cubes of {timerange}"],
    )
    monkeypatch.setattr(
        climateeval._loader,
        "find_cmor_files",
        lambda _path, timerange: [f"files of {timerange}"],
    )
    report_calls: list[dict[str, Any]] = []

    def generate_portable_html(_db_paths: Any, **kwargs: Any) -> str:
        report_calls.append(kwargs)
        return "<html></html>"

    monkeypatch.setattr(
        climateeval.report,
        "generate_portable_html",
        generate_portable_html,
    )
    out_dir = tmp_path / "out"

    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(out_dir),
            "--suite",
            "Tier2_atmosphere_monthly",
            "--suite",
            "Tier2_land_monthly",
        ],
    )

    atmosphere, land = _RecordingSuite.runs
    assert atmosphere["variable_kwargs"] == {"timerange": "19790101/20141231"}
    assert atmosphere["cubes"] == ["cubes of 19790101/20141231"]
    assert land["variable_kwargs"] == {"timerange": "19800101/20131231"}
    assert land["cubes"] == ["cubes of 19800101/20131231"]
    # The provenance of a suite lists the files of its own time range
    assert atmosphere["input_files"] == ["files of 19790101/20141231"]
    assert land["input_files"] == ["files of 19800101/20131231"]
    assert land["database_resource"] == f"duckdb://{out_dir}/Tier2_land_monthly.ddb"
    (report_call,) = report_calls
    assert report_call["run_info"]["Time range"] == (
        "19790101/20141231, 19800101/20131231"
    )
    assert (out_dir / "X_report.html").read_text() == "<html></html>"


def test_benchmark_explicit_timerange_applies_to_every_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import climateeval._loader  # noqa: PLC0415
    import climateeval.report  # noqa: PLC0415
    import climateeval.suites  # noqa: PLC0415

    monkeypatch.setattr(_RecordingSuite, "runs", [])
    monkeypatch.setattr(climateeval.suites, "Suite", _RecordingSuite)
    loads: list[str] = []

    def load_cmor_dir(_path: Any, timerange: str) -> list[str]:
        loads.append(timerange)
        return ["cubes"]

    monkeypatch.setattr(climateeval._loader, "load_cmor_dir", load_cmor_dir)
    monkeypatch.setattr(
        climateeval.report,
        "generate_portable_html",
        lambda _db_paths, **_kwargs: "",
    )

    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(tmp_path / "out"),
            "--timerange",
            "20000101/20011231",
            "--suite",
            "Tier2_atmosphere_monthly",
            "--suite",
            "Tier2_land_monthly",
        ],
    )

    assert loads == ["20000101/20011231"]  # the model data is loaded once
    assert [run["variable_kwargs"] for run in _RecordingSuite.runs] == [
        {"timerange": "20000101/20011231"},
    ] * 2


# --- Logging and spinner ------------------------------------------------------


class _FakeTTY(io.StringIO):
    """A stream that claims to be a terminal and keeps what is written."""

    def isatty(self) -> bool:
        return True


def test_log_sink_writes_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    _cli._log_sink("a record\n")
    captured = capsys.readouterr()
    assert captured.err == "a record\n"
    assert captured.out == ""


def test_log_sink_clears_an_active_spinner_line(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = threading.Event()
    active.set()
    monkeypatch.setattr(_cli, "_SPINNER_ACTIVE", active)
    _cli._log_sink("a record\n")
    assert capsys.readouterr().err == "\r\033[Ka record\n"


def test_set_log_level(capsys: pytest.CaptureFixture[str]) -> None:
    before = _cli._LOG_SINK_ID
    try:
        _cli._set_log_level("WARNING")
        assert before != _cli._LOG_SINK_ID
        logger.info("routine message")
        logger.warning("important message")
        err = capsys.readouterr().err
        assert "routine message" not in err
        assert "important message" in err
        assert "WARNING" in err
    finally:
        _cli._set_log_level("INFO")
    logger.info("routine message")
    logger.debug("debug message")
    err = capsys.readouterr().err
    assert "routine message" in err
    assert "debug message" not in err


def test_spinner_animates_on_a_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    stream = _FakeTTY()
    monkeypatch.setattr(sys, "stderr", stream)

    with _cli._spinner("Loading model data"):
        assert _cli._SPINNER_ACTIVE.is_set()
        logger.info("routine message")
        logger.warning("important message")
        deadline = time.monotonic() + 10.0
        while "Loading model data" not in stream.getvalue():
            assert time.monotonic() < deadline, "the spinner never drew a frame"
            time.sleep(0.02)

    written = stream.getvalue()
    # A frame: clear the line, a spinner glyph, the message and the elapsed time
    assert re.search(r"\r\033\[K[⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏] Loading model data \(\d+s\)", written)
    # Routine logs are muted while it spins; warnings come through on a clean line
    assert "routine message" not in written
    assert re.search(r"\r\033\[K[^\r]*important message", written)
    # The spinner line is wiped at the end and logging is back to normal
    assert written.endswith("\r\033[K")
    assert not _cli._SPINNER_ACTIVE.is_set()
    logger.info("routine message")
    assert "routine message" in stream.getvalue()
    assert not stream.getvalue().endswith("\r\033[K")


def test_spinner_restores_logging_when_the_block_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _FakeTTY()
    monkeypatch.setattr(sys, "stderr", stream)

    def fail_while_spinning() -> None:
        with _cli._spinner("working"):
            msg = "boom"
            raise RuntimeError(msg)

    with pytest.raises(RuntimeError, match="boom"):
        fail_while_spinning()

    assert not _cli._SPINNER_ACTIVE.is_set()
    assert stream.getvalue().endswith("\r\033[K")
    logger.info("routine message")
    assert "routine message" in stream.getvalue()


# --- User name ----------------------------------------------------------------


def _fake_pwd(gecos: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        getpwuid=lambda _uid: types.SimpleNamespace(pw_gecos=gecos),
    )


@pytest.mark.parametrize(
    ("gecos", "expected"),
    [
        ("Jane Doe", "Jane Doe"),
        ("Jane Doe,Room 1,555-1234,", "Jane Doe"),
        ("  Jane Doe  ,Room 1", "Jane Doe"),
        ("", "jdoe"),
        (",Room 1", "jdoe"),
    ],
)
def test_full_user_name(
    gecos: str,
    expected: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_cli.getpass, "getuser", lambda: "jdoe")
    monkeypatch.setattr(_cli, "pwd", _fake_pwd(gecos))
    assert _cli._full_user_name() == expected


def test_full_user_name_without_pwd_module(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cli.getpass, "getuser", lambda: "jdoe")
    monkeypatch.setattr(_cli, "pwd", None)
    assert _cli._full_user_name() == "jdoe"


# --- Sharing ------------------------------------------------------------------


@pytest.fixture
def share_calls(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace the Swift upload; record what would have been published."""
    import climateeval._share  # noqa: PLC0415

    calls: list[dict[str, Any]] = []

    def share_file(path: Path, *, container: str, name: str) -> str:
        calls.append({"path": path, "container": container, "name": name})
        return f"https://swift.example/{container}/{name}/index.html"

    monkeypatch.setattr(climateeval._share, "share_file", share_file)
    return calls


def _share_args(**kwargs: Any) -> argparse.Namespace:
    return argparse.Namespace(
        **{"share_name": None, "share_container": None, **kwargs},
    )


@pytest.mark.parametrize(
    ("share_name", "default_name", "expected"),
    [
        (None, "MPI-ESM1-2-LR", "MPI-ESM1-2-LR"),
        (None, "My Model / v1.0", "My_Model_v1.0"),
        ("custom name", "MPI-ESM1-2-LR", "custom_name"),
        # Nothing usable is left of the name: fall back to the HTML file stem
        (None, "///", "the_report"),
        (None, "", "the_report"),
    ],
)
def test_share_report_name(  # noqa: PLR0913
    share_name: str | None,
    default_name: str,
    expected: str,
    tmp_path: Path,
    share_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    html = tmp_path / "the_report.html"
    _cli._share_report(html, _share_args(share_name=share_name), default_name)
    assert share_calls == [{"path": html, "container": "climateeval", "name": expected}]
    # The URL is the only thing on stdout
    assert capsys.readouterr().out == (
        f"https://swift.example/climateeval/{expected}/index.html\n"
    )


def test_share_report_container(
    tmp_path: Path,
    share_calls: list[dict[str, Any]],
) -> None:
    html = tmp_path / "r.html"
    _cli._share_report(html, _share_args(share_container="mine"), "X")
    assert share_calls == [{"path": html, "container": "mine", "name": "X"}]


def test_share_report_failure_names_the_written_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import climateeval._share  # noqa: PLC0415

    def share_file(*_args: Any, **_kwargs: Any) -> str:
        msg = "no credentials"
        raise RuntimeError(msg)

    monkeypatch.setattr(climateeval._share, "share_file", share_file)
    html = tmp_path / "r.html"
    with pytest.raises(SystemExit) as excinfo:
        _cli._share_report(html, _share_args(), "X")
    assert excinfo.value.code == (
        f"Report written to {html} but sharing failed: no credentials"
    )
    assert isinstance(excinfo.value.__cause__, RuntimeError)
    assert capsys.readouterr().out == ""


# --- suites list --------------------------------------------------------------


def test_suites_list_package_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cli.importlib.util, "find_spec", lambda _name: None)
    with pytest.raises(SystemExit, match=r"Could not locate the climateeval\.suites"):
        main(["suites", "list"])


def test_suites_list_formatting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    (tmp_path / "A_single.yml").write_text(
        "- name: map\n"
        "  diagnostic: pkg.mod.Map\n"
        "  variables:\n"
        "    - {id: tas, var_name: tas}\n",
        encoding="utf-8",
    )
    (tmp_path / "B_several.yml").write_text(
        "- name: annual_cycle\n"
        "  diagnostic: pkg.mod.AnnualCycle\n"
        "  variables:\n"
        "    - {id: tas, var_name: tas}\n"
        "    - {var_name: pr}\n"  # no id: counted by var_name
        "- name: ecs\n"
        "  diagnostic: pkg.mod.ECS\n"
        "  additional_diagnostic_kwargs: {}\n"
        "- {}\n",  # neither name nor class
        encoding="utf-8",
    )
    (tmp_path / "C_empty.yml").write_text("", encoding="utf-8")
    (tmp_path / "not_a_suite.txt").write_text("- name: x\n", encoding="utf-8")
    monkeypatch.setattr(
        _cli.importlib.util,
        "find_spec",
        lambda _name: types.SimpleNamespace(
            submodule_search_locations=[str(tmp_path)],
        ),
    )

    main(["suites", "list"])

    assert capsys.readouterr().out.splitlines() == [
        "Shipped suites (use with `climateeval benchmark --suite NAME`):",
        "",
        "  A_single  (1 diagnostic, 1 variable)",
        "    map           Map           1 var",
        "",
        "  B_several  (3 diagnostics, 2 variables)",
        "    annual_cycle  AnnualCycle   2 vars",
        "    ecs           ECS           0 vars",
        "    ?             ?             0 vars",
        "",
        "  C_empty  (0 diagnostics, 0 variables)",
        "",
        "Suite format and contents: docs/suites.md",
    ]


def test_suites_list_filter_is_case_insensitive(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(["suites", "list", "tier2_LAND"])
    out = capsys.readouterr().out
    assert "Tier2_land_monthly  (4 diagnostics, 1 variable)" in out
    assert "Tier2_atmosphere_monthly" not in out
    assert "LandTotalAnnualCycle" in out


# --- benchmark ----------------------------------------------------------------


@pytest.fixture
def benchmark_stubs(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Replace the heavy parts of ``benchmark``; record how they are called."""
    import climateeval._loader  # noqa: PLC0415
    import climateeval.report  # noqa: PLC0415
    import climateeval.suites  # noqa: PLC0415

    stubs = types.SimpleNamespace(html=[], static=[], serve=[], loads=[])
    monkeypatch.setattr(_RecordingSuite, "runs", [])
    monkeypatch.setattr(climateeval.suites, "Suite", _RecordingSuite)

    def load_cmor_dir(path: Path, timerange: str) -> list[str]:
        stubs.loads.append((path, timerange))
        return ["cubes"]

    def generate_portable_html(db_paths: list[Path], **kwargs: Any) -> str:
        stubs.html.append({"db_paths": db_paths, **kwargs})
        return "<html>report</html>"

    def generate_static_plots(
        db_paths: list[Path],
        out_dir: Path,
        **kwargs: Any,
    ) -> None:
        stubs.static.append({"db_paths": db_paths, "out_dir": out_dir, **kwargs})

    def serve(db_paths: list[Path], **kwargs: Any) -> None:
        stubs.serve.append({"db_paths": db_paths, **kwargs})

    monkeypatch.setattr(climateeval._loader, "load_cmor_dir", load_cmor_dir)
    monkeypatch.setattr(
        climateeval.report,
        "generate_portable_html",
        generate_portable_html,
    )
    monkeypatch.setattr(
        climateeval.report,
        "generate_static_plots",
        generate_static_plots,
    )
    monkeypatch.setattr(climateeval.report, "serve", serve)
    monkeypatch.setattr(_cli, "_full_user_name", lambda: "Jane Doe")
    return stubs


def test_benchmark_writes_databases_and_report(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    out_dir = tmp_path / "nested" / "out"
    stale = out_dir / "Tier2_atmosphere_monthly.ddb"
    out_dir.mkdir(parents=True)
    stale.write_text("old results", encoding="utf-8")
    stale_wal = out_dir / "Tier2_atmosphere_monthly.ddb.wal"
    stale_wal.write_text("old log", encoding="utf-8")

    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(out_dir),
            "--institute",
            "MPI-M",
            "--exp",
            "historical",
            "--variant",
            "r1i1p1f1",
        ],
    )

    # The default suite, without downloads, tolerant of missing data
    (run,) = _RecordingSuite.runs
    assert run["suite"] == "Tier2_atmosphere_monthly"
    assert run["diagnostic_kwargs"] == {
        "fail_on_missing_data": False,
        "fail_on_metric_error": False,
        "download_missing_data": False,
    }
    assert run["database_resource"] == f"duckdb://{stale}"
    assert benchmark_stubs.loads == [(tmp_path, "19790101/20141231")]
    # Results of an earlier run are removed rather than appended to
    assert not stale.exists()
    assert not stale_wal.exists()

    (html_call,) = benchmark_stubs.html
    assert html_call == {
        "db_paths": [stale],
        "offline": True,
        "model_name": "X",
        "user_name": "Jane Doe",
        "run_info": {
            # Neither the full path nor the host name
            "Data": tmp_path.name,
            "Time range": "19790101/20141231",
            "Suites": "Tier2_atmosphere_monthly",
        },
    }
    assert (out_dir / "X_report.html").read_text(encoding="utf-8") == (
        "<html>report</html>"
    )
    assert benchmark_stubs.serve == []
    assert benchmark_stubs.static == []


def test_benchmark_passes_provenance_to_the_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    infos: list[Any] = []

    def get_database(self: Any, _cubes: Any, info: Any, **_kwargs: Any) -> None:
        infos.append(info)

    monkeypatch.setattr(_RecordingSuite, "get_database", get_database)
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(tmp_path / "out"),
            "--institute",
            "MPI-M",
            "--exp",
            "historical",
            "--variant",
            "r1i1p1f1",
        ],
    )
    (info,) = infos
    assert info.name == "X"
    assert info.category == "model"
    assert info.institute == "MPI-M"
    assert info.exp == "historical"
    assert info.variant == "r1i1p1f1"


def test_benchmark_infers_name_and_default_out_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "tas_Amon_MPI-ESM1-2-LR_historical_r1i1p1f1_gn_199001-200912.nc").touch()
    monkeypatch.chdir(tmp_path)

    main(["benchmark", str(model)])

    out_dir = tmp_path / "MPI-ESM1-2-LR_benchmark"
    assert (out_dir / "MPI-ESM1-2-LR_report.html").is_file()
    assert benchmark_stubs.html[0]["model_name"] == "MPI-ESM1-2-LR"
    (run,) = _RecordingSuite.runs
    assert run["database_resource"] == (
        "duckdb://MPI-ESM1-2-LR_benchmark/Tier2_atmosphere_monthly.ddb"
    )


def test_benchmark_name_falls_back_to_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    model = tmp_path / "model"
    model.mkdir()
    (model / "data.nc").touch()  # not a CMOR file name
    monkeypatch.chdir(tmp_path)

    main(["benchmark", str(model)])

    assert (tmp_path / "model_benchmark" / "model_report.html").is_file()
    assert benchmark_stubs.html[0]["model_name"] == "model"


def test_benchmark_data_root_and_download(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    data_root = tmp_path / "references"
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(tmp_path / "out"),
            "--data-root",
            str(data_root),
            "--download",
        ],
    )
    (run,) = _RecordingSuite.runs
    assert run["diagnostic_kwargs"] == {
        "fail_on_missing_data": False,
        "fail_on_metric_error": False,
        "download_missing_data": True,
        "data_root_dir": data_root,
    }


def test_benchmark_custom_suite_file(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    suite_file = tmp_path / "my_suite.yml"
    out_dir = tmp_path / "out"
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(out_dir),
            "--suite",
            str(suite_file),
        ],
    )
    (run,) = _RecordingSuite.runs
    # The database and the report are named after the suite file's stem
    assert run["suite"] == str(suite_file)
    assert run["database_resource"] == f"duckdb://{out_dir / 'my_suite.ddb'}"
    assert benchmark_stubs.html[0]["run_info"]["Suites"] == "my_suite"


def test_benchmark_serve(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    out_dir = tmp_path / "out"
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(out_dir),
            "--serve",
            "--port",
            "9999",
        ],
    )
    (serve_call,) = benchmark_stubs.serve
    assert serve_call["db_paths"] == [out_dir / "Tier2_atmosphere_monthly.ddb"]
    assert serve_call["model_name"] == "X"
    assert serve_call["user_name"] == "Jane Doe"
    assert serve_call["port"] == 9999
    assert serve_call["run_info"]["Suites"] == "Tier2_atmosphere_monthly"
    # Serving replaces the HTML export
    assert benchmark_stubs.html == []
    assert not (out_dir / "X_report.html").exists()


def test_benchmark_serve_ignores_share(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
    share_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "X",
            "--out",
            str(tmp_path / "out"),
            "--serve",
            "--share",
        ],
    )
    assert len(benchmark_stubs.serve) == 1
    assert share_calls == []
    assert "--share is ignored with --serve" in capsys.readouterr().err


def test_benchmark_share(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
    share_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "out"
    main(
        [
            "benchmark",
            str(tmp_path),
            "--name",
            "My Model",
            "--out",
            str(out_dir),
            "--share",
            "--share-container",
            "bucket",
        ],
    )
    html = out_dir / "My Model_report.html"
    assert html.is_file()
    assert share_calls == [{"path": html, "container": "bucket", "name": "My_Model"}]
    assert capsys.readouterr().out == (
        "https://swift.example/bucket/My_Model/index.html\n"
    )


def test_benchmark_static(
    tmp_path: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    out_dir = tmp_path / "out"
    main(["benchmark", str(tmp_path), "--name", "X", "--out", str(out_dir), "--static"])
    assert benchmark_stubs.static == [
        {
            "db_paths": [out_dir / "Tier2_atmosphere_monthly.ddb"],
            "out_dir": out_dir / "static_figures",
        },
    ]
    # In addition to, not instead of, the HTML report
    assert (out_dir / "X_report.html").is_file()


def test_benchmark_no_data_for_any_timerange(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    import climateeval._loader  # noqa: PLC0415

    monkeypatch.setattr(climateeval._loader, "load_cmor_dir", lambda _p, timerange: [])  # noqa: ARG005
    out_dir = tmp_path / "out"
    with pytest.raises(SystemExit, match=f"No NetCDF data found in {tmp_path}"):
        main(["benchmark", str(tmp_path), "--name", "X", "--out", str(out_dir)])
    assert _RecordingSuite.runs == []
    assert benchmark_stubs.html == []
    assert not out_dir.exists()


# --- report -------------------------------------------------------------------


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """Create an (empty) file standing in for a result database."""
    path = tmp_path / "results.ddb"
    path.touch()
    return path


def test_report_serves_by_default(
    database: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    main(["report", str(database)])
    assert benchmark_stubs.serve == [
        {
            "db_paths": [database.resolve()],
            "model_name": "",
            "user_name": "Jane Doe",
            "port": 8765,
            "open_browser": True,
        },
    ]
    assert benchmark_stubs.html == []
    assert benchmark_stubs.static == []


def test_report_serve_options(
    tmp_path: Path,
    database: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    second = tmp_path / "second.ddb"
    second.touch()
    monkeypatch.chdir(tmp_path)
    main(
        [
            "report",
            "results.ddb",  # relative paths are resolved
            str(second),
            "--model",
            "X",
            "--port",
            "9000",
            "--no-browser",
        ],
    )
    (serve_call,) = benchmark_stubs.serve
    assert serve_call["db_paths"] == [database.resolve(), second.resolve()]
    assert serve_call["model_name"] == "X"
    assert serve_call["port"] == 9000
    assert serve_call["open_browser"] is False


def test_report_html(
    tmp_path: Path,
    database: Path,
    benchmark_stubs: types.SimpleNamespace,
    share_calls: list[dict[str, Any]],
) -> None:
    html = tmp_path / "report.html"
    main(["report", str(database), "--model", "X", "--html", str(html)])
    assert html.read_text(encoding="utf-8") == "<html>report</html>"
    assert benchmark_stubs.html == [
        {
            "db_paths": [database.resolve()],
            "offline": True,
            "model_name": "X",
            "user_name": "Jane Doe",
        },
    ]
    # Exporting replaces serving, and nothing is published unasked
    assert benchmark_stubs.serve == []
    assert share_calls == []


@pytest.mark.parametrize(
    ("model_args", "expected_name"),
    [(["--model", "My Model"], "My_Model"), ([], "report")],
)
def test_report_html_share(  # noqa: PLR0913
    model_args: list[str],
    expected_name: str,
    tmp_path: Path,
    database: Path,
    benchmark_stubs: types.SimpleNamespace,
    share_calls: list[dict[str, Any]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    html = tmp_path / "report.html"
    main(["report", str(database), *model_args, "--html", str(html), "--share"])
    assert html.is_file()
    assert share_calls == [
        {"path": html, "container": "climateeval", "name": expected_name},
    ]
    assert expected_name in capsys.readouterr().out
    assert benchmark_stubs.serve == []


def test_report_share_name_overrides_model(
    tmp_path: Path,
    database: Path,
    benchmark_stubs: types.SimpleNamespace,
    share_calls: list[dict[str, Any]],
) -> None:
    html = tmp_path / "report.html"
    main(
        [
            "report",
            str(database),
            "--model",
            "X",
            "--html",
            str(html),
            "--share",
            "--share-name",
            "run-42",
        ],
    )
    assert [call["name"] for call in share_calls] == ["run-42"]


def test_report_static(
    tmp_path: Path,
    database: Path,
    monkeypatch: pytest.MonkeyPatch,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    monkeypatch.chdir(tmp_path)
    main(
        [
            "report",
            str(database),
            "--static-out",
            "figures",
            "--static-format",
            "png, pdf,,",
            "--dpi",
            "150",
        ],
    )
    assert benchmark_stubs.static == [
        {
            "db_paths": [database.resolve()],
            "out_dir": (tmp_path / "figures").resolve(),
            "formats": ["png", "pdf"],
            "dpi": 150,
        },
    ]
    assert benchmark_stubs.serve == []
    assert benchmark_stubs.html == []


def test_report_static_defaults(
    tmp_path: Path,
    database: Path,
    benchmark_stubs: types.SimpleNamespace,
) -> None:
    # Static figures take precedence over --html
    html = tmp_path / "report.html"
    main(
        [
            "report",
            str(database),
            "--static-out",
            str(tmp_path / "figures"),
            "--html",
            str(html),
        ],
    )
    (static_call,) = benchmark_stubs.static
    assert static_call["formats"] == ["png"]
    assert static_call["dpi"] == 300
    assert not html.exists()


def test_report_missing_database_among_several(tmp_path: Path, database: Path) -> None:
    missing = tmp_path / "nope.ddb"
    with pytest.raises(SystemExit, match=f"Database not found: {missing}"):
        main(["report", str(database), str(missing)])


def test_full_user_name_of_unknown_user(monkeypatch: pytest.MonkeyPatch) -> None:
    """Containers can run with a user ID that has no name."""
    for name in ("LOGNAME", "USER", "LNAME", "USERNAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("os.getuid", lambda: 2**31 - 2)

    assert _full_user_name() == ""
