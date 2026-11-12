"""Tests for :mod:`climateeval._cli` (argument handling)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar

import pytest

from climateeval import _cli
from climateeval._cli import _infer_model_name, main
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


@pytest.mark.parametrize("command", ["benchmark", "check", "report"])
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

    def get_database(self, cubes: Any, _info: Any, *, database_resource: str) -> None:
        self.runs.append(
            {**self._run, "cubes": cubes, "database_resource": database_resource},
        )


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
