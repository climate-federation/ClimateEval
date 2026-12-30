"""Test recording and verifying provenance."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import ibis
import iris
import netCDF4
import pytest
from iris.cube import CubeList

import climateeval._provenance as provenance
import climateeval.data._base
import climateeval.data._local_cmor
import climateeval.data._osi450
import climateeval.data._rapid
from climateeval import Variable
from climateeval._cli import main
from climateeval._loader import find_cmor_files, load_cmor_dir
from climateeval._provenance import (
    GIT_COMMIT_ENV,
    PROVENANCE_SCHEMA,
    RunRecorder,
    get_git_state,
    record_inputs,
    verify_database,
)
from climateeval.data import (
    FLUXCOM,
    OSI450NH,
    RAPID,
    WOA,
    DataSource,
    DataSourceInformation,
    ERA5Monthly,
)
from climateeval.data._local_cmor import LocalCMORDataSource
from climateeval.report import generate_portable_html
from climateeval.report._db import read_database, read_run_summary
from climateeval.suites import Suite
from tests import SAMPLE_DATA_ROOT_DIR
from tests.sample_data.create_sample_data_sources import get_simple_2d_cube

if TYPE_CHECKING:
    from collections.abc import Callable

    from iris.cube import Cube

REPO_ROOT = Path(__file__).parents[2]
SUITE_YAML = """\
- name: annual_cycle
  diagnostic: climateeval.diags.simple.AnnualCycle
  variables:
    - id: my_tas
      var_name: tas
      frequency: mon
      reference_data: climateeval.data.ERA5Monthly
"""
INFORMATION = DataSourceInformation(name="Model", category="model")
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """Copy of the reference data that tests may modify."""
    root = tmp_path / "references"
    path = Path("reanalysis_ERA5") / "mon" / "tas"
    shutil.copytree(SAMPLE_DATA_ROOT_DIR / path, root / path)
    return root


@pytest.fixture
def reference_file(data_root: Path) -> Path:
    return data_root / "reanalysis_ERA5" / "mon" / "tas" / "data.nc"


@pytest.fixture
def model_file(tmp_path: Path) -> Path:
    cube = _tas_cube()
    cube.attributes.update(tracking_id="hdl:21.14100/abc", variable_id="tas")
    path = tmp_path / "secret_model_dir" / "tas_Amon_Model_historical.nc"
    path.parent.mkdir()
    iris.save(cube, path)
    return path


@pytest.fixture
def suite(tmp_path: Path, data_root: Path) -> Suite:
    path = tmp_path / "my_suite.yml"
    path.write_text(SUITE_YAML, encoding="utf-8")
    return Suite(
        path,
        diagnostic_kwargs={
            "data_root_dir": data_root,
            "download_missing_data": False,
            "fail_on_missing_data": True,
        },
        variable_kwargs={"timerange": "19700101/19701231"},
    )


@pytest.fixture
def run_suite(suite: Suite, tmp_path: Path) -> Callable[..., Path]:
    """Run the suite and return the path to its database."""

    def run(name: str = "out.ddb", **kwargs: Any) -> Path:
        path = tmp_path / name
        suite.get_database(
            CubeList([_tas_cube()]),
            kwargs.pop("information", INFORMATION),
            database_resource=f"duckdb://{path}",
            **kwargs,
        ).disconnect()
        return path

    return run


@pytest.fixture
def recorded(tmp_path: Path) -> Callable[..., list[dict[str, Any]]]:
    """Record the files loaded by a function."""

    def record(load: Callable[[], Any]) -> list[dict[str, Any]]:
        path = tmp_path / "recorded.ddb"
        connection = ibis.connect(f"duckdb://{path}")
        with RunRecorder(connection, data_id="model") as run:
            run.diagnostic = "diag"
            load()
        connection.disconnect()
        return [r for r in _rows(path, "inputs") if r["diagnostic"] is not None]

    return record


def _tas_cube(var_name: str = "tas") -> Cube:
    return get_simple_2d_cube(
        var_name=var_name,
        standard_name="air_temperature",
        long_name="Near-Surface Air Temperature",
        units="K",
    )


def _save(path: Path, var_name: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    iris.save(_tas_cube(var_name), path)
    return path


def _rows(path: Path, table: str) -> list[dict[str, Any]]:
    with duckdb.connect(str(path), read_only=True) as connection:
        return (
            connection.execute(f"SELECT * FROM {PROVENANCE_SCHEMA}.{table}")  # noqa: S608
            .to_arrow_table()
            .to_pylist()
        )


def _merge(out: Path, *sources: Path) -> None:
    script = REPO_ROOT / "scripts" / "merge_tier_dbs.py"
    spec = importlib.util.spec_from_file_location("merge_tier_dbs", script)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The script replaces the log sinks when it is imported
    source = script.read_text(encoding="utf-8")
    code = source.split("logger.remove()")[0] + source.split("\n)\n", 1)[1]
    exec(compile(code, str(script), "exec"), module.__dict__)  # noqa: S102
    module.merge(out, list(sources))


# ----------------------------------------------------------------------------
# Recording
# ----------------------------------------------------------------------------


def test_run(
    run_suite: Callable[..., Path],
    tmp_path: Path,
    model_file: Path,
    reference_file: Path,
) -> None:
    path = run_suite(input_files=[model_file])

    (run,) = _rows(path, "runs")
    assert run["status"] == "completed"
    assert run["data_id"] == "model_Model"
    assert isinstance(run["start_time"], datetime)
    assert run["start_time"] <= run["end_time"]
    assert run["suite_name"] == "my_suite"
    suite_yaml = (tmp_path / "my_suite.yml").read_bytes()
    assert run["suite_sha256"] == hashlib.sha256(suite_yaml).hexdigest()
    for package in ("python", "esmvalcore", "esmvaltool", "iris", "numpy", "ibis"):
        assert run[f"{package}_version"], package
    diagnostic_kwargs = json.loads(run["diagnostic_kwargs"])["annual_cycle"]
    assert diagnostic_kwargs["data_root_dir"] == str(tmp_path / "references")
    assert diagnostic_kwargs["download_missing_data"] is False
    (variable_kwargs,) = json.loads(run["variable_kwargs"])["annual_cycle"]
    assert variable_kwargs["var_name"] == "tas"
    assert variable_kwargs["timerange"] == "19700101/19701231"

    model, reference = sorted(
        _rows(path, "inputs"),
        key=lambda row: row["diagnostic"] or "",
    )
    stat = model_file.stat()
    assert model["run_id"] == run["run_id"]
    assert model["diagnostic"] is None
    assert model["data_source_id"] == "model_Model"
    assert model["variable"] == "tas"
    assert model["path"] == str(model_file)
    assert model["size"] == stat.st_size
    assert model["tracking_id"] == "hdl:21.14100/abc"
    assert model["fingerprint"] == f"{stat.st_size}-{stat.st_mtime_ns}"
    assert model["fingerprint_method"] == "size-mtime"
    assert reference["run_id"] == run["run_id"]
    assert reference["diagnostic"] == "annual_cycle"
    assert reference["data_source_id"] == "reanalysis_ERA5"
    assert reference["variable"] == "my_tas"
    assert reference["path"] == str(reference_file)
    assert reference["tracking_id"] is None


def test_diagnostic_tables_are_unchanged(run_suite: Callable[..., Path]) -> None:
    with duckdb.connect(str(run_suite()), read_only=True) as connection:
        tables = connection.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'annual_cycle'",
        ).fetchall()
    assert {t for (t,) in tables} == {
        "raw_output",
        "metrics",
        "variables",
        "data_sources",
    }


def test_cubes_without_files_are_unknown(run_suite: Callable[..., Path]) -> None:
    path = run_suite()

    (model,) = [r for r in _rows(path, "inputs") if r["diagnostic"] is None]
    assert model["data_source_id"] == "model_Model"
    assert model["path"] is None
    assert model["fingerprint"] is None
    report = verify_database(path)
    assert report["summary"] == {
        "unchanged": 1,
        "changed": 0,
        "missing": 0,
        "unknown": 1,
    }


def test_input_files_as_mapping(
    run_suite: Callable[..., Path],
    model_file: Path,
) -> None:
    path = run_suite(input_files={"4xco2": [model_file], "picontrol": [model_file]})

    (model,) = [r for r in _rows(path, "inputs") if r["diagnostic"] is None]
    assert model["path"] == str(model_file)


def test_sha256(run_suite: Callable[..., Path], model_file: Path) -> None:
    path = run_suite(input_files=[model_file], fingerprint="sha256")

    (model,) = [r for r in _rows(path, "inputs") if r["diagnostic"] is None]
    assert model["fingerprint_method"] == "sha256"
    expected = hashlib.sha256(model_file.read_bytes()).hexdigest()
    assert model["fingerprint"] == expected
    # Only the content matters
    os.utime(model_file, (0, 0))
    assert verify_database(path)["summary"]["unchanged"] == 2


def test_unknown_fingerprint_method(run_suite: Callable[..., Path]) -> None:
    with pytest.raises(ValueError, match="Unknown fingerprint method 'md5'"):
        run_suite(fingerprint="md5")


def test_append(run_suite: Callable[..., Path]) -> None:
    run_suite()
    path = run_suite(append=True)

    runs = _rows(path, "runs")
    assert [r["status"] for r in runs] == ["completed", "completed"]
    assert len({r["run_id"] for r in runs}) == 2
    assert {r["run_id"] for r in _rows(path, "inputs")} == {r["run_id"] for r in runs}


def test_append_to_database_without_provenance(run_suite: Callable[..., Path]) -> None:
    path = run_suite()
    with duckdb.connect(str(path)) as connection:
        connection.execute(f"DROP SCHEMA {PROVENANCE_SCHEMA} CASCADE")
    assert read_run_summary([path]) == {}
    report = verify_database(path)
    assert not report["provenance"]
    assert report["inputs"] == []

    run_suite(append=True)

    assert len(_rows(path, "runs")) == 1
    assert len(_rows(path, "inputs")) == 2


def test_failed_run(
    run_suite: Callable[..., Path],
    tmp_path: Path,
    reference_file: Path,
) -> None:
    reference_file.unlink()
    with pytest.raises(Exception, match="reanalysis_ERA5"):
        run_suite()

    (run,) = _rows(tmp_path / "out.ddb", "runs")
    assert run["status"] == "failed"
    assert run["end_time"] is not None


def test_killed_run_is_failed(tmp_path: Path) -> None:
    path = tmp_path / "killed.ddb"
    connection = ibis.connect(f"duckdb://{path}")
    RunRecorder(connection, data_id="model").__enter__()
    provenance._ACTIVE_RUN.set(None)
    connection.disconnect()

    (run,) = _rows(path, "runs")
    assert run["status"] == "failed"
    assert run["end_time"] is None


@pytest.mark.parametrize("function", ["_insert", "_finish", "add_input"])
def test_provenance_failure_does_not_abort(
    function: str,
    run_suite: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(*_args: Any, **_kwargs: Any) -> None:
        msg = "provenance is broken"
        raise RuntimeError(msg)

    if function == "_finish":
        fail = provenance._never_raise(fail)
    monkeypatch.setattr(RunRecorder, function, fail)

    assert "annual_cycle" in read_database(run_suite())


def test_broken_suite_configuration(
    suite: Suite,
    run_suite: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(suite, "_get_provenance", lambda: 1 / 0)

    (run,) = _rows(run_suite(), "runs")
    assert run["status"] == "completed"
    assert run["suite_name"] is None


def test_missing_input_file_is_recorded(run_suite: Callable[..., Path]) -> None:
    path = run_suite(input_files=["/does/not/exist.nc"])

    (model,) = [r for r in _rows(path, "inputs") if r["diagnostic"] is None]
    assert model["path"] == "/does/not/exist.nc"
    assert model["size"] is None


def test_reserved_diagnostic_name(tmp_path: Path) -> None:
    path = tmp_path / "suite.yml"
    path.write_text(SUITE_YAML.replace("annual_cycle", PROVENANCE_SCHEMA))
    with pytest.raises(ValueError, match="reserved"):
        Suite(path)._get_diagnostics()


def test_record_inputs_outside_of_run() -> None:
    record_inputs("/does/not/exist.nc")  # no-op


def test_wildcards_and_urls(
    recorded: Callable[..., list[dict[str, Any]]],
    model_file: Path,
) -> None:
    url = "https://example.org/data.nc"
    rows = recorded(lambda: record_inputs([f"{model_file.parent}/*.nc", url]))

    assert [r["path"] for r in rows] == [str(model_file), url]
    assert rows[1]["fingerprint"] is None


def test_global_tracking_id(tmp_path: Path) -> None:
    path = tmp_path / "file.nc"
    with netCDF4.Dataset(path, "w") as dataset:
        dataset.tracking_id = "hdl:21.14100/abc"

    row = provenance._describe_file(str(path), "size-mtime")

    assert row["tracking_id"] == "hdl:21.14100/abc"
    assert row["variable"] is None


# ----------------------------------------------------------------------------
# Git
# ----------------------------------------------------------------------------


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Package directory within a git checkout."""
    package = tmp_path / "checkout" / "src" / "climateeval"
    package.mkdir(parents=True)
    (package / "module.py").touch()
    git = ["git", "-C", str(tmp_path / "checkout"), "-c", "user.name=a"]
    git += ["-c", "user.email=a@example.org", "-c", "core.hooksPath=/dev/null"]
    for command in (["init"], ["add", "."], ["commit", "--no-gpg-sign", "-m", "m"]):
        subprocess.run([*git, *command], check=True, capture_output=True)  # noqa: S603
    return package


def test_git_checkout(checkout: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(GIT_COMMIT_ENV, COMMIT)

    commit, dirty = get_git_state(checkout)
    assert commit is not None
    assert len(commit) == 40
    assert commit != COMMIT  # the checkout wins
    assert dirty is False

    (checkout / "new.py").touch()
    assert get_git_state(checkout) == (commit, True)


def test_no_git_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(GIT_COMMIT_ENV, raising=False)
    assert get_git_state(tmp_path) == (None, None)

    monkeypatch.setenv(GIT_COMMIT_ENV, COMMIT)
    assert get_git_state(tmp_path) == (COMMIT, None)


def test_installed_inside_of_other_checkout(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(GIT_COMMIT_ENV, raising=False)
    installed = checkout.parents[1] / "env" / "site-packages" / "climateeval"
    installed.mkdir(parents=True)
    assert get_git_state(installed) == (None, None)


def test_run_without_git(
    run_suite: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(GIT_COMMIT_ENV, raising=False)

    def no_git(*_args: Any, **_kwargs: Any) -> None:
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", no_git)

    (run,) = _rows(run_suite(), "runs")
    assert run["status"] == "completed"
    assert run["git_commit"] is None
    assert run["git_dirty"] is None


# ----------------------------------------------------------------------------
# Data sources that load their data themselves
# ----------------------------------------------------------------------------


def _variable(var_name: str) -> Variable:
    return Variable(f"my_{var_name}", var_name, "mon")


@pytest.fixture
def _no_preprocessing(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in ("_base", "_esmvaltool_cmorizer", "_local_cmor", "_rapid"):
        monkeypatch.setattr(
            getattr(climateeval.data, module),
            "get_prepared_cube",
            lambda cubes, _variable: cubes[0],
        )


@pytest.mark.usefixtures("_no_preprocessing")
@pytest.mark.parametrize(
    ("data_source", "var_name"),
    [(ERA5Monthly(), "tas"), (OSI450NH(), "siconc"), (WOA(), "thetao")],
)
def test_staged_data_sources(
    data_source: DataSource,
    var_name: str,
    tmp_path: Path,
    recorded: Callable[..., list[dict[str, Any]]],
) -> None:
    path = _save(tmp_path / data_source.id / "mon" / var_name / "data.nc", var_name)

    (row,) = recorded(lambda: data_source.get_cube(tmp_path, _variable(var_name)))

    assert row["path"] == str(path)
    assert row["data_source_id"] == data_source.id
    assert row["variable"] == f"my_{var_name}"
    assert row["diagnostic"] == "diag"


@pytest.mark.usefixtures("_no_preprocessing")
def test_fluxcom_land_fraction(
    tmp_path: Path,
    recorded: Callable[..., list[dict[str, Any]]],
) -> None:
    root = tmp_path / FLUXCOM().id
    gpp = _save(root / "mon" / "gpp" / "gpp.nc", "gpp")
    cube = _tas_cube("sftlf")[0]
    cube.remove_coord("time")
    sftlf = root / "fx" / "sftlf" / "sftlf.nc"
    sftlf.parent.mkdir(parents=True)
    iris.save(cube, sftlf)

    rows = recorded(lambda: FLUXCOM().get_cube(tmp_path, _variable("gpp")))

    assert {(r["variable"], r["path"]) for r in rows} == {
        ("my_gpp", str(gpp)),
        ("sftlf", str(sftlf)),
    }


@pytest.mark.usefixtures("_no_preprocessing")
def test_rapid(
    tmp_path: Path,
    recorded: Callable[..., list[dict[str, Any]]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = _save(tmp_path / "rapid.nc", "amoc")
    monkeypatch.setenv(RAPID._FILE_ENVS["amoc"], str(path))

    (row,) = recorded(lambda: RAPID().get_cube(tmp_path, _variable("amoc")))

    assert row["path"] == str(path)
    assert row["data_source_id"] == RAPID().id


@pytest.mark.usefixtures("_no_preprocessing")
def test_local_cmor(
    model_file: Path,
    recorded: Callable[..., list[dict[str, Any]]],
) -> None:
    source = LocalCMORDataSource(model_file.parent)

    (row,) = recorded(lambda: source.get_cube("unused", _variable("tas")))

    assert row["path"] == str(model_file)
    assert row["data_source_id"] == source.id


def test_temporary_download_files_are_ignored(
    tmp_path: Path,
    recorded: Callable[..., list[dict[str, Any]]],
) -> None:
    raw = _save(tmp_path / "tmp" / "raw.nc", "tas")
    final = tmp_path / "final.nc"

    class Downloading(DataSource):
        _information = DataSourceInformation(name="D", category="C")

        def download(
            self,
            variable: Variable,  # noqa: ARG002
            data_root_dir: Path | str,  # noqa: ARG002
        ) -> list[Path]:
            iris.save(climateeval.data._base.load_cubes(raw), final)
            return [final]

    (row,) = recorded(lambda: Downloading().get_cube(tmp_path, _variable("tas")))

    assert row["path"] == str(final)
    assert row["data_source_id"] == "C_D"


# ----------------------------------------------------------------------------
# Loader and verification
# ----------------------------------------------------------------------------


def test_find_cmor_files(tmp_path: Path) -> None:
    for grid, version in (("gn", "v1"), ("gn", "v2"), ("gr", "v3")):
        for years in ("197001-197012", "199001-199012"):
            name = f"tas_Amon_Model_{years}.nc"
            _save(tmp_path / "tas" / grid / version / name, "tas")

    files = find_cmor_files(tmp_path, timerange="19700101/19711231")

    assert files == [tmp_path / "tas" / "gn" / "v2" / "tas_Amon_Model_197001-197012.nc"]
    cubes = load_cmor_dir(tmp_path, timerange="19700101/19711231")
    assert isinstance(cubes, CubeList)
    assert len(cubes) == 1


def test_verify(
    run_suite: Callable[..., Path],
    model_file: Path,
    reference_file: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = run_suite(input_files=[model_file])

    main(["verify", str(path)])
    assert "2 unchanged, 0 changed, 0 missing, 0 unknown" in capsys.readouterr().out

    with model_file.open("ab") as file:
        file.write(b"changed")
    reference_file.unlink()

    with pytest.raises(SystemExit) as excinfo:
        main(["verify", str(path), "--json"])
    assert excinfo.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["summary"] == {
        "unchanged": 0,
        "changed": 1,
        "missing": 1,
        "unknown": 0,
    }
    statuses = {i["path"]: i["status"] for i in report["inputs"]}
    assert statuses == {str(model_file): "changed", str(reference_file): "missing"}


@pytest.mark.parametrize("change", ["changed", "missing"])
def test_verify_single_problem_fails(
    change: str,
    run_suite: Callable[..., Path],
    model_file: Path,
) -> None:
    path = run_suite(input_files=[model_file])
    if change == "missing":
        model_file.unlink()
    else:
        os.utime(model_file, (0, 0))

    with pytest.raises(SystemExit) as excinfo:
        main(["verify", str(path)])
    assert excinfo.value.code == 1


def test_verify_without_provenance(tmp_path: Path) -> None:
    path = tmp_path / "old.ddb"
    duckdb.connect(str(path)).close()
    main(["verify", str(path)])  # exit status 0


def test_verify_unreadable_database(tmp_path: Path) -> None:
    path = tmp_path / "text.ddb"
    path.write_text("This is not a database. " * 1000)
    for file in (path, tmp_path / "nope.ddb"):
        with pytest.raises(SystemExit) as excinfo:
            main(["verify", str(file)])
        assert excinfo.value.code == 2


# ----------------------------------------------------------------------------
# Merging and report
# ----------------------------------------------------------------------------


def test_merge_keeps_all_runs(run_suite: Callable[..., Path], tmp_path: Path) -> None:
    first = run_suite("a.ddb")
    second = run_suite(
        "b.ddb",
        information=DataSourceInformation(name="Other", category="model"),
    )
    old = run_suite("old.ddb")
    with duckdb.connect(str(old)) as connection:
        connection.execute(f"DROP SCHEMA {PROVENANCE_SCHEMA} CASCADE")

    _merge(tmp_path / "ab.ddb", old, first, second)
    # Merging a run again does not duplicate it
    merged = tmp_path / "merged.ddb"
    _merge(merged, tmp_path / "ab.ddb", first)

    for table in ("runs", "inputs"):
        expected = [*_rows(first, table), *_rows(second, table)]
        actual = _rows(merged, table)
        assert sorted(map(str, actual)) == sorted(map(str, expected))


def test_report(
    run_suite: Callable[..., Path],
    model_file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(provenance, "get_git_state", lambda: (COMMIT, True))
    path = run_suite(input_files=[model_file])

    assert set(read_database(path)) == {"annual_cycle"}
    summary = read_run_summary([path])
    assert "(0123456, modified)" in summary["ClimateEval"]
    assert "UTC, took " in summary["Run"]

    html = generate_portable_html([path], offline=False, run_info={"Suites": "S"})
    assert summary["ClimateEval"] in html
    assert summary["Run"] in html
    assert PROVENANCE_SCHEMA not in html
    assert str(tmp_path) not in html
    assert model_file.name not in html


def test_run_summary_of_several_runs(
    run_suite: Callable[..., Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An environment variable may contain anything, so do not show it
    monkeypatch.setattr(provenance, "get_git_state", lambda: ("/secret/path", None))
    run_suite()
    path = run_suite(append=True)
    with duckdb.connect(str(path)) as connection:
        connection.execute(
            f"UPDATE {PROVENANCE_SCHEMA}.runs "  # noqa: S608
            "SET status = 'failed', end_time = start_time + INTERVAL 65 MINUTE",
        )

    summary = read_run_summary([path])

    assert "secret" not in summary["ClimateEval"]
    assert summary["Run"].startswith("2 runs, first ")
    assert summary["Run"].endswith("took 2 h 10 min, 2 failed")


def test_benchmark_records_model_files(
    suite: Suite,
    model_file: Path,
    data_root: Path,
    tmp_path: Path,
) -> None:
    out = tmp_path / "out"
    main(
        [
            "benchmark",
            str(model_file.parent),
            "--suite",
            str(suite._suite_definition_file),
            "--data-root",
            str(data_root),
            "--timerange",
            "19700101/19701231",
            "--out",
            str(out),
        ],
    )

    (model,) = [
        r for r in _rows(out / "my_suite.ddb", "inputs") if r["diagnostic"] is None
    ]
    assert model["path"] == str(model_file)
    html = (out / "Model_report.html").read_text(encoding="utf-8")
    assert "secret_model_dir" in html  # only the name of the directory
    assert str(tmp_path) not in html
