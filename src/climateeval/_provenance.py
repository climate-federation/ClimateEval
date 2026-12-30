"""Record and verify the provenance of evaluation runs.

:meth:`climateeval.suites.Suite.get_database` writes two tables to the schema
:data:`PROVENANCE_SCHEMA` of its output database: ``runs`` (code version,
environment and configuration of a run) and ``inputs`` (the files it loaded).
:func:`verify_database` compares the recorded inputs with the files on disk.

Recording is best effort: every failure is logged as a warning and never
propagates to the evaluation.

Only light modules are imported here at runtime, so that ``climateeval verify``
starts quickly.
"""

from __future__ import annotations

import functools
import glob
import hashlib
import json
import os
import platform
import subprocess
import uuid
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self, get_args

from loguru import logger

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from types import TracebackType

    import ibis

PROVENANCE_SCHEMA = "climateeval_provenance"
"""Schema of the output database that holds the provenance tables."""

GIT_COMMIT_ENV = "CLIMATEEVAL_GIT_COMMIT"
"""Environment variable giving the commit where there is no git checkout."""

FingerprintMethod = Literal["size-mtime", "sha256"]
InputStatus = Literal["unchanged", "changed", "missing", "unknown"]

_RUNS_COLUMNS = {
    "run_id": "string",
    "start_time": "timestamp(6)",
    "end_time": "timestamp(6)",
    "status": "string",
    "data_id": "string",
    "climateeval_version": "string",
    "git_commit": "string",
    "git_dirty": "boolean",
    "python_version": "string",
    "esmvalcore_version": "string",
    "esmvaltool_version": "string",
    "iris_version": "string",
    "numpy_version": "string",
    "ibis_version": "string",
    "suite_name": "string",
    "suite_sha256": "string",
    "diagnostic_kwargs": "string",
    "variable_kwargs": "string",
}
_INPUTS_COLUMNS = {
    "run_id": "string",
    "diagnostic": "string",
    "data_source_id": "string",
    "variable": "string",
    "path": "string",
    "size": "int64",
    "modification_time": "timestamp(6)",
    "tracking_id": "string",
    "fingerprint": "string",
    "fingerprint_method": "string",
}


# ---------------------------------------------------------------------------
# Code version and environment
# ---------------------------------------------------------------------------


def get_version(distribution: str) -> str | None:
    """Get the version of an installed distribution (None if unavailable)."""
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _run_git(directory: Path, *args: str) -> str:
    """Run a read-only git command in a directory."""
    # Inside a git hook these variables point at the repository being committed
    # to, which is not necessarily the one of this package.
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
    }
    env["GIT_OPTIONAL_LOCKS"] = "0"
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(directory), *args],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env=env,
    ).stdout.strip()


def get_git_state(package_dir: Path | None = None) -> tuple[str | None, bool | None]:
    """Get commit and dirty flag of the ClimateEval code.

    A checkout only counts if the package is its ``src/climateeval``: an
    installed package may well live in an environment inside an unrelated
    repository. Without a checkout the commit is taken from the environment
    variable :data:`GIT_COMMIT_ENV` and the dirty flag is unknown.
    """
    package_dir = (package_dir or Path(__file__).parent).resolve()
    try:
        root = Path(_run_git(package_dir, "rev-parse", "--show-toplevel")).resolve()
        if root / "src" / "climateeval" == package_dir:
            commit = _run_git(root, "rev-parse", "HEAD")
            # Untracked files matter only where they can be imported
            dirty = bool(
                _run_git(root, "status", "--porcelain", "--untracked-files=no")
                or _run_git(root, "status", "--porcelain", "--", str(package_dir)),
            )
            return commit, dirty
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug(f"No git information available: {exc}")
    return os.environ.get(GIT_COMMIT_ENV, "").strip() or None, None


def to_json(obj: Any) -> str:
    """Convert to JSON; objects JSON does not know (e.g. paths) become strings."""
    return json.dumps(obj, default=str, sort_keys=True)


def _utc(timestamp: float | None = None) -> datetime:
    """Get a (by default the current) time as naive UTC, as stored in DuckDB."""
    time = (
        datetime.now(UTC)
        if timestamp is None
        else datetime.fromtimestamp(timestamp, UTC)
    )
    return time.replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------


@functools.cache
def _sha256(path: str, size: int, mtime_ns: int) -> str:  # noqa: ARG001 - cache key
    """Get the SHA256 of a file; cached as long as the file is not modified."""
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _get_fingerprint(path: str, stat: os.stat_result, method: str) -> str:
    """Get the fingerprint of a file."""
    if method == "sha256":
        return _sha256(path, stat.st_size, stat.st_mtime_ns)
    if method == "size-mtime":
        return f"{stat.st_size}-{stat.st_mtime_ns}"
    msg = f"Unknown fingerprint method '{method}'"
    raise ValueError(msg)


def check_fingerprint_method(method: str) -> None:
    """Raise an error if the fingerprint method is not supported."""
    if method not in get_args(FingerprintMethod):
        msg = (
            f"Unknown fingerprint method '{method}', expected one of "
            f"{get_args(FingerprintMethod)}"
        )
        raise ValueError(msg)


@functools.cache
def _get_attributes(
    path: str,
    size: int,  # noqa: ARG001 - cache key
    mtime_ns: int,  # noqa: ARG001 - cache key
) -> tuple[str | None, str | None]:
    """Get the CMOR attributes ``tracking_id`` and ``variable_id`` of a file.

    They are global attributes, but iris moves them to the data variable when it
    saves a cube, e.g. the CMIP6 data downloaded by ClimateEval.
    """
    from netCDF4 import Dataset  # noqa: PLC0415 - keep this module light

    try:
        with Dataset(path) as dataset:
            holders = [dataset, *dataset.variables.values()]
            attributes = [
                next((getattr(h, name) for h in holders if name in h.ncattrs()), None)
                for name in ("tracking_id", "variable_id")
            ]
    except OSError:  # not a NetCDF file
        return None, None
    tracking_id, variable_id = (None if a is None else str(a) for a in attributes)
    return tracking_id, variable_id


def _describe_file(path: str, method: str) -> dict[str, Any]:
    """Get the file columns of the inputs table (only the path if unreadable)."""
    if "://" in path:  # e.g. OPeNDAP
        return {"path": path}
    path = str(Path(path).absolute())
    try:
        stat = Path(path).stat()
        fingerprint = _get_fingerprint(path, stat, method)
        tracking_id, variable_id = _get_attributes(path, stat.st_size, stat.st_mtime_ns)
    except OSError as exc:
        logger.warning(f"Provenance of input file {path} is incomplete: {exc}")
        return {"path": path}
    return {
        "path": path,
        "size": stat.st_size,
        "modification_time": _utc(stat.st_mtime),
        "tracking_id": tracking_id,
        "variable": variable_id,
        "fingerprint": fingerprint,
        "fingerprint_method": method,
    }


def _expand_uri(uri: Path | str) -> list[str]:
    """Expand wildcards the way iris does when it loads files."""
    uri = str(uri)
    if "://" in uri or Path(uri).exists():
        return [uri]
    return sorted(glob.glob(uri)) or [uri]  # noqa: PTH207 - pattern may be absolute


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------

_ACTIVE_RUN: ContextVar[RunRecorder | None] = ContextVar("active_run", default=None)
_DATA_SOURCE: ContextVar[tuple[str | None, str | None]] = ContextVar(
    "data_source",
    default=(None, None),
)


def _never_raise[**P](func: Callable[P, None]) -> Callable[P, None]:
    """Turn exceptions into warnings: provenance must not abort an evaluation."""

    @functools.wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> None:
        try:
            func(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Recording provenance failed: {exc}")

    return wrapper


@_never_raise
def record_inputs(paths: Path | str | Iterable[Path | str]) -> None:
    """Record files that have been loaded (no-op outside of a suite run)."""
    run = _ACTIVE_RUN.get()
    if run is None:
        return
    if isinstance(paths, (str, Path)):
        paths = [paths]
    data_source_id, variable = _DATA_SOURCE.get()
    for path in paths:
        for file in _expand_uri(path):
            run.add_input(file, data_source_id=data_source_id, variable=variable)


@contextmanager
def loading(data_source_id: str | None, variable: str | None) -> Generator[None]:
    """Attribute the files loaded in this context to a data source."""
    token = _DATA_SOURCE.set((data_source_id, variable))
    try:
        yield
    finally:
        _DATA_SOURCE.reset(token)


@contextmanager
def not_recording() -> Generator[None]:
    """Do not record files loaded in this context (e.g. temporary downloads)."""
    token = _ACTIVE_RUN.set(None)
    try:
        yield
    finally:
        _ACTIVE_RUN.reset(token)


class RunRecorder:
    """Record one suite run in an output database (use as context manager).

    The run is written as ``failed`` first and updated once it finished, so a
    killed job does not look like a complete one.
    """

    def __init__(
        self,
        connection: ibis.BaseBackend,
        *,
        data_id: str | None,
        fingerprint: FingerprintMethod = "size-mtime",
        input_files: Iterable[Path | str]
        | Mapping[str, Iterable[Path | str]]
        | None = None,
        get_configuration: Callable[[], dict[str, Any]] = dict,
    ) -> None:
        """Initialize class instance.

        ``get_configuration`` returns the suite columns of the runs table; it
        is a callable so that its failures are handled here, too.
        """
        self.run_id = str(uuid.uuid4())
        self.diagnostic: str | None = None
        self._connection = connection
        self._data_id = data_id
        self._fingerprint = fingerprint
        self._input_files = input_files
        self._get_configuration = get_configuration
        self._pending: dict[tuple[str | None, ...], dict[str, Any]] = {}

    def __enter__(self) -> Self:
        """Start the run."""
        self._write_run()
        self._add_benchmarked_data()
        self.flush()
        self._token = _ACTIVE_RUN.set(self)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Finish the run."""
        _ACTIVE_RUN.reset(self._token)
        self.flush()
        self._finish("completed" if exc_type is None else "failed")

    def add_input(
        self,
        path: str,
        *,
        data_source_id: str | None,
        variable: str | None = None,
    ) -> None:
        """Add an input file; written to the database by :meth:`flush`."""
        key = (self.diagnostic, data_source_id, variable, path)
        if key in self._pending:
            return
        row = _describe_file(path, self._fingerprint)
        row.update(
            run_id=self.run_id,
            diagnostic=self.diagnostic,
            data_source_id=data_source_id,
        )
        if variable is not None:
            row["variable"] = variable
        self._pending[key] = row

    @_never_raise
    def flush(self) -> None:
        """Write the pending input files to the database."""
        rows, self._pending = list(self._pending.values()), {}
        if rows:
            self._insert("inputs", _INPUTS_COLUMNS, rows)

    @_never_raise
    def _add_benchmarked_data(self) -> None:
        """Add the files of the benchmarked data, or one row without a path."""
        files = self._input_files
        if isinstance(files, (str, Path)):
            files = [files]
        elif isinstance(files, Mapping):
            files = [file for group in files.values() for file in group]
        files = list(files or ())
        for file in files:
            self.add_input(str(file), data_source_id=self._data_id)
        if not files:
            self._pending[()] = {
                "run_id": self.run_id,
                "data_source_id": self._data_id,
            }

    @_never_raise
    def _write_run(self) -> None:
        """Write the run to the database."""
        start_time = _utc()
        if PROVENANCE_SCHEMA not in self._connection.list_databases():
            self._connection.create_database(PROVENANCE_SCHEMA)
        try:
            configuration = self._get_configuration()
        except Exception as exc:  # noqa: BLE001 - the rest is still useful
            logger.warning(f"Recording the suite configuration failed: {exc}")
            configuration = {}
        commit, dirty = get_git_state()
        run = {
            "run_id": self.run_id,
            "start_time": start_time,
            "status": "failed",
            "data_id": self._data_id,
            "climateeval_version": get_version("climateeval"),
            "git_commit": commit,
            "git_dirty": dirty,
            "python_version": platform.python_version(),
            "esmvalcore_version": get_version("esmvalcore"),
            "esmvaltool_version": get_version("esmvaltool"),
            "iris_version": get_version("scitools-iris"),
            "numpy_version": get_version("numpy"),
            "ibis_version": get_version("ibis-framework"),
            **configuration,
        }
        self._insert("runs", _RUNS_COLUMNS, [run])

    @_never_raise
    def _finish(self, status: Literal["completed", "failed"]) -> None:
        """Set end time and status of the run."""
        # raw_sql is not part of the generic ibis interface, but available for
        # all SQL backends
        cursor = self._connection.raw_sql(  # type: ignore[attr-defined]
            f"UPDATE {PROVENANCE_SCHEMA}.runs "  # noqa: S608 - no user input
            f"SET status = '{status}', end_time = TIMESTAMP '{_utc()}' "
            f"WHERE run_id = '{self.run_id}'",
        )
        if cursor is not getattr(self._connection, "con", None):
            cursor.close()

    def _insert(
        self,
        table: str,
        columns: dict[str, str],
        rows: list[dict[str, Any]],
    ) -> None:
        """Insert rows into a provenance table, creating it if necessary."""
        import ibis  # noqa: PLC0415 - keep this module light
        import pandas as pd  # noqa: PLC0415 - keep this module light

        schema = ibis.schema(columns)
        if table not in self._connection.list_tables(database=PROVENANCE_SCHEMA):
            self._connection.create_table(
                table,
                schema=schema,
                database=PROVENANCE_SCHEMA,
            )
        # dtype=object keeps missing values as None
        df = pd.DataFrame(
            [[row.get(column) for column in columns] for row in rows],
            columns=list(columns),
            dtype=object,
        )
        self._connection.insert(  # type: ignore[attr-defined]
            table,
            ibis.memtable(df, schema=schema),
            database=PROVENANCE_SCHEMA,
        )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def _check_file(
    path: str | None,
    fingerprint: str | None,
    method: str | None,
) -> InputStatus:
    """Compare a recorded input file with the file on disk."""
    if path is None or "://" in path:
        return "unknown"
    try:
        stat = Path(path).stat()
    except (FileNotFoundError, NotADirectoryError):
        return "missing"
    except OSError as exc:
        logger.warning(f"Cannot check {path}: {exc}")
        return "unknown"
    if (
        fingerprint is None
        or method is None
        or method not in get_args(FingerprintMethod)
    ):
        return "unknown"
    try:
        current = _get_fingerprint(path, stat, method)
    except OSError as exc:
        logger.warning(f"Cannot read {path}: {exc}")
        return "unknown"
    return "unchanged" if current == fingerprint else "changed"


def verify_database(db_path: Path | str) -> dict[str, Any]:
    """Compare the input files recorded in a database with those on disk.

    Parameters
    ----------
    db_path:
        DuckDB file written by :meth:`climateeval.suites.Suite.get_database`.

    Returns
    -------
    :
        ``provenance`` (False if the database does not have any), ``summary``
        (number of inputs per status) and ``inputs``. A file is listed once per
        recorded fingerprint, with all runs, diagnostics, data sources and
        variables that used it.

    """
    import duckdb  # noqa: PLC0415 - keep this module light

    grouped: dict[tuple[Any, ...], dict[str, set[str]]] = {}
    users = ("run_id", "diagnostic", "data_source_id", "variable")
    with duckdb.connect(str(db_path), read_only=True) as connection:
        has_provenance = (
            connection.execute(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = ? AND table_name = 'inputs'",
                [PROVENANCE_SCHEMA],
            ).fetchone()
            is not None
        )
        rows = (
            connection.execute(
                f"SELECT path, fingerprint, fingerprint_method, {', '.join(users)} "  # noqa: S608
                f"FROM {PROVENANCE_SCHEMA}.inputs",
            ).fetchall()
            if has_provenance
            else []
        )
    for path, fingerprint, method, *used_by in rows:
        # Inputs without a path are different for every data source
        key = (path, fingerprint, method, used_by[2] if path is None else None)
        group = grouped.setdefault(key, {user: set() for user in users})
        for user, value in zip(users, used_by, strict=True):
            if value is not None:
                group[user].add(value)

    summary = dict.fromkeys(get_args(InputStatus), 0)
    inputs: list[dict[str, Any]] = []
    for (path, fingerprint, method, _), group in sorted(
        grouped.items(),
        key=lambda item: tuple(str(k or "") for k in item[0]),
    ):
        status = _check_file(path, fingerprint, method)
        summary[status] += 1
        inputs.append(
            {
                "path": path,
                "status": status,
                "fingerprint": fingerprint,
                "fingerprint_method": method,
                **{f"{user}s": sorted(values) for user, values in group.items()},
            },
        )
    return {
        "database": str(db_path),
        "provenance": has_provenance,
        "summary": summary,
        "inputs": inputs,
    }
