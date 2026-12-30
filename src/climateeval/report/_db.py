"""Database reading and diagnostic-type detection utilities."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import ibis
from loguru import logger

from climateeval._provenance import PROVENANCE_SCHEMA

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    import pandas as pd

# ---------------------------------------------------------------------------
# Database reading
# ---------------------------------------------------------------------------

_SKIP_DBS = {
    "main",
    "memory",
    "information_schema",
    "temp",
    "system",
    PROVENANCE_SCHEMA,
}


def read_database(db_path: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Return {diagnostic_name: {table_name: DataFrame}} from a DuckDB file."""
    conn = ibis.duckdb.connect(db_path, read_only=True)
    result: dict[str, dict[str, pd.DataFrame]] = {}
    for db_name in conn.list_databases():
        if db_name.lower() in _SKIP_DBS:
            continue
        tables: dict[str, pd.DataFrame] = {}
        try:
            for table_name in conn.list_tables(database=db_name):
                tables[table_name] = conn.table(
                    table_name,
                    database=db_name,
                ).to_pandas()
        except Exception:
            continue
        if tables:
            result[db_name] = tables
    return result


def _duration(seconds: float) -> str:
    """Format a duration (e.g. ``1 h 5 min``)."""
    if seconds < 60:  # noqa: PLR2004
        return f"{seconds:.0f} s"
    hours, minutes = divmod(round(seconds / 60), 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def read_run_summary(db_paths: Iterable[Path]) -> dict[str, str]:
    """Return code version, commit and time of the recorded runs for the header.

    Reports may be public: nothing that can contain a path is returned. Empty
    for databases without provenance.
    """
    runs: list[dict[str, Any]] = []
    for db_path in db_paths:
        conn = ibis.duckdb.connect(db_path, read_only=True)
        try:
            if PROVENANCE_SCHEMA in conn.list_databases():
                table = conn.table("runs", database=PROVENANCE_SCHEMA)
                runs.extend(table.to_pyarrow().to_pylist())
        except Exception as exc:  # noqa: BLE001 - the report works without
            logger.warning(f"Failed to read provenance of {db_path}: {exc}")
        finally:
            conn.disconnect()
    if not runs:
        return {}

    versions: set[str] = set()
    for run in runs:
        version = run["climateeval_version"] or "unknown version"
        # The commit may come from an environment variable, so check it
        commit = run["git_commit"] or ""
        if re.fullmatch(r"[0-9a-fA-F]{7,64}", commit):
            version += f" ({commit[:7]}{', modified' if run['git_dirty'] else ''})"
        versions.add(version)

    starts = sorted(run["start_time"] for run in runs)
    time = f"{starts[0]:%Y-%m-%d %H:%M} UTC"
    if len(runs) > 1:
        time = f"{len(runs)} runs, first {time}, last {starts[-1]:%Y-%m-%d %H:%M} UTC"
    seconds = sum(
        (run["end_time"] - run["start_time"]).total_seconds()
        for run in runs
        if run["end_time"] is not None
    )
    time += f", took {_duration(seconds)}"
    n_failed = sum(run["status"] != "completed" for run in runs)
    if n_failed:
        time += f", {n_failed} failed"
    return {"ClimateEval": ", ".join(sorted(versions)), "Run": time}


def get_var_cols(data_df: pd.DataFrame) -> list[str]:
    """Return variable (non-coordinate, non-metadata) column names."""
    skip = {
        "data_id",
        "data_type",
        "latitude",
        "longitude",
        "time",
        "air_pressure",
        "depth",
        "month_number",
        "hour",
    }
    return [c for c in data_df.columns if c not in skip]


def get_density_cols(data_df: pd.DataFrame) -> list[str]:
    """Return density column names."""
    return [c for c in data_df.columns if "density_" in c]


def detect_diag_type(columns: list[str]) -> str:
    cols = set(columns)
    if "latitude" in cols and "longitude" in cols:
        return "Map"
    if "air_pressure" in cols and "latitude" in cols:
        return "ZonalProfile"
    if "time" in cols and "longitude" in cols:
        return "Hovmoller"
    if "time" in cols and "air_pressure" in cols:
        return "QBO"
    if "depth" in cols:
        return "DepthProfile"
    if "latitude" in cols:
        return "ZonalLine"
    if "time" in cols:
        return "TimeSeries"
    if "month_number" in cols:
        return "AnnualCycle"
    if "hour" in cols:
        return "DiurnalCycle"
    for col in cols:
        if "density_" in col:
            return "Histogram"
    coord_columns = {
        "latitude",
        "longitude",
        "time",
        "air_pressure",
        "depth",
        "month_number",
        "hour",
    }
    if not (cols & coord_columns):
        return "Scalar"
    return "Unknown"
