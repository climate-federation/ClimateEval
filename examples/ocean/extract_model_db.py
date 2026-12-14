#!/usr/bin/env python
"""Copy one model's result database, keeping only the model and its references.

A model's database also holds the extra observational datasets ("other", e.g.
HadISST, NOAA-ERSSTv5). With those, the static maps show one bias panel per
dataset. Without them, each map is the single-row layout
model | reference | model - reference.

Usage (from the repository root)::

    pixi run python examples/ocean/extract_model_db.py \
        <RUN>/CESM2/ocean_2d.ddb <OUT>/data/CESM2.ddb --diagnostics map trend_map

    # then render the figures
    pixi run climateeval report <OUT>/data/CESM2.ddb \
        --static-out <OUT> --static-format png,pdf --dpi 300

What is kept, per diagnostic (a schema in the file):

* ``raw_output``: rows of the benchmarked model and the reference datasets
* ``metrics``: rows of the benchmarked model
* ``data_sources``: datasets that remain in ``raw_output``
* ``variables``: unchanged

The source database is only read, never changed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

KEEP_TYPES = ("to_benchmark", "reference")


def quote(name: str) -> str:
    """Quote an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def extract(source: Path, out_path: Path, diagnostics: list[str] | None) -> None:
    """Write the filtered copy of source to out_path."""
    con = duckdb.connect(str(out_path))
    con.execute(f"ATTACH '{source}' AS src (READ_ONLY)")
    tables = con.execute(
        "SELECT schema_name, table_name FROM duckdb_tables() "
        "WHERE database_name = 'src' ORDER BY 1, 2",
    ).fetchall()
    by_schema: dict[str, set[str]] = {}
    for schema, table in tables:
        by_schema.setdefault(schema, set()).add(table)

    wanted = diagnostics or sorted(by_schema)
    missing = [d for d in wanted if d not in by_schema]
    if missing:
        con.close()
        out_path.unlink(missing_ok=True)
        sys.exit(f"Not in {source}: {', '.join(missing)} (has: {', '.join(sorted(by_schema))})")

    types = ", ".join(f"'{t}'" for t in KEEP_TYPES)
    for schema in wanted:
        s = quote(schema)
        have = by_schema[schema]
        con.execute(f"CREATE SCHEMA {s}")
        if "raw_output" in have:
            con.execute(
                f"CREATE TABLE {s}.raw_output AS SELECT * FROM src.{s}.raw_output "
                f"WHERE data_type IN ({types})",
            )
            kept_ids = f"SELECT DISTINCT data_id FROM {s}.raw_output"
            if "metrics" in have:
                con.execute(
                    f"CREATE TABLE {s}.metrics AS SELECT * FROM src.{s}.metrics "
                    f"WHERE data_id IN (SELECT DISTINCT data_id FROM {s}.raw_output "
                    "WHERE data_type = 'to_benchmark')",
                )
            if "data_sources" in have:
                con.execute(
                    f"CREATE TABLE {s}.data_sources AS SELECT * FROM "
                    f"src.{s}.data_sources WHERE id IN ({kept_ids})",
                )
        if "variables" in have:
            con.execute(f"CREATE TABLE {s}.variables AS SELECT * FROM src.{s}.variables")
        counts = con.execute(
            f"SELECT data_type, data_id, count(*) FROM {s}.raw_output "
            "GROUP BY ALL ORDER BY 1 DESC, 2",
        ).fetchall() if "raw_output" in have else []
        print(f"  {schema}:")
        for dtype, did, n in counts:
            print(f"    {dtype:13s} {did:40s} {n} rows")

    con.execute("DETACH src")
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy a model's result database with only the model and its references.",
    )
    parser.add_argument("source", type=Path, help="the model's .ddb file")
    parser.add_argument("output", type=Path, help="new .ddb file to write")
    parser.add_argument(
        "--diagnostics",
        nargs="+",
        metavar="NAME",
        help="diagnostics to keep (default: all), e.g. map trend_map",
    )
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    out_path = args.output.expanduser().resolve()
    if not source.is_file():
        sys.exit(f"Not found: {source}")
    if out_path.exists():
        sys.exit(f"{out_path} exists; not overwriting.")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"{source} -> {out_path}")
    extract(source, out_path, args.diagnostics)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
