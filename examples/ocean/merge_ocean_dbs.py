#!/usr/bin/env python
"""Merge the per-model result databases of one run into a single database.

Each model's run writes its own ``<run folder>/<MODEL>/ocean_2d.ddb``. A report
built from those files keeps only one model in the leaderboard (the files
share a name) and shows each model in a separate section. This script combines
them into ``<run folder>/merged/ocean_2d.ddb`` so that every model is scored
and plotted together.

Usage (from the repository root)::

    pixi run python examples/ocean/merge_ocean_dbs.py <run folder>
    pixi run python examples/ocean/merge_ocean_dbs.py <run folder> --overwrite

    # then build the report from the merged file
    pixi run climateeval report <run folder>/merged/ocean_2d.ddb \
        --html <run folder>/compare_ocean_2d.html --no-browser

How tables are merged (every diagnostic is a schema in the file):

* ``raw_output`` and ``metrics``: all rows of all models. Rows that are
  identical in several files (the reference / other observational datasets,
  which every model's file contains) are kept once.
* ``data_sources`` and ``variables``: one row per ``id``.

The model databases are only read, never changed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

DB_NAME = "ocean_2d.ddb"
MERGED_DIR = "merged"
# Tables that describe datasets / variables: keep one row per id.
ONE_ROW_PER_ID = {"data_sources", "variables"}


def find_model_dbs(run_dir: Path) -> list[Path]:
    """Return <run_dir>/<MODEL>/ocean_2d.ddb for every model folder."""
    return sorted(
        p for p in run_dir.glob(f"*/{DB_NAME}") if p.parent.name != MERGED_DIR
    )


def quote(name: str) -> str:
    """Quote an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def merge(db_paths: list[Path], out_path: Path) -> None:
    """Merge the tables of all databases into out_path."""
    con = duckdb.connect(str(out_path))
    aliases = []
    for i, path in enumerate(db_paths):
        alias = f"model{i}"
        con.execute(f"ATTACH '{path}' AS {alias} (READ_ONLY)")
        aliases.append(alias)

    # (schema, table) -> databases that contain it
    sources: dict[tuple[str, str], list[str]] = {}
    for alias in aliases:
        rows = con.execute(
            "SELECT schema_name, table_name FROM duckdb_tables() "
            "WHERE database_name = ? ORDER BY 1, 2",
            [alias],
        ).fetchall()
        for schema, table in rows:
            sources.setdefault((schema, table), []).append(alias)

    for (schema, table), in_dbs in sorted(sources.items()):
        # BY NAME: columns are matched by name; a column that a model's file
        # lacks is filled with NULL.
        union = " UNION ALL BY NAME ".join(
            f"SELECT * FROM {a}.{quote(schema)}.{quote(table)}" for a in in_dbs
        )
        if table in ONE_ROW_PER_ID:
            select = f"SELECT DISTINCT ON (id) * FROM ({union}) ORDER BY id"
        else:
            select = f"SELECT DISTINCT * FROM ({union})"
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {quote(schema)}")
        con.execute(f"CREATE TABLE {quote(schema)}.{quote(table)} AS {select}")
        n = con.execute(
            f"SELECT count(*) FROM {quote(schema)}.{quote(table)}"
        ).fetchone()[0]
        print(f"  {schema}.{table}: {n} rows from {len(in_dbs)} model file(s)")

    for alias in aliases:
        con.execute(f"DETACH {alias}")
    con.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Merge <run folder>/<MODEL>/{DB_NAME} into "
        f"<run folder>/{MERGED_DIR}/{DB_NAME}.",
    )
    parser.add_argument("run_dir", type=Path, help="run folder with one subfolder per model")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing merged database",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    db_paths = find_model_dbs(run_dir)
    if not db_paths:
        sys.exit(f"No */{DB_NAME} found in {run_dir}")

    out_path = run_dir / MERGED_DIR / DB_NAME
    if out_path.exists():
        if not args.overwrite:
            sys.exit(f"{out_path} exists; pass --overwrite to replace it.")
        out_path.unlink()
        Path(f"{out_path}.wal").unlink(missing_ok=True)
    out_path.parent.mkdir(exist_ok=True)

    print(f"Merging {len(db_paths)} model database(s):")
    for p in db_paths:
        print(f"  - {p.parent.name}")
    merge(db_paths, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
