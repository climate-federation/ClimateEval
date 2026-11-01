#!/usr/bin/env python
"""Build one portable ClimateEval HTML report from all .ddb files in a folder.

Usage (in the `climateval` environment):
    python make_report.py ~/ocean_results
    python make_report.py ~/ocean_results --model MPI-ESM1-2-LR --out my_report.html

The report is written into the same folder (default name: report.html).
"""
import argparse
import sys
from pathlib import Path

from climateeval.report import generate_portable_html


def main():
    p = argparse.ArgumentParser(description="Make a ClimateEval HTML report from all .ddb files in a folder.")
    p.add_argument("folder", help="folder containing the .ddb result files")
    p.add_argument("--model", default="MPI-ESM1-2-LR", help="model name to highlight (default: MPI-ESM1-2-LR)")
    p.add_argument("--out", default="report.html", help="output file name, written inside the folder (default: report.html)")
    p.add_argument("--online", action="store_true", help="don't embed JS/CSS (smaller file, needs internet to view)")
    args = p.parse_args()

    folder = Path(args.folder).expanduser().resolve()
    if not folder.is_dir():
        sys.exit(f"Not a folder: {folder}")

    dbs = sorted(folder.glob("*.ddb"))
    if not dbs:
        sys.exit(f"No .ddb files found in {folder}")

    print(f"Found {len(dbs)} .ddb file(s) in {folder}:")
    for d in dbs:
        print(f"  - {d.name}")

    html = generate_portable_html(dbs, offline=not args.online, model_name=args.model)

    out = folder / args.out
    out.write_text(html)
    print(f"\nReport written to {out}  ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"Copy to your laptop with:\n  scp b384036@levante.dkrz.de:{out} .")


if __name__ == "__main__":
    main()
