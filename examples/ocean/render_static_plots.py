#!/usr/bin/env python
"""Render ClimateEval static figures (PNG/PDF), with cmocean colour maps.

Same as ``climateeval report <db> --static-out DIR``, but first registers the
cmocean colour maps (thermal, haline, balance, curl, ...) in matplotlib under
their plain names. The report style uses these names for ocean variables;
Plotly knows them, matplotlib does not, so the plain CLI fails with
"'haline' is not a valid value for cmap".

Usage (from the repository root)::

    pixi run python examples/ocean/render_static_plots.py <db> [<db> ...] \
        --out DIR --format png,pdf --dpi 300 [--bias-range 2.4]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cmocean
import matplotlib as mpl

from climateeval.report import generate_static_plots


def register_cmocean() -> None:
    """Make every cmocean map (and its _r version) available by its plain name."""
    for name, cmap in cmocean.cm.cmap_d.items():
        if name not in mpl.colormaps:
            mpl.colormaps.register(cmap, name=name)


def fix_bias_range(limit: float) -> None:
    """Use -limit..limit for every bias colour scale in this run.

    The static figures choose bias levels from the data (2nd/98th percentile)
    by calling ``_map_levels(-x, x)``; this replaces x with ``limit`` so that
    several figures share one colour bar. Level steps follow from the range
    (e.g. 2.4 gives -2.4, -2.0, ..., 2.4). Non-bias colour scales are unchanged.
    """
    import climateeval.report._static_figures as static_figures  # noqa: PLC0415

    original = static_figures._map_levels  # noqa: SLF001

    def levels(vmin: float, vmax: float):  # noqa: ANN202
        if vmin < 0 and vmin == -vmax:  # symmetric range = a bias panel
            return original(-limit, limit)
        return original(vmin, vmax)

    static_figures._map_levels = levels  # noqa: SLF001


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("db", type=Path, nargs="+", help="DuckDB .ddb file(s)")
    parser.add_argument("--out", type=Path, required=True, help="output folder")
    parser.add_argument("--format", default="png", help="e.g. png,pdf (default: png)")
    parser.add_argument("--dpi", type=int, default=300, help="default: 300")
    parser.add_argument(
        "--bias-range",
        type=float,
        metavar="X",
        help="fix every bias colour bar to -X..X (default: from the data); "
        "applies to all bias maps of this call",
    )
    args = parser.parse_args()

    register_cmocean()
    if args.bias_range:
        fix_bias_range(args.bias_range)
    written = generate_static_plots(
        [p.resolve() for p in args.db],
        args.out.resolve(),
        formats=[f.strip() for f in args.format.split(",") if f.strip()],
        dpi=args.dpi,
    )
    print(f"Wrote {len(written)} file(s) to {args.out}")


if __name__ == "__main__":
    main()
