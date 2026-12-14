"""Run the ClimateEval ocean diagnostics on the legoESM OMIP run (years 6-15).

Adapted from ``run_ocean_diagnostics.py`` (CMIP6 / MPI-ESM1-2-LR). The model
output is a single non-CMOR file, loaded and converted by ``legoesm_loader.py``
(keep it in the same directory as this script). Set the file path, the year
mapping and the calendar there.

Only the 3-D (depth profiles, ocean heat content) and 2-D (SST, SSS, SSH,
mixed-layer depth) suites are run: legoESM does not write sea ice, ``uo`` or
the overturning / heat-transport fields needed by the other suites. Mixed-layer
depth (no ``mlotst``) and ocean heat content (needs the ``phcint`` derivation)
are expected to log warnings instead of results.

Usage::

    export CLIMATEEVAL_DATA_ROOT=~/climateeval_input
    export CLIMATEEVAL_RESULTS_DIR=~/legoesm_ocean_results
    python test_OMIP_run_ocean_diagnostics.py
"""

from __future__ import annotations

import os
from pathlib import Path

from iris.cube import CubeList

from climateeval.data import DataSourceInformation
from climateeval.suites import Suite
from legoesm_loader import LEGOESM_FILE, load_legoesm

# ---------------------------------------------------------------------------
# Paths (override via environment variables, see README.md)
# ---------------------------------------------------------------------------
# Directory where the observational references were staged (stage_obs_refs.sh).
DATA_ROOT = os.environ.get("CLIMATEEVAL_DATA_ROOT", "./climateeval_input")
# Where to write the result databases and the report.
RESULTS_DIR = Path(os.environ.get("CLIMATEEVAL_RESULTS_DIR", "./results"))
# Local copies of the shipped suites with WOA as the salinity reference
# (see the "LOCAL CHANGE" entries in these files); same as the OMIP-2 runs.
SUITES_DIR = Path(__file__).resolve().parent / "suites"

# ORAS5 (SSS, SSH, mixed-layer depth, 3-D salinity) lives outside the staged
# tree; these are the shared Levante copies.
os.environ.setdefault(
    "CLIMATEEVAL_ORAS5_RAW_DIR",
    "/work/bd1083/b382555/extraobsraw/Tier2/ORAS5/data",
)
os.environ.setdefault(
    "CLIMATEEVAL_ORAS5_GRID_DIR",
    "/work/bd1083/b382555/extraobsraw/Tier2/ORAS5/grids",
)

# ---------------------------------------------------------------------------
# MODEL
# ---------------------------------------------------------------------------
MODEL_INFO = DataSourceInformation(
    name="legoESM",
    category="model",
    institute="Eyring-Lab",
    exp="omip",
    variant="y6-15",
)

# ---------------------------------------------------------------------------
# The runs (suite, [(variable, MIP table)], timerange, output database).
# TIMERANGE must lie inside the relabelled model years: with
# FIRST_MODEL_YEAR = 1990 in legoesm_loader.py, years 6-15 are 1995-2004.
# The variable list is informational only (the loader provides all fields).
# ---------------------------------------------------------------------------
TIMERANGE = "19950101/20041231"

RUNS = (
    (
        str(SUITES_DIR / "Tier2_ocean_3d_woa.yml"),
        (("so", "Omon"), ("thetao", "Omon")),
        TIMERANGE,
        "ocean_3d.ddb",
    ),
    (
        str(SUITES_DIR / "Tier2_ocean_2d_woa.yml"),
        # 3-D `so` gives the surface salinity compared with WOA (map, zonal
        # mean); 2-D `sos` is only used for the salinity trend map (ORAS5).
        (("zos", "Omon"), ("tos", "Omon"), ("so", "Omon"), ("sos", "Omon")),
        TIMERANGE,
        "ocean_2d.ddb",
    ),
)


def run(
    cubes: CubeList,
    suite_name: str,
    variables: tuple,  # noqa: ARG001  (kept so RUNS keeps its shape)
    timerange: str,
    db: str,
) -> Path:
    """Run one suite on the already-loaded cubes and write its database."""
    db_path = RESULTS_DIR / db
    if db_path.is_file():
        db_path.unlink()
    Suite(
        suite_name,
        diagnostic_kwargs={
            "fail_on_missing_data": False,
            "download_missing_data": False,
            "data_root_dir": DATA_ROOT,
        },
        variable_kwargs={"timerange": timerange},
    ).get_database(cubes, MODEL_INFO, database_resource=f"duckdb://{db_path}")
    print(f"WROTE {db_path}")
    return db_path


def build_report(db_paths: list[Path]) -> None:
    """Build the HTML report if the (optional) report module is available."""
    try:
        from climateeval.report import generate_portable_html  # noqa: PLC0415
    except ImportError:
        print(
            "climateeval.report is not installed; skipping the HTML report. "
            f"Result databases are in {RESULTS_DIR}.",
        )
        return
    html = generate_portable_html(db_paths, offline=True, model_name=MODEL_INFO.name)
    report = RESULTS_DIR / "report.html"
    report.write_text(html)
    print(f"WROTE {report}  (open in a browser)")


def main() -> None:
    """Load legoESM once, run every suite and build the HTML report."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cubes = load_legoesm(LEGOESM_FILE)
    print(cubes)  # quick sanity check: thetao, so, tos, sos, zos
    db_paths = [run(cubes, *spec) for spec in RUNS]
    build_report(db_paths)


if __name__ == "__main__":
    main()