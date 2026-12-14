"""Run the ClimateEval ocean diagnostics on several CMIP6 OMIP-2 models (Levante).

Each model gets its own folder with one DuckDB file per suite and its own
HTML report:

    results/<MODEL>/ocean_3d.ddb, ocean_acc.ddb, ocean_amoc.ddb, ocean_2d.ddb
    results/<MODEL>/report.html

Usage
-----
    python run_ocean_omip2_models.py --check                 # what is available?
    python run_ocean_omip2_models.py --model CESM2           # one model only
    python run_ocean_omip2_models.py                         # all models
    python run_ocean_omip2_models.py --overwrite             # recompute existing

Suites whose variables are only partly available are run with what exists;
suites without any data for a model are skipped. Existing databases are
skipped unless --overwrite is given, so an interrupted run can be resumed.

Environment variables
---------------------
    CLIMATEEVAL_DATA_ROOT    staged observational references
    CLIMATEEVAL_RESULTS_DIR  output folder (default ./results)
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import iris
from cf_units import Unit
from iris.util import equalise_attributes, unify_time_units
from loguru import logger

from climateeval.data import DataSourceInformation
from climateeval.suites import Suite

logger.remove()
logger.add(sys.stderr, level="INFO")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
OMIP_ROOT = Path("/pool/data/CMIP6/data/OMIP")
DATA_ROOT = os.environ.get("CLIMATEEVAL_DATA_ROOT", "./climateeval_input")
RESULTS_DIR = Path(os.environ.get("CLIMATEEVAL_RESULTS_DIR", "./results"))
# Local copies of the shipped suites with WOA as the salinity reference
# (see the "LOCAL CHANGE" entries in these files).
SUITES_DIR = Path(__file__).resolve().parent / "suites"

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Model:
    info: DataSourceInformation
    directory: str
    grid: str | None = None  # None = auto-detect (prefers "gn")
    version: str | None = None  # None = latest version folder
    # model year minus calendar year, for runs that use their own year numbers
    # (e.g. OMIP-2 forcing cycles). 0 = file names already use calendar years.
    year_offset: int = 0


def omip2(
    institute: str, name: str, variant: str = "r1i1p1f1", year_offset: int = 0
) -> Model:
    return Model(
        info=DataSourceInformation(
            name=name,
            category="CMIP6",
            institute=institute,
            exp="omip2",
            variant=variant,
            references=(
                f"https://www.wdc-climate.de/ui/cmip6?input=CMIP6.OMIP.{institute}.{name}",
            ),
        ),
        directory=str(OMIP_ROOT / institute / name / "omip2" / variant),
        year_offset=year_offset,
    )


MODELS = [
    # omip2("CAS", "FGOALS-f3-L"),  # only zos available -> no suite is useful
    omip2("CMCC", "CMCC-CM2-HR4"),
    omip2("CMCC", "CMCC-CM2-SR5"),
    omip2("MIROC", "MIROC6"),
    # CESM2 files hold six 61-year forcing cycles in model years 0001-0366.
    # The last cycle (0306-0366) is 1958-2018, so model year = calendar year - 1652.
    omip2("NCAR", "CESM2", year_offset=-1652),
    omip2("NCC", "NorESM2-LM"),
]

# (suite name or YAML path, ((variable, table), ...), time range, database file name)
RUNS = [
    (
        str(SUITES_DIR / "Tier2_ocean_3d_woa.yml"),
        (("thetao", "Omon"), ("so", "Omon")),
        "19790101/19891231",
        "ocean_3d.ddb",
    ),
    (
        str(SUITES_DIR / "Tier2_ocean_2d_woa.yml"),
        # 3-D `so` gives the surface salinity compared with WOA (map, zonal
        # mean); 2-D `sos` is only used for the salinity trend map (ORAS5).
        # `zos` (sea surface height) is used for the SSH gradient (ORAS5).
        (("tos", "Omon"), ("so", "Omon"), ("sos", "Omon"), ("zos", "Omon")),
        "19850101/19901231",
        "ocean_2d.ddb",
    ),
]

# ---------------------------------------------------------------------------
# File lookup
# ---------------------------------------------------------------------------


def _shift_timerange(timerange: str, offset: int) -> str:
    """Shift a calendar-year time range into the model's own year numbers."""
    if offset == 0:
        return timerange
    start, end = timerange.split("/")
    return (
        f"{int(start[:4]) + offset:04d}{start[4:]}/"
        f"{int(end[:4]) + offset:04d}{end[4:]}"
    )


_ORIGIN = re.compile(r"^(\w+) since (-?\d+)-(\d+)-(\d+)(.*)$")


def _to_calendar_years(cubes, offset: int) -> None:
    """Relabel model-year time axes (e.g. 0306-0366) as calendar years, in place.

    Only the time units' reference date is changed, so the values are untouched.
    """
    if offset == 0:
        return
    for cube in cubes:
        for coord in cube.coords(axis="T"):
            unit = coord.units
            match = _ORIGIN.match(str(unit.origin))
            if match is None:
                raise ValueError(f"Cannot parse time units '{unit.origin}'")
            step, year, month, day, rest = match.groups()
            new_origin = f"{step} since {int(year) - offset:04d}-{month}-{day}{rest}"
            coord.units = Unit(new_origin, calendar=unit.calendar)


def _overlaps(filename: str, timerange: str) -> bool:
    """True if the year range in a CMIP6 file name overlaps `timerange`.

    File names end in ``_<start>-<end>.nc``; only the years are compared.
    Files whose date token cannot be parsed are kept.
    """
    t_start, t_end = (int(s[:4]) for s in timerange.split("/"))
    token = Path(filename).stem.rsplit("_", 1)[-1]
    if "-" not in token:
        return True
    try:
        f_start, f_end = (int(s[:4]) for s in token.split("-", 1))
    except ValueError:
        return True
    return f_end >= t_start and f_start <= t_end


def model_files(model: Model, var: str, mip: str, timerange: str) -> list[str]:
    """Files of one variable that overlap the time range."""
    var_dir = Path(model.directory) / mip / var
    if not var_dir.is_dir():
        raise FileNotFoundError(f"{model.info.name}: '{var}' not available in {mip}")

    if model.grid:
        grid = model.grid
    elif (var_dir / "gn").is_dir():
        grid = "gn"
    else:
        grid = sorted(p.name for p in var_dir.iterdir() if p.is_dir())[0]
    grid_dir = var_dir / grid

    version = model.version or sorted(
        p.name for p in grid_dir.iterdir() if p.is_dir()
    )[-1]

    file_range = _shift_timerange(timerange, model.year_offset)
    files = sorted(
        str(p) for p in (grid_dir / version).glob("*.nc") if _overlaps(p.name, file_range)
    )
    if not files:
        raise FileNotFoundError(
            f"{model.info.name}: no '{var}' files overlapping {timerange} "
            f"in {grid_dir / version}"
        )
    return files


def available_files(model: Model, variables, timerange: str) -> list[str]:
    """Files for all variables that exist; missing ones are skipped with a warning."""
    paths: list[str] = []
    for var, mip in variables:
        try:
            paths += model_files(model, var, mip, timerange)
        except FileNotFoundError as err:
            logger.warning("{}", err)
    return paths


# ---------------------------------------------------------------------------
# Availability check
# ---------------------------------------------------------------------------


def check_availability() -> None:
    for model in MODELS:
        for _suite, variables, timerange, db in RUNS:
            have, missing = [], []
            for var, mip in variables:
                try:
                    model_files(model, var, mip, timerange)
                    have.append(var)
                except FileNotFoundError:
                    missing.append(var)
            if not missing:
                status = "OK"
            elif not have:
                status = f"NOTHING (missing: {', '.join(missing)})"
            else:
                status = f"PARTIAL have: {', '.join(have)} | missing: {', '.join(missing)}"
            print(f"{model.info.name:15s} {db:18s} {status}")


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def run_suite(
    model: Model,
    suite_name: str,
    variables,
    timerange: str,
    db: str,
    out_dir: Path,
    overwrite: bool,
) -> Path | None:
    db_path = out_dir / db

    if db_path.is_file() and not overwrite:
        logger.info("Skipping {} / {} (exists)", model.info.name, db)
        return db_path

    paths = available_files(model, variables, timerange)
    if not paths:
        logger.warning("{} / {}: no data at all, skipping", model.info.name, db)
        return None

    logger.info("{} / {}: loading {} file(s)", model.info.name, suite_name, len(paths))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cubes = iris.load(paths)
        _to_calendar_years(cubes, model.year_offset)
        equalise_attributes(cubes)
        unify_time_units(cubes)
        cubes = cubes.concatenate()

    if db_path.is_file():
        db_path.unlink()
    Path(str(db_path) + ".wal").unlink(missing_ok=True)

    Suite(
        suite_name,
        diagnostic_kwargs={
            "fail_on_missing_data": False,
            "fail_on_metric_error": False,
            "download_missing_data": False,
            "data_root_dir": DATA_ROOT,
        },
        variable_kwargs={"timerange": timerange},
    ).get_database(cubes, model.info, database_resource=f"duckdb://{db_path}")
    logger.info("Wrote {}", db_path)
    return db_path


def build_report(model: Model, db_paths: list[Path], out_dir: Path) -> None:
    try:
        from climateeval.report import generate_portable_html
    except ImportError:
        logger.warning(
            "climateeval.report not available; build the report with: "
            "climateeval report {} --html report.html",
            " ".join(str(p) for p in db_paths),
        )
        return
    html = generate_portable_html(db_paths, offline=True, model_name=model.info.name)
    (out_dir / "report.html").write_text(html)
    logger.info("Wrote {}", out_dir / "report.html")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="only list data availability")
    parser.add_argument("--model", help="run only the model with this name")
    parser.add_argument("--overwrite", action="store_true", help="recompute existing databases")
    args = parser.parse_args()

    if args.check:
        check_availability()
        return

    models = [m for m in MODELS if not args.model or m.info.name == args.model]
    if not models:
        sys.exit(f"Unknown model '{args.model}'. Known: {[m.info.name for m in MODELS]}")

    for model in models:
        out_dir = RESULTS_DIR / model.info.name
        out_dir.mkdir(parents=True, exist_ok=True)

        db_paths: list[Path] = []
        for suite_name, variables, timerange, db in RUNS:
            try:
                path = run_suite(
                    model, suite_name, variables, timerange, db, out_dir, args.overwrite
                )
            except Exception:
                logger.exception("{} / {} failed", model.info.name, db)
                continue
            if path:
                db_paths.append(path)

        if db_paths:
            build_report(model, db_paths, out_dir)
        else:
            logger.warning("{}: nothing computed, no report", model.info.name)


if __name__ == "__main__":
    main()