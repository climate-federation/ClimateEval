"""Showcase: run the shipped suites of all tiers with real data.

Benchmarks MPI-ESM1-2-LR against the staged observations, ERA5 and CMIP6, one
DuckDB database per suite. The figures of the documentation are made from these
databases (see `make_docs_figures.py`); running every suite also exercises every
diagnostic and figure type.

- `Tier3_amip_erf` uses IPSL-CM6A-LR: MPI-ESM1-2-LR has no amip-4xCO2 run.
- `Tier3_patch_feedback` is left out: its GFMIP runs are not in the CMIP6 archive.

Fail-soft: missing references are skipped, and a failed suite does not affect
the others. The paths are those of DKRZ Levante. It reads a lot of data, so
submit it with `scripts/submit_showcase.sh`, which runs the suites in parallel.

    python scripts/showcase_all_tiers.py --list
    python scripts/showcase_all_tiers.py --suite Tier1_sanity_checks
    python scripts/showcase_all_tiers.py            # all suites, one after another
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from iris.cube import CubeList
from loguru import logger

from climateeval._loader import find_cmor_files, load_cmor_dir
from climateeval.data import DataSourceInformation
from climateeval.suites import Suite

ARCHIVE = Path("/work/ik1017/CMIP6/data/CMIP6")
#: Directories with staged references; the first one with a variable is used. Set
#: CLIMATEEVAL_DATA_ROOT to add your own, e.g. made by `examples/ocean/stage_obs_refs.sh`.
REFERENCES = (
    *map(Path, filter(None, [os.environ.get("CLIMATEEVAL_DATA_ROOT")])),
    Path("/work/bb1596/b384036/climateval_obs"),
    Path("/work/bd1179/b309141/climateeval_input"),
)
OUTDIR = Path(os.environ.get("CLIMATEEVAL_RESULTS_DIR", "showcase_output"))

MODELS = {
    "MPI-ESM1-2-LR": "MPI-M",
    "IPSL-CM6A-LR": "IPSL",
}
VARIANT = "r1i1p1f1"
ACTIVITY = {"hist-aer": "DAMIP", "amip-4xCO2": "CFMIP"}

_RAD = "rsdt rsut rlut"
_SURFACE = "rsds rsus rlds rlus hfss hfls"
_ATMOSPHERE = (
    f"{_RAD} rlutcs rsutcs {_SURFACE} tas ts pr ta ua va hus clt clwvi clivi prw psl "
    "ps evspsbl zg"
)


@dataclass(frozen=True)
class Run:
    """One suite with its input.

    `inputs` maps experiments to `<table>: <variables>` and a time range.
    """

    timerange: str | None
    inputs: dict[str, tuple[dict[str, str], str | None]]
    keys: dict[str, str] | None = None  # experiment -> key of a complex suite
    model: str = "MPI-ESM1-2-LR"


def _historical(timerange: str, **tables: str) -> Run:
    return Run(timerange, {"historical": (tables, timerange)})


_MON = "20010101/20141231"
_CONTROL = "18500101/20491231"
_ECS = "18500101/19991231"
_FX = {"fx": "sftlf areacella"}

RUNS: dict[str, Run] = {
    "Tier1_sanity_checks": _historical(_MON, Amon=_ATMOSPHERE),
    "Tier1_consistency_checks": _historical(_MON, Amon=_ATMOSPHERE),
    "Tier1_control_consistency": Run(
        None,
        {"piControl": ({"Amon": f"{_RAD} {_SURFACE} pr prw tas"}, _CONTROL)},
        {"piControl": "picontrol"},
    ),
    "Tier2_atmosphere_monthly": _historical(_MON, Amon=_ATMOSPHERE),
    "Tier2_land_monthly": _historical("20010101/20131231", Lmon="gpp", **_FX),
    "Tier2_ocean_monthly": _historical(
        "20050101/20141231",
        Omon="tos sos so thetao chl mlotst zos uo msftmz hfbasin",
    ),
    "Tier2_ocean_2d": _historical(_MON, Omon="tos sos zos mlotst"),
    # The staged ORAS5 salinity covers 2000-2002, the velocity 1979-1992
    "Tier2_ocean_3d": _historical("20000101/20021231", Omon="so thetao"),
    "Tier2_ocean_acc": _historical("19830101/19921231", Omon="uo"),
    "Tier2_ocean_amoc": _historical("20050101/20141231", Omon="msftmz hfbasin"),
    "Tier2_sea_ice_monthly": _historical(_MON, SImon="siconc"),
    "Tier3_dynamics": _historical(
        "20050101/20141231", day="pr rlut", Oday="tos", Amon="ua"
    ),
    # The staged 3-hourly ERA5 precipitation covers the year 2000
    "Tier3_atmosphere_subdaily": _historical("20000101/20001231", **{"3hr": "pr"}),
    "Tier3_circulation": _historical(_MON, Amon="ua va psl"),
    "Tier3_precip_statistics": _historical("20050101/20141231", day="pr"),
    "Tier3_tropical_profile": Run(
        None,
        {"amip": ({"Amon": "ta ts ps hurs"}, _MON), "historical": (_FX, None)},
        {"amip": "amip", "historical": "amip"},
    ),
    "Tier3_covariances": Run(
        None,
        {"historical": ({"Amon": "rlutcs ts pr ta zg hus"}, _MON)},
        {"historical": "historical"},
    ),
    "Tier3_itcz_efe": Run(
        None,
        {"historical": ({"Amon": f"{_RAD} {_SURFACE} pr"}, _MON)},
        {"historical": "historical"},
    ),
    "Tier3_ocean_bgc_coupling": Run(
        None,
        {
            "historical": (
                {"Omon": "chl tos mlotst", "SImon": "siconc"},
                "19980101/20141231",
            ),
        },
        {"historical": "historical"},
    ),
    "Tier3_transport": Run(
        None,
        {"piControl": ({"Amon": f"{_RAD} {_SURFACE}"}, _CONTROL)},
        {"piControl": "picontrol"},
    ),
    "Tier3_coupled_variability": Run(
        None,
        {"piControl": ({"Amon": f"{_RAD} {_SURFACE} ts pr", "Omon": "tos"}, _CONTROL)},
        {"piControl": "picontrol"},
    ),
    "Tier3_daily_dynamics": Run(
        None,
        {"historical": ({"day": "ua zg pr"}, "20050101/20141231")},
        {"historical": "day"},
    ),
    "Tier3_ecs": Run(
        None,
        {e: ({"Amon": f"{_RAD} tas"}, _ECS) for e in ("abrupt-4xCO2", "piControl")},
        {"abrupt-4xCO2": "4xco2", "piControl": "picontrol"},
    ),
    "Tier3_forced_response": Run(
        None,
        {
            e: ({"Amon": f"{_RAD} tas", **_FX}, _ECS)
            for e in ("abrupt-4xCO2", "piControl")
        },
        {"abrupt-4xCO2": "4xco2", "piControl": "picontrol"},
    ),
    "Tier3_aerosol_erf": Run(
        None,
        {
            "piControl": ({"Amon": f"{_RAD} tas"}, _CONTROL),
            "abrupt-4xCO2": ({"Amon": f"{_RAD} tas"}, _ECS),
            "hist-aer": ({"Amon": f"{_RAD} tas"}, None),
        },
        {"piControl": "picontrol", "abrupt-4xCO2": "4xco2", "hist-aer": "histaer"},
    ),
    "Tier3_amip_erf": Run(
        None,
        {e: ({"Amon": _RAD}, "19790101/20141231") for e in ("amip", "amip-4xCO2")},
        {"amip": "amip", "amip-4xCO2": "amip4xco2"},
        model="IPSL-CM6A-LR",
    ),
}


def stage_references(root: Path) -> Path:
    """Link the staged references of all directories into one data root."""
    for directory in REFERENCES:
        for source in sorted(directory.glob("*/*/*")):
            link = root / source.relative_to(directory)
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.exists():
                try:
                    link.symlink_to(source)
                except FileExistsError:  # created by a parallel run
                    pass
    return root


def load(run: Run) -> tuple[CubeList | dict[str, CubeList], list | dict[str, list]]:
    """Load the model output of a suite and list its files."""
    data: dict[str, CubeList] = {}
    files: dict[str, list[Path]] = {}
    for exp, (tables, timerange) in run.inputs.items():
        base = ARCHIVE / ACTIVITY.get(exp, "CMIP") / MODELS[run.model] / run.model / exp
        key = run.keys[exp] if run.keys else exp
        for table, variables in tables.items():
            for variable in variables.split():
                path = base / VARIANT / table / variable
                if not path.is_dir():
                    logger.warning(f"No {table}/{variable} of {run.model} {exp}")
                    continue
                kwargs = {"timerange": None if table == "fx" else timerange}
                data.setdefault(key, CubeList()).extend(load_cmor_dir(path, **kwargs))
                files.setdefault(key, []).extend(find_cmor_files(path, **kwargs))
    if run.keys:
        return data, files
    return data["historical"], files["historical"]


def run_suite(name: str) -> None:
    """Run one suite and write its database."""
    start = time.time()
    run = RUNS[name]
    data, files = load(run)
    information = DataSourceInformation(
        name=run.model,
        category="CMIP6",
        institute=MODELS[run.model],
        exp=next(iter(run.inputs)),
        variant=VARIANT,
    )
    suite = Suite(
        name,
        diagnostic_kwargs={
            "data_root_dir": stage_references(OUTDIR / "references"),
            "fail_on_missing_data": False,
            "fail_on_metric_error": False,
            "download_missing_data": False,
        },
        variable_kwargs={"timerange": run.timerange} if run.timerange else {},
    )
    database = OUTDIR / f"{name}.ddb"
    temporary = OUTDIR / f"{name}.tmp.ddb"
    temporary.unlink(missing_ok=True)
    con = suite.get_database(
        data,
        information,
        database_resource=f"duckdb://{temporary}",
        input_files=files,
    )
    con.disconnect()
    temporary.replace(database)  # only complete databases get the final name
    logger.success(f"{name}: {time.time() - start:.0f} s")


def main() -> int:
    """Run the selected suites."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", action="append", choices=RUNS, metavar="NAME")
    parser.add_argument("--list", action="store_true", help="List the suites and exit.")
    parser.add_argument(
        "--skip-existing", action="store_true", help="Keep existing databases."
    )
    args = parser.parse_args()
    if args.list:
        print("\n".join(RUNS))
        return 0
    logger.remove()
    logger.add(sys.stdout, level="INFO")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in args.suite or RUNS:
        if args.skip_existing and (OUTDIR / f"{name}.ddb").is_file():
            continue
        try:
            run_suite(name)
        except Exception:  # noqa: BLE001
            logger.error(f"{name} failed:\n{traceback.format_exc()}")
            failed.append(name)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
