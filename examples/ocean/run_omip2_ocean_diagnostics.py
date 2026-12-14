'''
Run the ClimateEval ocean (and sea-ice diagnostics) on CMIP6 models that 
participated in omip2 and are available on Levante.
'''

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import iris
import numpy as np
from cf_units import Unit
from iris.coords import AuxCoord
from iris.util import equalise_attributes, unify_time_units
import sys

from climateeval.data import DataSourceInformation
from climateeval.suites import Suite

from dataclasses import dataclass
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO")

OMIP_ROOT = Path("/pool/data/CMIP6/data/OMIP")

# ---------------------------------------------------------------------------
# Paths (override via environment variables, see README.md)
# ---------------------------------------------------------------------------
# Directory where the observational references were staged (stage_obs_refs.sh).
DATA_ROOT = os.environ.get("CLIMATEEVAL_DATA_ROOT", "./climateeval_input")
# Where to write the result databases and the report.
RESULTS_DIR = Path(os.environ.get("CLIMATEEVAL_RESULTS_DIR", "./results"))

OMIP_ROOT = Path("/pool/data/CMIP6/data/OMIP")

@dataclass(frozen=True)
class Model:
    info: DataSourceInformation
    directory: str
    grid: str | None = None      # None = auto-detect (prefers "gn")
    version: str | None = None   # None = latest version folder

def omip2(institute: str, name: str, variant: str = "r1i1p1f1") -> Model:
    return Model(
        info=DataSourceInformation(
            name=name, category="CMIP6", institute=institute,
            exp="omip2", variant=variant,
            references=(f"https://www.wdc-climate.de/ui/cmip6?input=CMIP6.OMIP.{institute}.{name}",),
        ),
        directory=str(OMIP_ROOT / institute / name / "omip2" / variant),
    )


def model_files(model: Model, var: str, mip: str) -> list[str]:
    var_dir = Path(model.directory) / mip / var
    if not var_dir.is_dir():
        raise FileNotFoundError(f"{model.info.name}: '{var}' not available in {mip}")
    grid = model.grid or ("gn" if (var_dir / "gn").is_dir()
                          else sorted(p.name for p in var_dir.iterdir() if p.is_dir())[0])
    grid_dir = var_dir / grid
    version = model.version or sorted(p.name for p in grid_dir.iterdir() if p.is_dir())[-1]
    files = sorted(str(p) for p in (grid_dir / version).glob("*.nc"))
    if not files:
        raise FileNotFoundError(f"No files in {grid_dir / version}")
    return files

def check_availability() -> None:
    for model in MODELS:
        for suite_name, variables, _timerange, db in RUNS:
            missing = [v for v, mip in variables
                       if not (Path(model.directory) / mip / v).is_dir()]
            status = "OK" if not missing else f"missing: {', '.join(missing)}"
            print(f"{model.info.name:15s} {db:18s} {status}")


def check_availability() -> None:
    for model in MODELS:
        for suite_name, variables, _timerange, db in RUNS:
            missing = [v for v, mip in variables
                       if not (Path(model.directory) / mip / v).is_dir()]
            status = "OK" if not missing else f"missing: {', '.join(missing)}"
            print(f"{model.info.name:15s} {db:18s} {status}")

MODELS = [
    omip2("CAS", "FGOALS-f3-L"),
    omip2("CMCC", "CMCC-CM2-HR4"),
    omip2("CMCC", "CMCC-CM2-SR5"),
    omip2("MIROC", "MIROC6"),
    omip2("NCAR", "CESM2"),
    omip2("NCC", "NorESM2-LM"),
]

RUNS = [
    (
        "Tier2_ocean_3d",
        (
            ("so", "Omon"),
            ("thetao", "Omon"),
        ),
        "19790101/19891231",
        "ocean_3d.ddb",
    ),
    (
        "Tier2_ocean_acc",
        (("uo", "Omon"),),
        "19850101/19901231",
        "ocean_acc.ddb",
    ),
    (
        "Tier2_ocean_amoc",
        (
            ("msftmz", "Omon"),
            ("hfbasin", "Omon"),
        ),
        "20050101/20131231",
        "ocean_amoc.ddb",
    ),
    (
        "Tier2_ocean_2d",
        (
            ("mlotst", "Omon"),
            ("zos", "Omon"),
            ("tos", "Omon"),
            ("sos", "Omon"),
        ),
        "19850101/19901231",
        "ocean_2d.ddb",
    ),
]


if __name__ == "__main__":
    check_availability()