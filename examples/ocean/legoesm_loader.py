"""Load the single legoESM OMIP output file as CMOR-like Iris cubes for ClimateEval.

Drop-in replacement for ``model_files()`` + the ``iris.load(...)`` block in
``examples/ocean/run_ocean_diagnostics.py``. ClimateEval finds each variable by
its CMOR ``var_name`` (thetao, so, tos, sos, zos) and each coordinate by its
CF name (time, depth, latitude, longitude), so this only renames and annotates.

Untested against a real legoESM file -- check the "CHECK" spot (depth sign).
"""

from __future__ import annotations

import re

import xarray as xr
from iris.cube import CubeList
from ncdata.iris_xarray import cubes_from_xarray

# Copy on /work (the original on /scratch is deleted automatically after a while).
LEGOESM_FILE = "/work/bb1596/a270254/out/test_OMIP/legoesm_omip_y6-15.nc"

# Calendar year assigned to OMIP model year 1. The references are selected by
# real dates, so the model years (0006-0015 in the file) are relabelled onto
# years the observations cover: 1990 -> model years 6-15 become 1995-2004.
FIRST_MODEL_YEAR = 1990
# Only used if the file's `time` has no CF units (the file says "noleap").
CALENDAR = "noleap"


def load_legoesm(path: str = LEGOESM_FILE) -> CubeList:
    """Return thetao, so, tos, sos and zos as CMOR-like cubes."""
    ds = xr.open_dataset(path, decode_times=False)

    # --- Time: shift model years onto calendar years
    units = str(ds["time"].attrs.get("units", ""))
    match = re.fullmatch(r"\s*(\w+) since (\d{1,4})(-.*)", units)
    if match:
        # e.g. "days since 0006-01-06 ..." -> "days since 1995-01-06 ...".
        # Only the reference year changes, so every time step moves by whole
        # years (exact for noleap/360_day; avoid 29 Feb for real calendars).
        step, year, rest = match.groups()
        new_year = int(year) + FIRST_MODEL_YEAR - 1
        ds["time"].attrs["units"] = f"{step} since {new_year:04d}{rest}"
    else:
        # No CF units: build the axis from model_day (days since model year 1)
        ds = ds.assign_coords(time=("time", ds["model_day"].values))
        ds["time"].attrs.update(
            units=f"days since {FIRST_MODEL_YEAR:04d}-01-01",
            calendar=CALENDAR,
        )
    ds["time"].attrs["standard_name"] = "time"

    # --- Horizontal and vertical coordinates
    ds["lat"].attrs.update(standard_name="latitude", units="degrees_north")
    ds["lon"].attrs.update(standard_name="longitude", units="degrees_east")
    # CHECK: ClimateEval interpolates to positive depths (extract_levels).
    if float(ds["depth"].max()) <= 0:
        ds = ds.assign_coords(depth=-ds["depth"])
        ds["depth_bnds"] = -ds["depth_bnds"]
    ds["depth"].attrs.update(
        standard_name="depth", units="m", positive="down", bounds="depth_bnds",
    )
    ds = ds.set_coords("depth_bnds")  # keep the bounds attached to the 3-D fields

    # --- Variables: CMOR names, CF metadata, land masked out
    wet = ds["ocean_mask"] > 0.5
    ds = ds.rename({"T": "thetao", "S": "so", "eta": "zos"})
    for name in ("thetao", "so", "zos"):
        ds[name] = ds[name].where(wet)
    ds["thetao"].attrs.update(standard_name="sea_water_potential_temperature", units="degC")
    ds["so"].attrs.update(standard_name="sea_water_salinity", units="1e-3")  # "PSU" is not a valid unit
    ds["zos"].attrs.update(standard_name="sea_surface_height_above_geoid", units="m")

    # Surface fields used by the 2-D suite (top model level)
    ds["tos"] = ds["thetao"].isel(depth=0, drop=True)
    ds["tos"].attrs.update(standard_name="sea_surface_temperature", units="degC")
    ds["sos"] = ds["so"].isel(depth=0, drop=True)
    ds["sos"].attrs.update(standard_name="sea_surface_salinity", units="1e-3")

    # CMOR dimension order (legoESM stores lat, lon, depth)
    ds["thetao"] = ds["thetao"].transpose("time", "depth", "lat", "lon")
    ds["so"] = ds["so"].transpose("time", "depth", "lat", "lon")

    # Drop everything else, but keep bounds variables (depth_bnds, time_bnds, ...).
    # ds[[...]] would silently drop depth_bnds, whose "bnds" dimension is not a
    # dimension of any of the five fields.
    keep = {"thetao", "so", "tos", "sos", "zos"}
    keep |= {ds[c].attrs["bounds"] for c in ds.coords if "bounds" in ds[c].attrs}
    ds = ds.drop_vars([v for v in ds.variables if v not in keep and v not in ds.dims])
    return CubeList(cubes_from_xarray(ds))
