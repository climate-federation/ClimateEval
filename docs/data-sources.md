# Data sources

A **data source** is a class that knows how to load (and optionally download) a
reference or model dataset in a CMOR-compliant form. In a [suite](suites.md),
`reference_data` and `other_data` name these classes; ClimateEval loads them,
preprocesses them the same way as the model, and compares.

## Shipped data sources

All live in `climateeval.data`:

| Category | Classes |
|---|---|
| Reanalysis | `ERA5Monthly`, `ERA5Daily`, `ERA5Hourly`, `MERRA2` |
| Radiation / clouds | `CERESEBAF`, `ESACCICloud` |
| Precipitation | `GPCP` |
| Surface temperature | `HadCRUT5`, `GISTEMP`, `BerkeleyEarth`, `NOAAGlobalTemp`, `HadISST` |
| Land climate | `CRU` |
| Land carbon fluxes | `FLUXCOM` |
| Climate extremes | `HadEX3` |
| Sea-surface temperature | `ESACCISST`, `NOAAERSSTv5` |
| Ocean | `ORAS5`, `EN4`, `WOA`, `IAP`, `ESACCIOC` |
| AMOC | `RAPID` |
| Sea ice | `OSI450NH`, `OSI450SH`, `NSIDCG02202SH`, `ESACCISeaIceNH`, `ESACCISeaIceSH` |
| CMIP6 model data | `CMIP6HistoricalR1I1P1F1`, `CMIP6HistoricalAllMembers`, `CMIP6HistoricalSSP245`, `CMIP6Abrupt4xCO2R1I1P1F1`, `CMIP6PiControlR1I1P1F1`, `CMIP6HistAerR1I1P1F1`, `CMIP6AmipR1I1P1F1`, `CMIP6AmipAllMembers`, `CMIP6AmipP4KR1I1P1F1`, `CMIP6Amip4xCO2R1I1P1F1`, `CMIP6AmipHistAllMembers`, `CMIP6PiClimControlR1I1P1F1`, `CMIP6PiClimAerR1I1P1F1` |
| CMIP6 paleoclimate (PMIP4) | `CMIP6LgmR1I1P1F1`, `CMIP6MidHoloceneR1I1P1F1`, `CMIP6Lig127kR1I1P1F1` |
| Locally staged observations (AMIP-style comparisons) | `GPCPDaily`, `CMORPH`, `BerkeleyEarthDaily`, `HadGHCND`, `RSSPrw`, `RSSMSU`, `UAHMSU`, `RICH`, `RAOBCORE`, `GPCC`, `AMIPBoundaryConditions` |
| Generic loaders | `ESMValToolIntakeDataSource`, `ESMValToolCMORizerDataSource`, `LocalCMORDataSource` |

`CMIP6*` and `ESMValToolIntake*` also have *generator* variants
(`CMIP6DataSourceGenerator`, `ESMValToolIntakeDataSourceGenerator`) that build a
data source on demand.

> Data source *generators* do not yet work with `derived: true` variables
> ([ESMValCore#2769](https://github.com/ESMValGroup/ESMValCore/issues/2769)).

### CERES-EBAF: clear-sky fluxes and the cloud radiative effect

`CERESEBAF` reads obs4MIPs `CERES-EBAF-4-2-1`. Its `rlutcs` and `rsutcs` are
EBAF's **clear-scene** fluxes: the clear-sky flux of the cloud-free part of
each region. A model's clear-sky flux is the whole column with clouds removed,
which corresponds to EBAF's total-region clear sky; that is not in the obs4MIPs
dataset. The global-mean difference is about −2.2 W m⁻² in the longwave and
0.5 W m⁻² in the shortwave (Loeb et al. 2020,
[doi:10.1175/JCLI-D-19-0381.1](https://doi.org/10.1175/JCLI-D-19-0381.1)).

The cloud radiative effect (`lwcre`, `swcre`) is therefore taken from EBAF's
own product where it is staged: `<data root>/observation_CERES-EBAF/mon/rltcre/`
and `.../rstcre/` (obs4MIPs variables of the same dataset, built on the
total-region clear sky, with the sign of `lwcre` / `swcre`). Without those
files the effect is derived from the clear-scene and all-sky fluxes, as before,
and a log message says so; the derived longwave effect is about 2 W m⁻² larger
in the global mean. The clear-sky fluxes themselves are served as published.

### CMIP6 experiments

One generator per CMIP6 experiment, all `r1i1p1f1`, all discovering every model
that published the experiment:

| Class | Experiment (activity) | Typically used for |
|---|---|---|
| `CMIP6HistoricalR1I1P1F1` | `historical` (CMIP) | Recent climate, 1979–2014 |
| `CMIP6PiControlR1I1P1F1` | `piControl` (CMIP) | Internal variability, drift |
| `CMIP6Abrupt4xCO2R1I1P1F1` | `abrupt-4xCO2` (CMIP) | Climate sensitivity, feedbacks |
| `CMIP6HistAerR1I1P1F1` | `hist-aer` (DAMIP) | Aerosol-forced historical response |
| `CMIP6AmipR1I1P1F1` | `amip` (CMIP) | Atmosphere-only, prescribed SSTs |
| `CMIP6Amip4xCO2R1I1P1F1` | `amip-4xCO2` (CFMIP) | Effective radiative forcing (vs `amip`) |
| `CMIP6AmipAllMembers` | `amip` (CMIP), all `r*i1p1f*` members, 1979–2014 | Atmosphere-only ensembles (AMIP protocol) |
| `CMIP6AmipP4KR1I1P1F1` | `amip-p4K` (CFMIP) | Uniform +4 K SST response (vs `amip`) |
| `CMIP6AmipHistAllMembers` | `amip-hist` (GMMIP), all `r*i1p1f*` members, 1940–2014 | AMIP-style runs extended before 1979 |
| `CMIP6PiClimControlR1I1P1F1` | `piClim-control` (RFMIP) | Fixed-SST pre-industrial control |
| `CMIP6PiClimAerR1I1P1F1` | `piClim-aer` (RFMIP) | Aerosol effective radiative forcing (vs `piClim-control`) |
| `CMIP6LgmR1I1P1F1` | `lgm` (PMIP) | Last Glacial Maximum, 21 ka BP |
| `CMIP6MidHoloceneR1I1P1F1` | `midHolocene` (PMIP) | Mid-Holocene, 6 ka BP |
| `CMIP6Lig127kR1I1P1F1` | `lig127k` (PMIP) | Last Interglacial, 127 ka BP |

Only the `historical` generator preselects a time range; the equilibrium and
paleoclimate experiments have no common calendar, so they are loaded in full
and any window is applied downstream (e.g. with the `timerange` variable
kwarg).

### CMIP6 ensembles and scenarios

Most CMIP6 generators are restricted to `r1i1p1f1` and to the historical
period. Four of them are not:

- `CMIP6HistoricalAllMembers` discovers **every `r*i1p1f1` member** of every
  model, one data source per member.
- `CMIP6HistoricalSSP245` does the same, but concatenates `historical` and
  `ssp245` into a single time series (a list in the `exp` facet, as in an
  ESMValTool recipe) so the CMIP6 reference extends past 2014. Its time range
  ends in a wildcard, so models whose scenario run stops early are kept and
  each data source gets the time range it actually has (members without an
  `ssp245` run simply end in 2014).
- `CMIP6AmipAllMembers` and `CMIP6AmipHistAllMembers` discover every
  **`r*i1p1f*`** member: unlike `CMIP6HistoricalAllMembers` (`r*i1p1f1`) the
  forcing index is a wildcard, because several models provide their `amip` run
  only as `f2` or `f3`. Members with a perturbed-physics index other than `p1`
  (e.g. CanESM5 `p2`) are not matched.

All of them put the member into `DataSourceInformation.variant`, so IDs stay unique
(`CMIP6_MPI-ESM1-2-LR_historical-ssp245_r1i1p1f1`, …). Multi-member reference
ensembles are what probabilistic scores (e.g. a per-model CRPS) need; the
single-member generators cannot provide them.

The gridded surface temperature analyses differ in what they provide, which
matters when a suite needs an absolute field rather than an anomaly:

| Data source | Variables | Coverage |
|---|---|---|
| `HadCRUT5` | `tas`, `tasa` | global (land + ocean) |
| `GISTEMP` | `tasa` | global (land + ocean) |
| `BerkeleyEarth` | `tas`, `tasa` | global (land + ocean) |
| `NOAAGlobalTemp` | `tasa` | global (land + ocean) |
| `CRU` | `tas`, `tasmax`, `tasmin`, `pr`, `clt` | land only |

Two further records cover fields the analyses above do not provide:

| Data source | Variables | Frequency | Coverage |
|---|---|---|---|
| `HadEX3` | `txx`, `tnn`, `rx1day`, `rx5day` | `yr` | land only (station-based, incomplete) |
| `ESACCISeaIceNH` / `ESACCISeaIceSH` | `siconc` | `mon` | one polar grid each |

`HadEX3` provides the gridded ETCCDI extremes indices (annual maximum daily
maximum temperature, annual minimum daily minimum temperature, annual maximum
1-day and 5-day precipitation), the observational reference for evaluating
simulated extremes. Its CMORizer also writes monthly versions of the same
indices; only the annual (`yr`) products are used, since formatted files are
stored per variable name and requested frequency.

`FLUXCOM` (RS+METEO, ANN method, CRUNCEPv6 forcing; 1980–2013, 0.5°) provides
monthly gross primary production (`gpp`) per unit land area. ESMValTool's
CMORizer has no downloader for it, so ClimateEval downloads the files (CC BY
4.0) from the anonymous FTP server of the MPI for Biogeochemistry (about 170 MB
of raw data, a few minutes) and formats them with the CMORizer. The product's
land fraction is formatted on the same grid as `sftlf` and attached to every
`gpp` cube, as the land diagnostics need it.

CMIP6 land variables (e.g. `gpp`) are downloaded together with the model's
`sftlf` and `areacella`, taken from any experiment or member of the same model
and grid if the dataset itself has none. Models without `sftlf` are skipped by
the land diagnostics; their data is not stored, so a later run looks for the
land fraction again.

FLUXCOM only covers 1980–2013, and a reference that does not cover the
requested `timerange` is dropped, so pick a time range inside that period.
`climateeval benchmark --suite Tier2_land_monthly` does so by default. The FTP
connection times out after 60 s, so a node without outbound FTP access fails
with a download error instead of hanging.

`ESACCISeaIceNH` / `ESACCISeaIceSH` are the two hemispheres of one ESA CCI
sea-ice concentration record (they share their `name`, and differ in `variant`,
`id` and data directory), giving the Northern Hemisphere the satellite
counterpart that `NSIDCG02202SH` provides for the South. Of the daily and
monthly concentrations their CMORizer writes, only the monthly (`SImon`)
product is used, for the same reason.

### Daily ERA5

The CDS serves ERA5 as monthly means and as hourly fields, but not as the daily
statistics that extremes diagnostics need. `ERA5Daily` therefore downloads the
hourly reanalysis (one CDS request per year), CMORizes it with the ESMValTool
`native6` hourly fixes and aggregates it with ESMValCore's `daily_statistics`:

| Variable | Hourly ERA5 field | Daily operator |
|---|---|---|
| `tas` | `2m_temperature` | mean |
| `tasmax` | `2m_temperature` | maximum |
| `tasmin` | `2m_temperature` | minimum |
| `pr` | `total_precipitation` | mean of the hourly flux |

Any other single-level variable in `VARIABLE_MAPPING` is aggregated with the
daily mean; add an entry to `DAILY_SOURCE_VARIABLES` / `DAILY_OPERATORS` in
[`_era5.py`](../src/climateeval/data/_era5.py) to derive a different daily
statistic. Pressure level variables are not supported.

On DKRZ Levante, the daily precipitation is read from the ERA5 pool
(`/pool/data/ERA5`) instead, without any download. The pool contains daily sums of
the 24 hourly accumulations of each day, so the result is the same daily mean,
interpolated from the original grid to 0.25°. One year takes about half a minute
and 1.5 GB. The CDS is used if a file of the requested years is missing. Set
`CLIMATEEVAL_ERA5_POOL_DIR` if the pool is elsewhere, or to an empty string to
always use the CDS.

Hourly ERA5 is large, so - unlike for `ERA5Monthly` and `ERA5Hourly` - the
variable's `timerange` must be set explicitly (e.g. `timerange: 1990/2014`); it
defines the years that are requested from the CDS.

The `native6` fixes convert the accumulated ERA5 fields to fluxes and shift
their time stamps back by 30 minutes (to the middle of the accumulation
interval), so the daily mean of `pr` is the daily accumulation divided by the
length of the day, in kg m-2 s-1. The last day of the requested timerange
misses the step contributed by the following year and is aggregated from 23
instead of 24 hourly steps; request one additional year if that endpoint
matters.

### Locally staged observations

These observational products, used for AMIP-style comparisons, have no
ESMValTool CMORizer (except `GPCC`) and
are not downloaded by ClimateEval. They are prepared into CMOR-like NetCDF files
by the prep scripts of the observation bundle that stages them and read from
`<data_root>/<source id>/<frequency>/<var_name>/*.nc`, where `<source id>` is
the data source `id` below (`DataSourceInformation.id`) and `data_root` is the
`data_root_dir` diagnostic kwarg. The files of a variable are selected by the
trailing `<start>-<end>` date token of their names (e.g.
`pr_day_GPCP-1DD_v1.3_20010101-20011231.nc`, `YYYYMM` for monthly and
`YYYYMMDD` for daily files) against the variable's `timerange`, concatenated, and
preprocessed like any other reference. If no file is found the data source raises
`MissingDataError` (it never downloads); a variable or frequency a product does
not provide raises `NotImplementedError`. The shared base class is
`LocalObservationDataSource` (`climateeval.data._local_obs`).

| Class | `id` (directory) | Variables | Frequency | Coverage / notes | Prep script |
|---|---|---|---|---|---|
| `GPCPDaily` | `observation_GPCP-1DD` | `pr` | `day` | global, 1° | `obs/prep/gpcp_daily.py` |
| `CMORPH` | `observation_CMORPH-CDR` | `pr` | `day` | 59.5°S-59.5°N | `obs/prep/cmorph.py` |
| `BerkeleyEarthDaily` | `observation_BerkeleyEarth-daily` | `tas`, `tasmax`, `tasmin` | `day` | land only | `obs/prep/berkeley_earth_daily.py` |
| `HadGHCND` | `observation_HadGHCND` | `tasmax`, `tasmin` | `day` | land only | `obs/prep/hadghcnd.py` |
| `RSSPrw` | `observation_RSS-TPW` | `prw` | `mon` | ocean only | `obs/prep/rss_prw.py` |
| `RSSMSU` | `observation_RSS-MSU` | `tlt`, `tmt`, `tls` | `mon` | | `obs/prep/msu_rss.py` |
| `UAHMSU` | `observation_UAH-MSU` | `tlt`, `tmt`, `tls` | `mon` | | `obs/prep/msu_uah.py` |
| `RICH` | `observation_RICH` | `ta` | `mon` | pressure levels; `(time, plev, lat, lon)` | (not yet written) |
| `RAOBCORE` | `observation_RAOBCORE` | `ta` | `mon` | pressure levels; `(time, plev, lat, lon)` | (not yet written) |
| `GPCC` | `observation_GPCC` | `pr` | `mon` | land only, 1°, 1891-2016 (v2018) | ESMValTool CMORizer |
| `AMIPBoundaryConditions` | `observation_AMIPBoundaryConditions` (configurable) | `tos`, `siconc` | `mon` | prescribed SST and sea ice | (dataset choice open) |

`GPCC` is an `ESMValToolCMORizerDataSource` like `CRU`: it uses the staged file
`<data_root>/observation_GPCC/mon/pr/*.nc` if there is one and otherwise
downloads and CMORizes the v2018 data (only the unmasked 1° version
`v2018-10` is used). On Levante the CMORized file already exists as
`/work/bd0854/DATA/ESMValTool2/OBS/Tier2/GPCC/OBS_GPCC_reanaly_v2018-10_Amon_pr_189101-201612.nc`;
symlink that one file into the directory above.

The dataset behind `AMIPBoundaryConditions` is not fixed; build a class for the
one that is staged with
`AMIPBoundaryConditions.for_dataset("<name>", institute=..., references=(...))`
(the data root directory is then `observation_<name>`).

## Where references come from

- **Staged CMORized references.** Most references are read from a directory you
  point ClimateEval at via the `data_root_dir` diagnostic kwarg. On DKRZ Levante
  they are CMORized in the shared ESMValTool OBS pool; the ocean example's
  [`stage_obs_refs.sh`](../examples/ocean/stage_obs_refs.sh) symlinks them into
  a directory of your choice.
- **On-the-fly download.** With `download_missing_data=True`, missing references
  are fetched (ERA5 and other CDS data via `cdsapi`, ESGF data via
  `intake-esgf`). `cdsapi` needs a `~/.cdsapirc` with your CDS API key.
- **Local raw data.** Set `CLIMATEEVAL_RAWOBS_DIR` to a directory with raw data in
  the layout of ESMValTool (`Tier<n>/<name>/`), and data sources with an
  ESMValTool CMORizer format the data found there instead of downloading them.
  This also makes data sets available that need a manual download (e.g.
  `NSIDCG02202SH`). On Levante, use `/work/bd0854/DATA/ESMValTool2/RAWOBS`.
- **Direct paths.** A few sources read raw files directly (see the environment
  variables below).
- **Your own CMOR-compliant files.** `LocalCMORDataSource` serves a directory
  you staged yourself (see below).

## Locally staged CMOR data

`LocalCMORDataSource` serves a directory of CMOR-compliant NetCDF files through
the same loader that reads the model being benchmarked
([`load_cmor_dir`](../src/climateeval/_loader.py)), so it accepts a single file,
a flat directory, or a CMOR DRS tree (preferred grid and latest version per
variable). Nothing is downloaded. Two things this makes possible:

- **Perfect-model tests.** A held-out ESM run acts as the *reference* of a
  suite, so a model is scored against another model instead of against
  observations.
- **Locally staged observations.** A reference ClimateEval cannot download (or
  that must be pinned to a specific local version) can be pointed at directly.

Suites instantiate data sources without arguments, so the path and provenance
have to live on the class. `LocalCMORDataSource.for_directory()` builds such a
class; assign it to a module-level name to reference it from a suite YAML:

```python
# mypackage/references.py
from climateeval.data import LocalCMORDataSource

HeldOutESM = LocalCMORDataSource.for_directory(
    "/data/held_out_esm/cmor/Amon",
    name="HeldOutESM",
    category="model",          # feeds DataSourceInformation
    institute="MPI-M",
    exp="historical",
    variant="r1i1p1f1",
    preferred_grid="gn",       # for DRS trees
)
```

```yaml
variables:
  - id: tas
    var_name: tas
    frequency: mon
    reference_data: mypackage.references.HeldOutESM
```

The same class can be passed programmatically as the `reference` of a
`SimpleDiagnosticInputData`. For a one-off run without writing any Python, point
the shipped `climateeval.data.LocalCMORDataSource` at a directory with the
`CLIMATEEVAL_LOCAL_CMOR_DIR` environment variable (the default provenance
`model_LocalCMOR` is then recorded). The constructor takes the same settings
(`LocalCMORDataSource(path, information=..., preferred_grid=...)`) when a data
source *instance* is what is needed.

The variable's `timerange` is honoured: files whose CMOR date token does not
overlap it are skipped, and the exact range is extracted during preprocessing.

### ERA5 variables

`ERA5Monthly` and `ERA5Hourly` can download the variables listed in
`VARIABLE_MAPPING` in [`_era5.py`](../src/climateeval/data/_era5.py):

| Request | Variables |
|---|---|
| Single levels | `clivi`, `clt`, `evspsbl`, `lwp`, `pr`, `prw`, `ps`, `psl`, `rlut`, `rlutcs`, `rsdt`, `rsut`, `rsutcs`, `tas`, `ts` |
| Pressure levels | `hus`, `ta`, `ua`, `va`, `zg` |

The raw CDS fields are CMORized by the ESMValTool `native6` ERA5 fixes, which
also handle unit conversions — e.g. ERA5 serves `geopotential` in m2 s-2, which
is divided by the standard gravity to give the geopotential height `zg` in m.
ERA5 provides the *net downward* top-of-atmosphere shortwave radiation
(`top_net_solar_radiation`, `..._clear_sky`), so `rsut` and `rsutcs` are
derived as incident minus net: the incident flux (`toa_incident_solar_radiation`,
CMOR `rsdt`) is requested in the same CDS call and the upward flux
`rsut = rsdt - net` is stored with `positive: up`. The accumulated fields
(J m-2) of `rsut`, `rsutcs`, `rlut` and `rlutcs` are converted to W m-2 by
ClimateEval; `rlut`/`rlutcs` additionally change sign (ERA5 thermal radiation
is downward). `ERA5Daily` does not serve the derived `rsut`/`rsutcs`.
Note that `ts` is the ERA5 skin temperature, which is *not* the same field as
the near-surface air temperature `tas`.

## Provenance: `DataSourceInformation`

Every dataset — the model being benchmarked and each reference — is recorded in
the output with a `DataSourceInformation`:

```python
from climateeval.data import DataSourceInformation

info = DataSourceInformation(
    name="MPI-ESM1-2-LR",
    category="CMIP6",
    institute="MPI-M",     # optional
    exp="historical",      # optional
    variant="r1i1p1f1",    # optional
    references=("https://…",),  # optional
)
```

An `id` is generated automatically from the non-empty `category`, `name`, `exp`
and `variant` (joined with underscores), e.g. `CMIP6_MPI-ESM1-2-LR_historical_r1i1p1f1`.
These fields populate the `data_sources` table (see [Output schema](output-schema.md)).

## Environment variables

Read by the library:

| Variable | Used by | Purpose |
|---|---|---|
| `CLIMATEEVAL_VARIABLES_FILE` | `_variable.py` | Override the packaged `variables.yml`. |
| `CLIMATEEVAL_COORDINATES_FILE` | `_variable.py` | Override the packaged `coordinates.yml`. |
| `CLIMATEEVAL_ORAS5_RAW_DIR` | `climateeval.data.ORAS5` | Directory of raw ORAS5 NEMO files. |
| `CLIMATEEVAL_ORAS5_GRID_DIR` | `climateeval.data.ORAS5` | Directory of ORAS5 grid files. |
| `CLIMATEEVAL_ERA5_POOL_DIR` | `climateeval.data.ERA5Daily` | Root of the ERA5 pool of DKRZ (default: `/pool/data/ERA5/E5`). |
| `CLIMATEEVAL_RAWOBS_DIR` | ESMValTool CMORizer data sources | Raw data in the layout of ESMValTool, formatted instead of downloading them. |
| `CLIMATEEVAL_RAPID_FILE` | `climateeval.data.RAPID` | Path to the CMORized RAPID `amoc` file. |
| `CLIMATEEVAL_RAPID_MSFTMZ_FILE` | `climateeval.data.RAPID` | Path to the CMORized RAPID `msftmz` (overturning streamfunction) file. |
| `CLIMATEEVAL_RAPID_HFBASIN_FILE` | `climateeval.data.RAPID` | Path to the CMORized RAPID `hfbasin` (heat transport) file. |
| `CLIMATEEVAL_GIT_COMMIT` | `_provenance.py` | Commit recorded in the provenance if ClimateEval does not run from a checkout (set in the container image). |
| `CLIMATEEVAL_LOCAL_CMOR_DIR` | `climateeval.data.LocalCMORDataSource` | Directory (or file, or DRS tree) of locally staged CMOR-compliant data. |

Conventions used by the example scripts (not the library itself):
`CLIMATEEVAL_DATA_ROOT` (feeds `data_root_dir`) and `CLIMATEEVAL_RESULTS_DIR`
(output directory). See the [ocean example](../examples/ocean/README.md) for the
Levante defaults.

## Adding a custom data source

Subclass `climateeval.data.DataSource` (or `ComplexDataSource`) and implement
the loading/downloading hooks, following an existing implementation in
[`src/climateeval/data/`](../src/climateeval/data/) (e.g. `_gpcp.py`,
`_era5.py`) as a template. Then reference it by its fully-qualified class path in
a suite's `reference_data` / `other_data`.
