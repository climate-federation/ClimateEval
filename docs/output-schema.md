# Output schema

A suite writes its results to DuckDB using **attached databases**: one database
per diagnostic, each with up to four tables. The exact set of databases,
columns and rows depends entirely on the suite — different suites and different
model data produce different output.

## Layout

Each diagnostic becomes an attached database **named after its `name:` field in
the suite YAML** (not the diagnostic class). For example,
[`Tier2_atmosphere_monthly`](../src/climateeval/suites/Tier2_atmosphere_monthly.yml)
produces:

```
Tier2_atmosphere_monthly.ddb
├── annual_cycle/            (AnnualCycle)
│   ├── raw_output
│   ├── metrics
│   ├── variables
│   └── data_sources
├── performance_metrics/     (AnnualCycleSpatialDistribution — metrics only, no raw_output)
│   ├── metrics
│   ├── variables
│   └── data_sources
├── annual_mean_timeseries/  (AnnualMeanTimeSeries)
├── map/                     (Map)
├── zonal_line/              (ZonalLine)
└── zonal_profile/           (ZonalProfileAirPressure)
```

A table is omitted when it would be empty (e.g. diagnostics that emit only
metrics have no `raw_output`).

One more database, `climateeval_provenance`, is not a diagnostic: it records
how the results were produced (see [below](#climateeval_provenance)). Skip it
when you iterate over the diagnostics.

## Accessing via ibis

```python
import ibis

con = ibis.duckdb.connect("Tier2_atmosphere_monthly.ddb")

con.list_databases()                              # ['annual_cycle', 'climateeval_provenance', ...]
raw = con.table("raw_output", database="map")     # a diagnostic's data table
metrics = con.table("metrics", database="map")
print(metrics.to_pandas())
```

## `raw_output` (per diagnostic)

The data table. Coordinate columns depend on the diagnostic; variable columns
are added dynamically, one per variable `id` in the suite (`float32`).

Common columns:

| Column | Type | Description |
|---|---|---|
| `data_id` | string | Dataset identifier (from `DataSourceInformation.id`). |
| `data_type` | string | `to_benchmark` (the model), `reference`, or `other`. |
| *(coords)* | varies | Diagnostic-specific coordinate columns (below). |
| *(vars)* | float | One column per variable `id`; `NaN` where a variable has no data. |

Coordinate columns by diagnostic:

| Diagnostic | Coordinate columns |
|---|---|
| `Map`, `TrendMap`, `LandMap`, `SshGradient` | `latitude`, `longitude` |
| `ZonalLine`, `OceanHeatTransportZonal` | `latitude` |
| `ZonalProfileAirPressure` | `air_pressure`, `latitude` |
| `DepthProfile`, `AMOCDepthProfile` | `depth` |
| Time series, `Nino34`, `AMOCTimeSeries`, `ACCTransportZonalTransect` and the other yearly or monthly indices | `time` |
| `AnnualCycle`, `LandTotalAnnualCycle`, `SeaIceAreaAnnualCycle`, `SeaIceExtentAnnualCycle` | `month_number` (1–12) |
| `AnnualCycleSpatialDistribution`, `LandAnnualCycleSpatialDistribution` | none (metrics only) |
| `DiurnalCycle` | `hour` |
| `Hovmoller` | `time`, `longitude` |
| `QBO` | `time`, `air_pressure` |
| `Histogram` | none; per variable `id` the bin centres in `<id>` and the density in `density_<id>` |
| `MSUTemperature` | `time`; columns `tlt`, `tmt` (also `latitude`, `longitude` with `spatial: gridded`) |
| `InversionStrength` | `time`; columns `eis`, `lts` (also `latitude`, `longitude` when gridded) |
| `PrecipitationStatistics` | `time`; one column per `<variable id>_<statistic>_<season>` (not one column per variable `id`) |

Rows that are all-`NaN` across every variable column are dropped.

## `metrics` (all diagnostics)

| Column | Type | Description |
|---|---|---|
| `var_id` | string | Variable identifier. |
| `weighted_rmse` | float | Weighted root-mean-square error. |
| `weighted_pearsonr` | float | Weighted Pearson correlation. |
| `weighted_emd` | float | Weighted Earth mover's distance. |
| `data_id` | string | Dataset this metric applies to. |
| `reference_data_id` | string | Reference dataset used for the comparison. |

One row per `(data_id, var_id, reference_data_id)`. Different variables use
different references (e.g. ERA5 for temperature, CERES-EBAF for radiation, GPCP
for precipitation), and `other` datasets get metric rows too.

## `variables` (all diagnostics)

Metadata for each variable in the diagnostic: `id`, `var_name`, `frequency`,
`vertical_level`, spatial bounds (`min_lat`/`max_lat`/`min_lon`/`max_lon`),
`landsea_mask`, `ar6_regions_mask`, `timerange`, `units`, `anomaly`,
`coordinates`, `derived`, `long_name`, `realm`, `standard_name`,
`cmip6_table_id`. See [Variables & coordinates](variables.md) for the source
metadata. The `units` are those of the diagnostic's output. They differ from the
input if the diagnostic computes another quantity (e.g. `Sv` or `degrees_north`
from a velocity).

## `data_sources` (all diagnostics)

Provenance for every dataset used — the benchmarked model plus all reference and
`other` datasets:

| Column | Type | Description |
|---|---|---|
| `id` | string | Auto-generated identifier. |
| `name` | string | Dataset name (e.g. `ERA5`, `GPCP`, `MPI-ESM1-2-LR`). |
| `category` | string | e.g. `reanalysis`, `observation`, `CMIP6`. |
| `institute` | string | Institute (for model runs). |
| `exp` | string | Experiment (e.g. `historical`). |
| `variant` | string | Variant label (e.g. `r1i1p1f1`). |
| `references` | string | Space-separated reference URLs. |

## `climateeval_provenance`

Written by every `Suite.get_database` call; with `append=True` (or after
`scripts/merge_tier_dbs.py`) it holds one run per call. Databases written by
older versions do not have it. Recording is best effort: a failure is logged as
a warning and never aborts the evaluation. All times are UTC.

### `runs` (one row per run)

| Column | Type | Description |
|---|---|---|
| `run_id` | string | Unique identifier (UUID). |
| `start_time`, `end_time` | timestamp | `end_time` is null if the run was killed. |
| `status` | string | `completed` or `failed`. A run is `failed` until it completes, so killed runs are, too. |
| `data_id` | string | The benchmarked dataset (`data_id` of the diagnostic tables). |
| `climateeval_version` | string | Package version. |
| `git_commit` | string | Commit of the ClimateEval checkout, else the value of `CLIMATEEVAL_GIT_COMMIT` (for containers), else null. |
| `git_dirty` | boolean | Whether the checkout had uncommitted changes; null without a checkout. |
| `python_version`, `esmvalcore_version`, `esmvaltool_version`, `iris_version`, `numpy_version`, `ibis_version` | string | Versions of the environment. |
| `suite_name` | string | Suite name. |
| `suite_sha256` | string | SHA256 of the suite YAML file. |
| `diagnostic_kwargs` | string | JSON: per diagnostic, the settings of the suite merged with the `diagnostic_kwargs` of the `Suite`. |
| `variable_kwargs` | string | JSON: per diagnostic, the variables of the suite merged with the `variable_kwargs` of the `Suite`. Empty for complex diagnostics, which define their variables in code. |

### `inputs` (one row per file and use)

| Column | Type | Description |
|---|---|---|
| `run_id` | string | Run that loaded the file. |
| `diagnostic` | string | Diagnostic that loaded the file; null for the benchmarked data, which all diagnostics share. |
| `data_source_id` | string | `id` of the data source, or `data_id` of the run for the benchmarked data. |
| `variable` | string | Variable `id` the file was loaded for; for the benchmarked data the `variable_id` attribute of the file, if present. |
| `path` | string | Absolute path; null if the benchmarked data was passed without `input_files`. |
| `size` | int | Size in bytes. |
| `modification_time` | timestamp | Modification time. |
| `tracking_id` | string | `tracking_id` attribute of the file, if present. |
| `fingerprint` | string | Fingerprint used by `climateeval verify`. |
| `fingerprint_method` | string | `size-mtime` (default) or `sha256`. |

The table contains absolute paths, so think twice before you publish a
database. Reports only show version, commit and run time.
