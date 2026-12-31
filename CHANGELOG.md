# Changelog

Notable changes of ClimateEval. The numbers refer to the
[pull requests](https://github.com/climate-federation/ClimateEval/pulls?q=is%3Apr);
the versions follow [Semantic Versioning](https://semver.org/).

## Unreleased

This will be the first release. It contains everything developed since April
2026.

### Evaluation framework

- Suites of diagnostics defined in YAML files, with "simple" diagnostics
  (one dataset compared to a reference) and "complex" diagnostics (arbitrary
  combinations of datasets).
- Preprocessing based on ESMValCore, including derived variables, regional
  masks, vertical levels and anomalies.
- Results in a DuckDB database with raw output, metrics, variables and data
  sources of each diagnostic; append mode to collect several models in one
  database (#22).
- Provenance of every run and its input files in the database, and
  `climateeval verify` to check that the files have not changed (#83).
- Separate or clipped time ranges for references, and the `grid` option (#76).
- Shipped suites organized in three tiers of increasing complexity (#14).

### Command line

- `climateeval` command with the subcommands `benchmark` and `report` (#31),
  `check` to validate model output, and `suites list`.
- Loader for single files, flat directories and CMOR directory trees.
- `--share` to publish HTML reports to DKRZ Swift object storage.

### Diagnostics

- Maps, zonal means and profiles, time series, annual and diurnal cycles,
  histograms, and equilibrium climate sensitivity.
- QBO, transformed Eulerian mean and Hovmöller diagnostics (#12).
- Ocean, sea-ice, AMOC and ocean heat content diagnostics (#11), Antarctic
  Circumpolar Current transport, Gulf Stream and ocean heat transport (#34),
  and sea-ice extent (#47).
- Ocean depth profiles, trend maps, the overturning profile and the heat
  transport at the RAPID array, and separate 2-D, 3-D, ACC and AMOC parts of
  the ocean suite (#59).
- Forced response and meridional heat transport (#35), energy budget and
  thermodynamic covariances (#50), dynamics and coupled variability (#51), and
  effective radiative forcing (#52).
- Chlorophyll evaluation (#5) and its coupling to physical drivers (#67).
- Land suite `Tier2_land_monthly`, starting with gross primary production
  (#73).
- Hadley cell edge, eddy-driven jet latitude, Walker circulation strength,
  MSU-equivalent temperatures, inversion strength and daily precipitation
  statistics (#76).

### Data sources

- Reanalyses, satellite and in-situ observations, and CMIP6 models, which are
  downloaded automatically where possible.
- Daily ERA5 data (#54), ERA5 geopotential height and skin temperature (#48).
- Surface temperature: GISTEMP, Berkeley Earth, NOAAGlobalTemp and CRU TS
  (#49).
- HadEX3 extremes indices and ESA CCI sea ice (#53).
- CMIP6 generators for multi-member historical and historical + SSP2-4.5
  (#44), and for hist-aer, amip, amip-4xCO2 and the PMIP4 time slices (#45).
- Local CMOR directories as reference data (#55).
- Locally staged observations for AMIP-style comparisons, further CMIP6 AMIP
  and RFMIP experiments, ERA5 shortwave fluxes and sea-level pressure, and the
  published cloud radiative effect of CERES-EBAF (#76).
- Daily ERA5 precipitation from the ERA5 pool of DKRZ, and local raw data for data
  sources with an ESMValTool CMORizer (`CLIMATEEVAL_RAWOBS_DIR`).

### Report

- Interactive HTML report with a local server (#10), portable HTML files, and
  a leaderboard (scoring metric improved in #37).
- Static figures for all figure types (#27, #29) and an overall portrait plot
  (#28).
- Model-first map layout, named references and a map sheet for papers (#56,
  #57).
- Redesign with dark mode and leaderboard fixes (#65).
- The server builds only the requested figure, and draws the first 10 comparison
  datasets of maps, zonal profiles and Hovmöller diagrams until all are requested.

### Fixed

- Loading of CMIP6 files with inconsistent metadata, found in runs with the
  real CMIP6 ensemble (#58).
- CMIP6 table of daily variables that are only available in `CFday` (#66).
- Defects of the ACC, Gulf Stream, Hovmöller, CMORizer, ECS and TEM code found
  by new unit tests (#70), and of the CMORizer data sources, the land suite and
  the report (#85).
- Ocean depth profiles counted land as water for data on regular grids; the
  `variables` table and the report named the units of the input instead of those
  of the output; the scoreboard of a single model had reversed colours;
  the bars of scalar figures did not start at zero; and
  loading many monthly ORAS5 files took hours.
- `PrecipitationBuoyancy` paired the levels of the column with the wrong
  pressures, which changed the slope by a factor of about 4. Model and
  observations are now compared over the same months and pressure levels, by
  default for 1983-2014 (#71).
- `PrecipitationStatistics` rejected daily data with a time in hours, such as ERA5.

### Packaging

- Container image for Docker and Apptainer.
- ESMValCore 2.15 or later is required; it derives the ocean heat content.
