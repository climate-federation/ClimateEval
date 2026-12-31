# Installation

## Requirements

- **Python 3.12 or 3.13**.
- **[Pixi](https://pixi.prefix.dev/)** — ClimateEval is distributed as a Pixi
  project and its dependencies come from `conda-forge`. Supported platforms:
  `linux-64` and `osx-arm64`.
- A fair amount of memory and disk: ClimateEval builds on **ESMValTool /
  ESMValCore ≥ 2.15**, which pulls in the full geoscience stack (Iris, ESMPy,
  Cartopy, …). Preprocessing regrids and masks data on the fly.

Key runtime dependencies (installed automatically by Pixi):
`esmvalcore` / `esmvaltool`, `scitools-iris`, `ibis-framework` (with the DuckDB
backend), `intake-esgf`, `xarray`, `pandas ≥ 3`, `plotly`, `cdsapi`,
`cf-units`, `ncdata`, `loguru`, `pyyaml`.

ClimateEval is developed and run on **DKRZ Levante** (HPC), where the
observational references are already staged, but it installs anywhere Pixi and
conda-forge work.

## Install from source

```bash
git clone https://github.com/climate-federation/ClimateEval.git
cd ClimateEval
pixi install            # resolve and install everything
# or: pixi install --frozen   # faster; uses the committed pixi.lock as-is
```

Then work inside the Pixi environment — either open a shell in it:

```bash
pixi shell              # or: pixi shell --frozen
python examples/quickstart/example.py
```

or prefix individual commands with `pixi run`:

```bash
pixi run python report.py output.ddb
```

### Environments

The Pixi project defines several environments (feature combinations):

| Environment | Purpose |
|---|---|
| `default` | ESMValTool release + dev + test tools. What you normally use. |
| `esmvaltool-dev` | ESMValTool / ESMValCore installed from their `main` git branches. |
| `test-py312` | ESMValTool release pinned to Python 3.12. |
| `test-py313` | ESMValTool release pinned to Python 3.13. |

Select a non-default environment with `-e`:

```bash
pixi run -e esmvaltool-dev python examples/quickstart/example.py
pixi shell -e test-py313
```

## Containers

> The image is published with the first release. Until then,
> [build it from a checkout](#other-commands-and-building-the-image).

`ghcr.io/climate-federation/climateeval` contains ClimateEval and all its
dependencies from the committed `pixi.lock`, for `linux/amd64`. Use a version
tag such as `:1.2.3` for reproducible results; `:latest` is the latest release.
The arguments after the image are those of the `climateeval` command. The image
contains neither reference data nor credentials, so both have to be mounted.

### Docker

```bash
docker run --rm --user "$(id -u):$(id -g)" \
    -v "$PWD:/work" \
    -v /path/to/model:/model:ro \
    -v /path/to/references:/references \
    ghcr.io/climate-federation/climateeval:latest \
    benchmark /model --name MyModel --data-root /references
```

The results are written to the current directory, which is mounted as `/work`.
`--user` makes you the owner of the results; without it, the container runs as
the unprivileged user `climateeval` (user ID 1000).

- To download missing references (`--download`), mount the credentials as well,
  e.g. `-v ~/.cdsapirc:/cds/.cdsapirc:ro -e CDSAPI_RC=/cds/.cdsapirc`.
- To use the interactive report, `climateeval` has to run in the network of the
  host: `--network host` (Linux only).

### Apptainer (HPC)

```bash
apptainer pull climateeval.sif docker://ghcr.io/climate-federation/climateeval:latest
apptainer run --bind /work climateeval.sif \
    benchmark /work/path/to/model --data-root /work/path/to/references
```

Apptainer runs the read-only image as yourself, and mounts your home and the
current directory (depending on the configuration of the system). Bind all other
file systems you need with `--bind`. Set `APPTAINER_CACHEDIR` and
`APPTAINER_TMPDIR` to a directory with enough space if the home quota is small.

### Other commands and building the image

`climateeval-entrypoint` runs any command in the environment of the container:

```bash
docker run --rm -it --entrypoint climateeval-entrypoint IMAGE python
apptainer exec climateeval.sif climateeval-entrypoint python my_script.py
```

Build the image from a checkout with

```bash
docker build --build-arg GIT_COMMIT="$(git rev-parse HEAD)" -t climateeval .
docker/smoke_test.sh climateeval
```

`GIT_COMMIT` is available as `CLIMATEEVAL_GIT_COMMIT` in the container, where
there is no git checkout.

## Verify the install

```bash
pixi run python -c "from climateeval.suites import Suite; print('ClimateEval OK')"
```

To run the test suite, see [Contributing](contributing.md#tests).

## HPC notes (DKRZ Levante)

- Submit real runs to the **`compute`** partition (an exclusive node), not a
  login node. The `shared` partition's thread/PID cgroup limit can make
  preprocessing fail with `can't start new thread`.
- Cap the BLAS/threading pools so libraries don't size themselves to the whole
  node:
  ```bash
  export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
  ```
- SLURM templates: [`examples/ocean/run.slurm`](../examples/ocean/run.slurm),
  [`examples/legoesm/run.slurm`](../examples/legoesm/run.slurm), and
  [`scripts/submit_cmip6_historical.sh`](../scripts/submit_cmip6_historical.sh)
  (a job array).

## Troubleshooting

- **Missing reference data.** Diagnostics compare against observational
  references. Point ClimateEval at your staged references with the
  `data_root_dir` diagnostic kwarg (see [Data sources](data-sources.md)), or set
  `download_missing_data=True` to fetch what's missing. Use
  `fail_on_missing_data=False` to skip a missing reference instead of erroring.
- **Downloads need credentials.** ERA5 and other CDS-hosted data are fetched via
  `cdsapi`, which needs a `~/.cdsapirc` with your CDS API key. ESGF data is
  discovered/fetched via `intake-esgf`.
- **`can't start new thread`.** You are on a thread-limited partition — use the
  `compute` partition and cap the thread env vars (see HPC notes above).
- **Derived variables + data source generators.** Data source *generators* do
  not yet work with `derived: true` variables
  ([ESMValCore#2769](https://github.com/ESMValGroup/ESMValCore/issues/2769)).
- **No ESMValTool config needed.** ClimateEval sets up its own ESMValCore
  configuration at runtime; you do not need an `~/.config/esmvaltool` file.
