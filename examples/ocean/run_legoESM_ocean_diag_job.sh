#!/bin/bash
#SBATCH --job-name=legoesm_ocean_diag
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --time=02:00:00
#SBATCH --account=bb1596
# Slurm's own log (its folder must exist before submitting). The full output
# of each run is also copied to <run folder>/job.log, see below.
#SBATCH --output=/work/bb1596/a270254/ClimateEval/examples/ocean/ocean_results/logs/legoesm_ocean_diag_%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=mareike.mammes@uni-tuebingen.de
#
# Runs the ClimateEval ocean diagnostics on the legoESM OMIP run
# (run_legoESM_ocean_diag.py). The model file, year mapping and calendar are
# set in legoesm_loader.py.
#
# Use the `compute` partition (exclusive node): the `shared` partition's
# thread/PID cgroup limit can make the preprocessing fail with
# "can't start new thread".
#
# Every run writes into its own new folder,
#   ocean_results/<date>_<time>_legoESM_job<SLURM_JOB_ID>/
# together with a copy of the code that was used (code/) and provenance.txt.
set -eu

# Cap the BLAS/threading so libraries don't try to size pools to the whole node.
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export MKL_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export DASK_NUM_WORKERS=8

REPO=/work/bb1596/a270254/ClimateEval
SCRIPT=$REPO/examples/ocean/run_legoESM_ocean_diag.py
LOADER=$REPO/examples/ocean/legoesm_loader.py

export CLIMATEEVAL_DATA_ROOT=$REPO/examples/ocean/climateeval_input

# --- One new folder per run ---
RUN_DIR=$REPO/examples/ocean/ocean_results/$(date +%Y-%m-%d_%H%M)_legoESM_job${SLURM_JOB_ID:-local}
mkdir -p "$RUN_DIR/code"
export CLIMATEEVAL_RESULTS_DIR=$RUN_DIR

# Copy everything this job prints into the run folder as well.
exec > >(tee -a "$RUN_DIR/job.log") 2>&1
echo "Run folder: $RUN_DIR"

# --- Provenance: which code was used ---
# Failures here are logged but never stop the run.
{
  cp "$SCRIPT" "$RUN_DIR/code/"                  # run script (not tracked by git)
  cp "$LOADER" "$RUN_DIR/code/"                  # model file path, year mapping, calendar
  cp -r "$REPO/examples/ocean/suites" "$RUN_DIR/code/"   # local suite copies (WOA)
  cp "$0" "$RUN_DIR/code/job_script.sh"          # this job script, as submitted
  git -C "$REPO" diff HEAD > "$RUN_DIR/code/uncommitted_changes.diff"
} || echo "WARNING: could not copy all code into $RUN_DIR/code"

{
  echo "date:        $(date -Is)"
  echo "host:        $(hostname)"
  echo "slurm job:   ${SLURM_JOB_ID:-none}"
  echo "run script:  $SCRIPT"
  echo "data root:   $CLIMATEEVAL_DATA_ROOT"
  echo "ORAS5 raw:   ${CLIMATEEVAL_ORAS5_RAW_DIR:-(default set in the run script)}"
  echo "git branch:  $(git -C "$REPO" branch --show-current)"
  echo "git commit:  $(git -C "$REPO" rev-parse HEAD)"
  echo "python:      $(which python)"
  # Read versions from package metadata (importing the packages is slow).
  python -c "from importlib.metadata import version as v
for p in ('climateeval', 'esmvalcore', 'scitools-iris'):
    print(f'{p + \":\":15s}{v(p)}')"
  echo
  echo "legoESM settings (legoesm_loader.py):"
  grep -E "^(LEGOESM_FILE|FIRST_MODEL_YEAR|CALENDAR) *=" "$LOADER"
  model_file=$(sed -nE 's/^LEGOESM_FILE *= *"(.*)"/\1/p' "$LOADER")
  echo "model file:  $(ls -l --time-style=+%F_%T "$model_file" 2>&1)"
  echo
  echo "uncommitted / untracked files:"
  git -C "$REPO" status --short
} > "$RUN_DIR/provenance.txt" 2>&1 || echo "WARNING: provenance.txt may be incomplete"

cd "$RUN_DIR"
python -u "$SCRIPT"
