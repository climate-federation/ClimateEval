#!/bin/bash
#SBATCH --job-name=climateeval_showcase
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=showcase_%j.out
#
# Run the shipped suites of all tiers on DKRZ Levante, several at a time.
# Submit from the repository root:  sbatch --account=<acct> scripts/submit_showcase.sh
# PYTHON and CLIMATEEVAL_RESULTS_DIR can be set to override the defaults.
set -euo pipefail

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
cd "${SLURM_SUBMIT_DIR:-$PWD}"
PYTHON="${PYTHON:-$PWD/.pixi/envs/default/bin/python}"
export PATH="$(dirname "$PYTHON"):$PATH" PYTHONPATH="$PWD/src"
export CLIMATEEVAL_RESULTS_DIR="${CLIMATEEVAL_RESULTS_DIR:-$PWD/showcase_output}"
mkdir -p "$CLIMATEEVAL_RESULTS_DIR/logs"

# A failed suite must not stop the others
"$PYTHON" scripts/showcase_all_tiers.py --list | xargs -P "${JOBS:-8}" -I{} sh -c \
    '"$0" scripts/showcase_all_tiers.py --skip-existing --suite {} > "$CLIMATEEVAL_RESULTS_DIR/logs/{}.log" 2>&1 || echo "{} failed"' \
    "$PYTHON"
ls -la "$CLIMATEEVAL_RESULTS_DIR"/*.ddb
