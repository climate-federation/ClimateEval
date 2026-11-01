#!/bin/bash
#SBATCH --job-name=ocean_make
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --account=bb1596
#SBATCH --output=ocean_make_%j.out
python make_report.py ./ocean_results --model MPI-ESM1-2-LR --out ocean_report.html
