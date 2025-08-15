#!/bin/bash
#SBATCH -J pi
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o pi.out

source ./venv/bin/activate

srun python3 04_montecarlo_pi.py --mode parallel --n 200000000 --workers 32
