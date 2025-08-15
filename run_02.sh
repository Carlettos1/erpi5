#!/bin/bash
#SBATCH -J fdtd
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o fdtd.out

source ./venv/bin/activate

srun python3 02_ondas_fdtd.py --mode parallel --workers 32 --n 2048 --steps 5000
