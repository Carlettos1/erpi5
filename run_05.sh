#!/bin/bash
#SBATCH -J difusion
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o difusion.out

source ./venv/bin/activate

srun python3 05_difusion_2d.py --mode parallel --workers 32 --n 4096 --steps 4000
