#!/bin/bash
#SBATCH -J particles
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o particles.out

source ./venv/bin/activate

srun python3 07_particulas.py --mode parallel --n 5000 --steps 100
