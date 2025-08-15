#!/bin/bash
#SBATCH -J brazo
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:20:00
#SBATCH -o brazo.out

source ./venv/bin/activate

srun python3 03_brazo_robotico.py --mode parallel --workers 32 --size 200000
