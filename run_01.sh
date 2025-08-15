#!/bin/bash
#SBATCH -J ecg
#SBATCH -N 1
#SBATCH -c 1
#SBATCH -t 00:20:00
#SBATCH -o ecg.out

source ./venv/bin/activate

srun python3 01_ecg_filtrado.py --size 5000000 --plot
