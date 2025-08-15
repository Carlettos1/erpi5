#!/bin/bash
#SBATCH -J cnn
#SBATCH -N 1
#SBATCH -c 44
#SBATCH -t 00:20:00
#SBATCH -o cnn.out

source ./venv/bin/activate

srun python3 06_cnn_imagenes.py --epochs 3 --batch 256
