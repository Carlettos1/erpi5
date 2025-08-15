# Proyectos para benchmark en clúster

Siete proyectos listos para ejecutar en PC o clúster. Cada uno permite medir tiempos y comparar ejecución **serial vs. paralela** (cuando aplica) o configuraciones (por ejemplo, lotes y épocas en TensorFlow).

## Estructura
- `01_ecg_filtrado.py` — Señal biomédica sintética + filtrado (moving average y FFT low-pass).
- `02_ondas_fdtd.py` — Esquema tipo onda 2D (benchmark por carga).
- `03_brazo_robotico.py` — IK de 2 eslabones para muchos puntos objetivo.
- `04_montecarlo_pi.py` — Estimación de π por Monte Carlo, serial y paralelo.
- `05_difusion_2d.py` — Ecuación de difusión 2D, serial y paralelo (por carga).
- `06_cnn_imagenes.py` — CNN pequeña (TensorFlow) con MNIST o datos sintéticos.
- `07_particulas.py` — N-body O(N^2) (serial) y benchmark paralelo por carga.
- `common/timers.py` — Context manager para medir tiempo.
- `common/parallel_tools.py` — Utilidades simples para procesos.

## Requisitos
- Python 3.10+
- `numpy`, `matplotlib` (solo para algunos gráficos)
- `tensorflow` (opcional, solo para `06_cnn_imagenes.py`)
- En clúster con Slurm: `srun` / `sbatch` disponibles

## Ejecución local (ejemplos)
```bash
# Serial
python3 04_montecarlo_pi.py --mode serial --n 10000000

# Paralelo (usa todos los cores por defecto)
python3 04_montecarlo_pi.py --mode parallel --n 20000000 --workers 8

# CNN con TensorFlow (MNIST; si falla, usa --synthetic)
python3 06_cnn_imagenes.py --epochs 3 --batch 256
```

## Slurm (ejemplos)
Archivo `run_pi.sbatch`:
```bash
#!/bin/bash
#SBATCH -J pi-bench
#SBATCH -N 1
#SBATCH -c 32
#SBATCH -t 00:10:00
#SBATCH -o pi.out

module load python  # si aplica a tu clúster
srun python3 04_montecarlo_pi.py --mode parallel --n 200000000 --workers 32
```

Archivo `run_cnn.sbatch` (si hay GPU):
```bash
#!/bin/bash
#SBATCH -J cnn
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH -t 00:20:00
#SBATCH -o cnn.out

module load python  # y TensorFlow-GPU si aplica
srun python3 06_cnn_imagenes.py --epochs 5 --batch 512
```

## Notas de benchmarking
- Corre cada caso 3 veces y reporta promedio y desviación estándar.
- Aumenta gradualmente tamaño de problema (`--n`, `--size`, `--steps`).
- En paralelo, prueba distintos `--workers` (p.ej., 2, 4, 8, 16, ...).
- Para TensorFlow, compara distintos `--batch` y `--epochs`.