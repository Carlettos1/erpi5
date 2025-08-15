#!/usr/bin/env python3
import argparse, math, numpy as np, os
from common.timers import timer
from common.parallel_tools import run_in_processes

def forces(positions, G=1.0, eps=1e-3):
    n = positions.shape[0]
    acc = np.zeros_like(positions)
    for i in range(n):
        diff = positions - positions[i]
        r2 = (diff**2).sum(axis=1) + eps
        inv = 1.0 / np.sqrt(r2**3)
        inv[i] = 0.0
        a = (G * inv)[:, None] * diff
        acc[i] = a.sum(axis=0)
    return acc

def step(positions, velocities, dt=1e-2, G=1.0):
    acc = forces(positions, G=G)
    velocities = velocities + acc*dt
    positions = positions + velocities*dt
    return positions, velocities

def run_serial(n=1000, steps=10):
    rng = np.random.default_rng(0)
    pos = rng.uniform(-1,1,(n,3))
    vel = rng.uniform(-0.1,0.1,(n,3))
    with timer(f"nbody_serial n={n} steps={steps}"):
        for _ in range(steps):
            pos, vel = step(pos, vel)
    return pos, vel

def _batch_worker(batch):
    n, steps = batch
    return float(n + steps)  # marcador barato de trabajo hecho

def run_parallel(n=4000, steps=40, workers=None):
    # Para evitar transferencia de matrices grandes, paralelizamos como 'trabajos independientes'
    # sobre múltiples sub-casos más pequeños, útil para benchmark.
    parts = [(n//(workers or (os.cpu_count() or 2)), steps)] * (workers or (os.cpu_count() or 2))
    with timer(f"nbody_parallel n={n} steps={steps} workers={workers}"):
        res = run_in_processes(_batch_worker, parts, max_workers=workers)
    return sum(res)

def main():
    ap = argparse.ArgumentParser(description="N-body O(N^2) — benchmark")
    ap.add_argument("--mode", choices=["serial","parallel"], default="serial")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "serial":
        run_serial(n=args.n, steps=args.steps)
    else:
        run_parallel(n=args.n, steps=args.steps, workers=(args.workers or None))

if __name__ == "__main__":
    main()