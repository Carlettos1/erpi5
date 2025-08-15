#!/usr/bin/env python3
import argparse, os
import numpy as np
from common.timers import timer
from common.parallel_tools import map_chunks

def step_wave(u, u_prev, c2, dt2_dx2, dt2_dy2):
    # u_t+1 = 2u_t - u_t-1 + c^2 * dt^2 * Laplaciano(u_t)
    # Laplaciano 2D con esquema 5 puntos
    up = np.empty_like(u)
    up[1:-1,1:-1] = (2*u[1:-1,1:-1] - u_prev[1:-1,1:-1] +
                     c2*((u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1])*dt2_dx2 +
                         (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2])*dt2_dy2))
    # Fronteras fijas (Dirichlet = 0)
    up[0,:]=0; up[-1,:]=0; up[:,0]=0; up[:,-1]=0
    return up

def run_serial(n=256, steps=200, c=1.0):
    dx = 1.0; dy=1.0; dt = 0.3
    dt2_dx2 = (dt*dt)/(dx*dx)
    dt2_dy2 = (dt*dt)/(dy*dy)
    c2 = c*c
    u_prev = np.zeros((n,n), dtype=np.float64)
    u = np.zeros_like(u_prev)
    # Pulso inicial en el centro
    u[n//2, n//2] = 1.0
    with timer("wave_2d_serial"):
        for _ in range(steps):
            u_next = step_wave(u, u_prev, c2, dt2_dx2, dt2_dy2)
            u_prev, u = u, u_next
    return u

def _worker_chunk(rows):
    # Trabaja 'rows' pasos para integrar un segmento ficticio (para medir paralelismo por carga)
    # Nota: paralelizar explícitamente una sola malla 2D con intercambio de bordes es más complejo;
    # aquí usamos trabajo independiente para fines de benchmark.
    n = 256; steps = rows; c=1.0
    dx = 1.0; dy=1.0; dt = 0.3
    dt2_dx2 = (dt*dt)/(dx*dx)
    dt2_dy2 = (dt*dt)/(dy*dy)
    c2 = c*c
    u_prev = np.zeros((n,n), dtype=np.float64)
    u = np.zeros_like(u_prev)
    u[n//2, n//2] = 1.0
    for _ in range(steps):
        u_next = (2*u - u_prev +
                  c2*((np.roll(u,1,0)-2*u+np.roll(u,-1,0))*dt2_dx2 +
                      (np.roll(u,1,1)-2*u+np.roll(u,-1,1))*dt2_dy2))
        # fijar bordes a 0
        u_next[0,:]=0; u_next[-1,:]=0; u_next[:,0]=0; u_next[:,-1]=0
        u_prev, u = u, u_next
    # devolver suma para no transferir matrices
    return float(u.sum())

def run_parallel(total_steps=800, workers=None):
    with timer(f"wave_2d_parallel total_steps={total_steps}"):
        parts = map_chunks(_worker_chunk, total_steps, workers)
    return sum(parts)

def main():
    ap = argparse.ArgumentParser(description="Simulación tipo onda 2D (benchmark)")
    ap.add_argument("--mode", choices=["serial","parallel"], default="serial")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "serial":
        run_serial(n=args.n, steps=args.steps)
    else:
        run_parallel(total_steps=args.steps, workers=(args.workers or None))

if __name__ == "__main__":
    main()