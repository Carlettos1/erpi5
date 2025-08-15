#!/usr/bin/env python3
import argparse, numpy as np
from common.timers import timer
from common.parallel_tools import map_chunks

def step_diff(u, alpha=0.1):
    up = np.empty_like(u)
    up[1:-1,1:-1] = (u[1:-1,1:-1] + alpha*(u[2:,1:-1] + u[:-2,1:-1] +
                          u[1:-1,2:] + u[1:-1,:-2] - 4*u[1:-1,1:-1]))
    up[0,:]=0; up[-1,:]=0; up[:,0]=0; up[:,-1]=0
    return up

def run_serial(n=1024, steps=200):
    u = np.zeros((n,n), dtype=np.float64)
    u[n//2-10:n//2+10, n//2-10:n//2+10] = 1.0
    with timer(f"diffusion_serial n={n} steps={steps}"):
        for _ in range(steps):
            u = step_diff(u, alpha=0.2)
    return u

def _worker(steps:int):
    n = 512
    u = np.zeros((n,n), dtype=np.float64)
    u[n//2-5:n//2+5, n//2-5:n//2+5] = 1.0
    for _ in range(steps):
        u = step_diff(u, alpha=0.2)
    return float(u.sum())

def run_parallel(total_steps=800, workers=None):
    with timer(f"diffusion_parallel total_steps={total_steps}"):
        parts = map_chunks(_worker, total_steps, workers)
    return sum(parts)

def main():
    ap = argparse.ArgumentParser(description="Difusión 2D — benchmark")
    ap.add_argument("--mode", choices=["serial","parallel"], default="serial")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "serial":
        run_serial(n=args.n, steps=args.steps)
    else:
        run_parallel(total_steps=args.steps, workers=(args.workers or None))

if __name__ == "__main__":
    main()