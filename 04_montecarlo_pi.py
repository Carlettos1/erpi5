#!/usr/bin/env python3
import argparse, os, time, random
from common.timers import timer
from common.parallel_tools import map_chunks

def hits(m:int) -> int:
    h = 0
    rnd = random.Random()  # cada proceso tendrá su propio RNG
    for _ in range(m):
        x, y = rnd.random(), rnd.random()
        if x*x + y*y <= 1.0:
            h += 1
    return h

def run_serial(n:int):
    with timer(f"pi_serial n={n}"):
        h = hits(n)
    return 4.0*h/n

def run_parallel(n:int, workers=None):
    with timer(f"pi_parallel n={n}"):
        parts = map_chunks(hits, n, workers)
        h = sum(parts)
    return 4.0*h/n

def main():
    ap = argparse.ArgumentParser(description="Monte Carlo para pi — benchmark")
    ap.add_argument("--mode", choices=["serial","parallel"], default="serial")
    ap.add_argument("--n", type=int, default=20_000_000)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "serial":
        p = run_serial(args.n)
    else:
        p = run_parallel(args.n, workers=(args.workers or None))
    print(f"pi ≈ {p:.6f}")

if __name__ == "__main__":
    main()
