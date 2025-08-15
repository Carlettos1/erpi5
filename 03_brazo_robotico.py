#!/usr/bin/env python3
import argparse, math, csv, os
from common.timers import timer
from common.parallel_tools import run_in_processes

# Cinemática inversa de 2 eslabones en plano (L1, L2). Muchos targets => buen benchmark.
def ik_2link(target):
    L1, L2 = 1.0, 1.0
    x, y = target
    r2 = x*x + y*y
    c2 = (r2 - L1*L1 - L2*L2)/(2*L1*L2)
    c2 = max(-1.0, min(1.0, c2))
    s2 = math.sqrt(max(0.0, 1.0 - c2*c2))
    theta2 = math.atan2(s2, c2)  # codo arriba
    k1 = L1 + L2*c2
    k2 = L2*s2
    theta1 = math.atan2(y, x) - math.atan2(k2, k1)
    return (theta1, theta2)

def run_serial(size=2_000_000, out_csv="03_brazo_solutions.csv"):
    # Objetivos sobre un círculo de radio ~1.8
    import random
    rng = random.Random(123)
    targets = [(1.8*math.cos(2*math.pi*rng.random()),
                1.8*math.sin(2*math.pi*rng.random())) for _ in range(size)]
    with timer(f"ik_serial size={size}"):
        sols = [ik_2link(t) for t in targets]
    # Guardar una muestra pequeña
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["theta1","theta2"])
        for i in range(min(1000, len(sols))):
            w.writerow(sols[i])
    return sols

def run_parallel(size=2_000_000, workers=None):
    import random
    rng = random.Random(123)
    targets = [(1.8*math.cos(2*math.pi*rng.random()),
                1.8*math.sin(2*math.pi*rng.random())) for _ in range(size)]
    chunks =  (workers or os.cpu_count() or 2)
    step = size // chunks
    batches = [targets[i*step:(i+1)*step] for i in range(chunks)]
    if len(targets) % chunks:
        batches[-1].extend(targets[chunks*step:])
    with timer(f"ik_parallel size={size} workers={workers}"):
        parts = run_in_processes(gg_ff, batches, max_workers=workers)
    return sum((p for p in parts), [])

def gg_ff(B):
    return [ik_2link(t) for t in B]

def main():
    ap = argparse.ArgumentParser(description="Brazo robótico 2D — benchmark IK")
    ap.add_argument("--mode", choices=["serial","parallel"], default="serial")
    ap.add_argument("--size", type=int, default=2_000_00)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "serial":
        run_serial(size=args.size)
    else:
        run_parallel(size=args.size, workers=(args.workers or None))

if __name__ == "__main__":
    main()
