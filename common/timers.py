import time
from contextlib import contextmanager

@contextmanager
def timer(label: str = ""):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        t1 = time.perf_counter()
        dt = t1 - t0
        if label:
            print(f"[TIMER] {label}: {dt:.6f} s")
        else:
            print(f"[TIMER] {dt:.6f} s")