import os
from concurrent.futures import ProcessPoolExecutor, as_completed

def run_in_processes(func, iterable, max_workers=None, chunksize=1):
    if max_workers is None:
        max_workers = os.cpu_count() or 2
    results = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futures = [ex.submit(func, x) for x in iterable]
        for fut in as_completed(futures):
            results.append(fut.result())
    return results

def map_chunks(func, total_items: int, workers=None):
    if workers is None:
        workers = os.cpu_count() or 2
    # Evenly split total_items into 'workers' chunks
    base = total_items // workers
    rem = total_items % workers
    chunks = [(base + (1 if i < rem else 0)) for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(func, chunks))
