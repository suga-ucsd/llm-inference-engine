# utils/profiler.py
import time
from contextlib import contextmanager

@contextmanager
def timer(tag="elapsed"):
    start = time.time()
    yield lambda: (time.time() - start)
    end = time.time()
    # you can print or log externally
    print(f"[TIMER] {tag}: {end - start:.4f}s")

