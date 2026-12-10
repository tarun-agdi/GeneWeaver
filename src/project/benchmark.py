"""Reusable timing helpers for GeneWeaver benchmarks."""
import statistics
import time


def benchmark_function(func, *args, repeats=5, warmup=1, **kwargs):
    if repeats < 1 or warmup < 0:
        raise ValueError("repeats must be >= 1 and warmup must be >= 0")

    for _ in range(warmup):
        func(*args, **kwargs)

    timings_ms = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        func(*args, **kwargs)
        elapsed = time.perf_counter_ns() - started
        timings_ms.append(elapsed / 1_000_000)

    return {
        "runs": repeats,
        "average_ms": statistics.mean(timings_ms),
        "median_ms": statistics.median(timings_ms),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
        "samples_ms": timings_ms,
    }


def calculate_speedup(cpu_ms: float, gpu_ms: float) -> float:
    if cpu_ms < 0 or gpu_ms <= 0:
        raise ValueError("CPU time must be >= 0 and GPU time must be > 0")
    return cpu_ms / gpu_ms
