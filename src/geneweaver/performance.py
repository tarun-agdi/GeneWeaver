"""
Basic execution performance summary utilities for GeneWeaver.

Measures wall-clock execution time and candidate throughput around the existing
unified engine without altering alignment logic or making benchmark claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional, Union

from geneweaver.engine import SearchResult, run_fasta_search, run_search
from geneweaver.gpu_alignment import is_cuda_available, is_torch_available

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

__all__ = [
    "PerformanceSummary",
    "TimedSearchResult",
    "compute_throughput",
    "run_timed_search",
    "run_timed_fasta_search",
]


@dataclass(frozen=True)
class PerformanceSummary:
    """Wall-clock execution summary for a single GeneWeaver search run."""

    elapsed_seconds: float
    requested_backend: str
    actual_backend: str
    device: str
    used_fallback: bool
    candidates_processed: int
    candidates_per_second: Optional[float]
    cuda_synchronized: bool
    timing_note: str


@dataclass(frozen=True)
class TimedSearchResult:
    """Pairs a ``SearchResult`` with its ``PerformanceSummary``."""

    search_result: SearchResult
    summary: PerformanceSummary


def compute_throughput(
    candidate_count: int, elapsed_seconds: float
) -> Optional[float]:
    """Compute candidates per second when both count and duration are positive."""
    if candidate_count <= 0 or elapsed_seconds <= 0.0:
        return None
    return candidate_count / elapsed_seconds


def _synchronize_cuda_if_active(actual_backend: str) -> bool:
    """Synchronize CUDA stream when GPU execution used real PyTorch CUDA."""
    if actual_backend == "gpu" and is_torch_available() and is_cuda_available():
        torch.cuda.synchronize()
        return True
    return False


def _build_timing_note(
    actual_backend: str, used_fallback: bool, cuda_synchronized: bool
) -> str:
    if actual_backend == "gpu":
        if cuda_synchronized:
            return (
                "End-to-end wall-clock time including CUDA synchronization "
                "(single-run summary, not a formal benchmark)."
            )
        return (
            "Wall-clock time without CUDA hardware synchronization; "
            "do not treat as accurate GPU hardware timing."
        )
    if used_fallback:
        return "GPU requested without CUDA; executed on CPU fallback."
    return "CPU wall-clock execution time (single-run summary)."


def _build_summary(
    search_result: SearchResult,
    elapsed_seconds: float,
    cuda_synchronized: bool,
) -> PerformanceSummary:
    safe_elapsed = max(0.0, elapsed_seconds)
    count = len(search_result.results)
    throughput = compute_throughput(count, safe_elapsed)
    note = _build_timing_note(
        actual_backend=search_result.actual_backend,
        used_fallback=search_result.used_fallback,
        cuda_synchronized=cuda_synchronized,
    )
    return PerformanceSummary(
        elapsed_seconds=safe_elapsed,
        requested_backend=search_result.requested_backend,
        actual_backend=search_result.actual_backend,
        device=search_result.device,
        used_fallback=search_result.used_fallback,
        candidates_processed=count,
        candidates_per_second=throughput,
        cuda_synchronized=cuda_synchronized,
        timing_note=note,
    )


def run_timed_search(
    guide: str,
    sequence: str,
    sequence_id: str = "seq",
    backend: str = "auto",
    strands: str = "+-",
    sort_by_coordinate: bool = False,
    batch_size: int = 1024,
    allow_cpu_fallback: bool = True,
    max_mismatches: Optional[int] = None,
) -> TimedSearchResult:
    """Execute ``run_search`` and return results with a ``PerformanceSummary``."""
    start = time.perf_counter()
    search_result = run_search(
        guide=guide,
        sequence=sequence,
        sequence_id=sequence_id,
        backend=backend,
        strands=strands,
        sort_by_coordinate=sort_by_coordinate,
        batch_size=batch_size,
        allow_cpu_fallback=allow_cpu_fallback,
        max_mismatches=max_mismatches,
    )
    cuda_synced = _synchronize_cuda_if_active(search_result.actual_backend)
    elapsed = time.perf_counter() - start
    return TimedSearchResult(
        search_result=search_result,
        summary=_build_summary(search_result, elapsed, cuda_synced),
    )


def run_timed_fasta_search(
    guide: str,
    fasta_path: Union[str, Path],
    backend: str = "auto",
    strands: str = "+-",
    sort_by_coordinate: bool = False,
    batch_size: int = 1024,
    allow_cpu_fallback: bool = True,
    max_mismatches: Optional[int] = None,
) -> TimedSearchResult:
    """Execute ``run_fasta_search`` and return results with a ``PerformanceSummary``."""
    start = time.perf_counter()
    search_result = run_fasta_search(
        guide=guide,
        fasta_path=fasta_path,
        backend=backend,
        strands=strands,
        sort_by_coordinate=sort_by_coordinate,
        batch_size=batch_size,
        allow_cpu_fallback=allow_cpu_fallback,
        max_mismatches=max_mismatches,
    )
    cuda_synced = _synchronize_cuda_if_active(search_result.actual_backend)
    elapsed = time.perf_counter() - start
    return TimedSearchResult(
        search_result=search_result,
        summary=_build_summary(search_result, elapsed, cuda_synced),
    )
