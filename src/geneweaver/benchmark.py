"""
Repeatable CPU vs. GPU benchmarking utilities for GeneWeaver.

Measures warm-up separately, records median timings across repeated runs,
separates host/device transfer time from CUDA compute time when CUDA is
available, and never fabricates GPU metrics when CUDA is unavailable.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Union

from geneweaver.alignment import DEFAULT_GUIDE_LENGTH, align_candidates_cpu, validate_guide_sequence
from geneweaver.gpu_alignment import (
    _encode_sequence,
    align_candidates_gpu,
    is_cuda_available,
    is_torch_available,
)
from geneweaver.models import CandidateResult

try:
    import torch
except ImportError:  # pragma: no cover - optional dependency
    torch = None  # type: ignore[assignment]

__all__ = [
    "BenchmarkRecord",
    "generate_synthetic_candidates",
    "run_benchmark_case",
    "run_benchmark_suite",
    "benchmark_records_to_json",
    "export_benchmark_to_json",
    "load_benchmark_records_from_json",
]


@dataclass(frozen=True)
class BenchmarkRecord:
    """Median benchmark metrics for one (input_size, batch_size) configuration."""

    input_size: int
    batch_size: int
    repeats: int
    warmup_runs: int
    cpu_median_seconds: float
    cpu_throughput_cps: Optional[float]
    gpu_available: bool
    gpu_device_name: Optional[str]
    gpu_compute_median_seconds: Optional[float]
    gpu_transfer_median_seconds: Optional[float]
    gpu_end_to_end_median_seconds: Optional[float]
    gpu_throughput_cps: Optional[float]
    speedup_compute: Optional[float]
    speedup_end_to_end: Optional[float]
    parity_verified: bool
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def generate_synthetic_candidates(
    count: int, guide: str = "ACGTACGTACGTACGTACGT"
) -> List[CandidateResult]:
    """Generate ``count`` deterministic synthetic 20-nt CandidateResult items."""
    if type(count) is not int or count < 0:
        raise ValueError(f"count must be a non-negative integer, got {count!r}")

    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    alt_base = {"A": "T", "T": "A", "C": "G", "G": "C"}

    # Build 4 deterministic variants (0, 1, 2, 3 mismatches)
    variants: List[str] = [norm_guide]
    for mm_count in (1, 2, 3):
        chars = list(norm_guide)
        for pos in range(mm_count):
            chars[pos] = alt_base[chars[pos]]
        variants.append("".join(chars))

    candidates: List[CandidateResult] = []
    for idx in range(count):
        start = idx * 25
        candidates.append(
            CandidateResult(
                sequence_id="synthetic_bench",
                coordinates=(start, start + 23),
                strand="+" if idx % 2 == 0 else "-",
                protospacer=variants[idx % len(variants)],
                pam="AGG",
                mismatch_count=0,
                mismatch_positions=(),
                score=0.0,
            )
        )
    return candidates


def _measure_gpu_batch_timings(
    guide_encoded: List[int],
    encoded_candidates: List[List[int]],
    expected_length: int,
    batch_size: int,
) -> tuple[float, float, float]:
    """Measure one full pass of CUDA transfer, compute, and end-to-end time."""
    total_transfer = 0.0
    total_compute = 0.0

    with torch.no_grad():
        t_g0 = time.perf_counter()
        guide_tensor = torch.tensor(guide_encoded, dtype=torch.uint8, device="cuda")
        torch.cuda.synchronize()
        total_transfer += time.perf_counter() - t_g0

        for start_idx in range(0, len(encoded_candidates), batch_size):
            batch = encoded_candidates[start_idx : start_idx + batch_size]

            t_h2d0 = time.perf_counter()
            cand_tensor = torch.tensor(batch, dtype=torch.uint8, device="cuda")
            torch.cuda.synchronize()
            total_transfer += time.perf_counter() - t_h2d0

            t_comp0 = time.perf_counter()
            mismatch_mask = cand_tensor != guide_tensor
            mismatch_counts = mismatch_mask.sum(dim=1)
            matches = expected_length - mismatch_counts
            scores = matches.to(torch.int64) - mismatch_counts.to(torch.int64)
            torch.cuda.synchronize()
            total_compute += time.perf_counter() - t_comp0

            t_d2h0 = time.perf_counter()
            _ = mismatch_mask.cpu().tolist()
            _ = mismatch_counts.cpu().tolist()
            _ = scores.cpu().tolist()
            total_transfer += time.perf_counter() - t_d2h0

    return total_transfer, total_compute, total_transfer + total_compute


def run_benchmark_case(
    guide: str,
    candidates: Sequence[CandidateResult],
    batch_size: int = 1024,
    repeats: int = 5,
    warmup_runs: int = 1,
) -> BenchmarkRecord:
    """Run repeatable CPU (and CUDA GPU when available) benchmarks on candidates."""
    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError(f"repeats must be a positive integer, got {repeats!r}")
    if type(warmup_runs) is not int or warmup_runs < 0:
        raise ValueError(f"warmup_runs must be a non-negative integer, got {warmup_runs!r}")

    cand_list = list(candidates)
    input_size = len(cand_list)

    # 1. CPU warm-up + timed repeats
    for _ in range(warmup_runs):
        align_candidates_cpu(norm_guide, cand_list)

    cpu_times: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        align_candidates_cpu(norm_guide, cand_list)
        cpu_times.append(time.perf_counter() - t0)

    cpu_median = statistics.median(cpu_times)
    cpu_cps = (input_size / cpu_median) if (input_size > 0 and cpu_median > 0.0) else None

    # 2. GPU CUDA warm-up + timed repeats (only when real CUDA is available)
    if is_cuda_available() and is_torch_available() and input_size > 0:
        guide_encoded = _encode_sequence(norm_guide)
        encoded_cands = [_encode_sequence(c.protospacer) for c in cand_list]
        device_name = torch.cuda.get_device_name(0)

        for _ in range(warmup_runs):
            _measure_gpu_batch_timings(
                guide_encoded, encoded_cands, DEFAULT_GUIDE_LENGTH, batch_size
            )

        transfer_times: List[float] = []
        compute_times: List[float] = []
        e2e_times: List[float] = []
        for _ in range(repeats):
            t_tr, t_cp, t_e2e = _measure_gpu_batch_timings(
                guide_encoded, encoded_cands, DEFAULT_GUIDE_LENGTH, batch_size
            )
            transfer_times.append(t_tr)
            compute_times.append(t_cp)
            e2e_times.append(t_e2e)

        gpu_tr_med = statistics.median(transfer_times)
        gpu_cp_med = statistics.median(compute_times)
        gpu_e2e_med = statistics.median(e2e_times)
        gpu_cps = (input_size / gpu_e2e_med) if gpu_e2e_med > 0.0 else None
        speedup_cp = (cpu_median / gpu_cp_med) if gpu_cp_med > 0.0 else None
        speedup_e2e = (cpu_median / gpu_e2e_med) if gpu_e2e_med > 0.0 else None

        cpu_out = align_candidates_cpu(norm_guide, cand_list)
        gpu_out = align_candidates_gpu(
            norm_guide, cand_list, batch_size=batch_size, device="cuda", allow_cpu_fallback=False
        )
        parity_ok = cpu_out == gpu_out
        if not parity_ok:
            raise RuntimeError("CPU and CUDA GPU outputs diverged during benchmark parity check.")

        notes = "Measured on CUDA GPU with torch.cuda.synchronize(); CPU/GPU parity verified."
        return BenchmarkRecord(
            input_size=input_size,
            batch_size=batch_size,
            repeats=repeats,
            warmup_runs=warmup_runs,
            cpu_median_seconds=cpu_median,
            cpu_throughput_cps=cpu_cps,
            gpu_available=True,
            gpu_device_name=device_name,
            gpu_compute_median_seconds=gpu_cp_med,
            gpu_transfer_median_seconds=gpu_tr_med,
            gpu_end_to_end_median_seconds=gpu_e2e_med,
            gpu_throughput_cps=gpu_cps,
            speedup_compute=speedup_cp,
            speedup_end_to_end=speedup_e2e,
            parity_verified=parity_ok,
            notes=notes,
        )

    notes = (
        "Empty candidate batch; no GPU work executed."
        if input_size == 0
        else "CUDA GPU unavailable in this environment; GPU timings omitted."
    )
    return BenchmarkRecord(
        input_size=input_size,
        batch_size=batch_size,
        repeats=repeats,
        warmup_runs=warmup_runs,
        cpu_median_seconds=cpu_median,
        cpu_throughput_cps=cpu_cps,
        gpu_available=False,
        gpu_device_name=None,
        gpu_compute_median_seconds=None,
        gpu_transfer_median_seconds=None,
        gpu_end_to_end_median_seconds=None,
        gpu_throughput_cps=None,
        speedup_compute=None,
        speedup_end_to_end=None,
        parity_verified=False,
        notes=notes,
    )


def run_benchmark_suite(
    guide: str = "ACGTACGTACGTACGTACGT",
    input_sizes: Sequence[int] = (100, 500, 2000),
    batch_sizes: Sequence[int] = (64, 256, 1024),
    repeats: int = 5,
    warmup_runs: int = 1,
) -> List[BenchmarkRecord]:
    """Run benchmarks across multiple candidate input sizes and batch sizes."""
    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    records: List[BenchmarkRecord] = []
    for size in input_sizes:
        cands = generate_synthetic_candidates(size, guide=norm_guide)
        for bs in batch_sizes:
            records.append(
                run_benchmark_case(
                    guide=norm_guide,
                    candidates=cands,
                    batch_size=bs,
                    repeats=repeats,
                    warmup_runs=warmup_runs,
                )
            )
    return records


def benchmark_records_to_json(
    records: Sequence[BenchmarkRecord], indent: int = 2
) -> str:
    """Serialize benchmark records to a JSON string."""
    payload = {
        "total_runs": len(records),
        "benchmarks": [r.to_dict() for r in records],
    }
    return json.dumps(payload, indent=indent)


def export_benchmark_to_json(
    records: Sequence[BenchmarkRecord],
    file_path: Union[str, Path],
    indent: int = 2,
) -> Path:
    """Write benchmark records to a JSON file."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(benchmark_records_to_json(records, indent=indent), encoding="utf-8")
    return path


def load_benchmark_records_from_json(json_text: str) -> List[BenchmarkRecord]:
    """Load BenchmarkRecord objects from a JSON string."""
    data = json.loads(json_text)
    if not isinstance(data, dict) or "benchmarks" not in data:
        raise ValueError("Invalid benchmark JSON format: missing 'benchmarks' key.")
    records: List[BenchmarkRecord] = []
    for item in data["benchmarks"]:
        item.setdefault("speedup_compute", None)
        item.setdefault("speedup_end_to_end", None)
        item.setdefault("parity_verified", False)
        records.append(BenchmarkRecord(**item))
    return records
