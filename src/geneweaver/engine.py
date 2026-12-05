"""
Unified CPU/GPU search engine for GeneWeaver.

Connects sequence validation, FASTA ingestion, PAM scanning, and CPU/GPU
alignment backends behind a single interface while transparently reporting the
actual execution backend and device used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from geneweaver.alignment import DEFAULT_GUIDE_LENGTH, align_candidates_cpu, validate_guide_sequence
from geneweaver.analysis import (
    filter_candidates_by_mismatches,
    rank_candidates,
    validate_max_mismatches,
)
from geneweaver.gpu_alignment import align_candidates_gpu, is_cuda_available
from geneweaver.models import CandidateResult
from geneweaver.scanner import find_pam_candidates
from geneweaver.sequence import read_fasta

VALID_BACKENDS = ("cpu", "gpu", "auto")

__all__ = [
    "VALID_BACKENDS",
    "SearchResult",
    "align_candidates",
    "run_search",
    "run_fasta_search",
]


@dataclass(frozen=True)
class SearchResult:
    """Container for unified search results and execution metadata.

    Attributes:
        results: List of aligned ``CandidateResult`` objects.
        requested_backend: Backend requested by caller ('cpu', 'gpu', or 'auto').
        actual_backend: Backend actually executed ('cpu' or 'gpu').
        device: Execution device string ('cpu' or 'cuda').
        used_fallback: True when 'gpu' was requested without CUDA and fell back to CPU.
    """

    results: List[CandidateResult]
    requested_backend: str
    actual_backend: str
    device: str
    used_fallback: bool


def _resolve_backend(
    backend: str, allow_cpu_fallback: bool
) -> Tuple[str, str, bool]:
    """Resolve requested backend into (actual_backend, device, used_fallback)."""
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a string, got {type(backend).__name__}")

    normalized = backend.strip().lower()
    if normalized not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid backend {backend!r}. Expected one of {VALID_BACKENDS}."
        )

    if normalized == "cpu":
        return "cpu", "cpu", False

    cuda_ready = is_cuda_available()
    if normalized == "auto":
        if cuda_ready:
            return "gpu", "cuda", False
        return "cpu", "cpu", False

    # normalized == "gpu"
    if cuda_ready:
        return "gpu", "cuda", False

    if allow_cpu_fallback:
        return "cpu", "cpu", True

    raise RuntimeError(
        "GPU backend requested, but CUDA is unavailable and allow_cpu_fallback=False."
    )


def align_candidates(
    guide: str,
    candidates: Sequence[CandidateResult],
    backend: str = "auto",
    batch_size: int = 1024,
    allow_cpu_fallback: bool = True,
    max_mismatches: Optional[int] = None,
) -> SearchResult:
    """Align pre-extracted CandidateResult objects using the selected backend.

    Args:
        guide: 20-nt guide RNA or DNA sequence.
        candidates: Sequence of ``CandidateResult`` objects to score.
        backend: Execution backend ('cpu', 'gpu', or 'auto').
        batch_size: Batch size for GPU tensor scoring (default 1024).
        allow_cpu_fallback: Allow CPU fallback when 'gpu' is requested without CUDA.
        max_mismatches: Optional non-negative mismatch filter threshold (None = no filter).

    Returns:
        ``SearchResult`` containing aligned candidates and transparent backend metadata.
    """
    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    threshold = validate_max_mismatches(max_mismatches)
    actual_backend, device, used_fallback = _resolve_backend(
        backend, allow_cpu_fallback=allow_cpu_fallback
    )

    if actual_backend == "gpu":
        aligned = align_candidates_gpu(
            guide=norm_guide,
            candidates=candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
            batch_size=batch_size,
            device="cuda",
            allow_cpu_fallback=False,
        )
    else:
        aligned = align_candidates_cpu(
            guide=norm_guide,
            candidates=candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
        )

    filtered = filter_candidates_by_mismatches(aligned, max_mismatches=threshold)

    return SearchResult(
        results=filtered,
        requested_backend=backend.strip().lower(),
        actual_backend=actual_backend,
        device=device,
        used_fallback=used_fallback,
    )


def run_search(
    guide: str,
    sequence: str,
    sequence_id: str = "seq",
    backend: str = "auto",
    strands: str = "+-",
    sort_by_coordinate: bool = False,
    batch_size: int = 1024,
    allow_cpu_fallback: bool = True,
    max_mismatches: Optional[int] = None,
) -> SearchResult:
    """Run end-to-end PAM scanning, protospacer extraction, and alignment.

    Args:
        guide: 20-nt guide RNA or DNA sequence.
        sequence: Reference DNA sequence to scan.
        sequence_id: Identifier for the reference sequence.
        backend: Execution backend ('cpu', 'gpu', or 'auto').
        strands: Strands to scan ('+', '-', or '+-').
        sort_by_coordinate: Sort candidates by reference start coordinate.
        batch_size: Batch size for GPU tensor scoring (default 1024).
        allow_cpu_fallback: Allow CPU fallback when 'gpu' is requested without CUDA.
        max_mismatches: Optional non-negative mismatch filter threshold (None = no filter).

    Returns:
        ``SearchResult`` with aligned ``CandidateResult`` objects and backend info.
    """
    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    threshold = validate_max_mismatches(max_mismatches)
    actual_backend, device, used_fallback = _resolve_backend(
        backend, allow_cpu_fallback=allow_cpu_fallback
    )

    candidates = find_pam_candidates(
        sequence=sequence,
        sequence_id=sequence_id,
        protospacer_len=DEFAULT_GUIDE_LENGTH,
        strands=strands,
        sort_by_coordinate=sort_by_coordinate,
    )

    if actual_backend == "gpu":
        aligned = align_candidates_gpu(
            guide=norm_guide,
            candidates=candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
            batch_size=batch_size,
            device="cuda",
            allow_cpu_fallback=False,
        )
    else:
        aligned = align_candidates_cpu(
            guide=norm_guide,
            candidates=candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
        )

    filtered = filter_candidates_by_mismatches(aligned, max_mismatches=threshold)
    final_results = filtered if sort_by_coordinate else rank_candidates(filtered)

    return SearchResult(
        results=final_results,
        requested_backend=backend.strip().lower(),
        actual_backend=actual_backend,
        device=device,
        used_fallback=used_fallback,
    )


def run_fasta_search(
    guide: str,
    fasta_path: Union[str, Path],
    backend: str = "auto",
    strands: str = "+-",
    sort_by_coordinate: bool = False,
    batch_size: int = 1024,
    allow_cpu_fallback: bool = True,
    max_mismatches: Optional[int] = None,
) -> SearchResult:
    """Run end-to-end PAM scanning and alignment across all records in a FASTA file.

    Args:
        guide: 20-nt guide RNA or DNA sequence.
        fasta_path: Path to the reference FASTA file.
        backend: Execution backend ('cpu', 'gpu', or 'auto').
        strands: Strands to scan ('+', '-', or '+-').
        sort_by_coordinate: Sort candidates within each record by coordinate.
        batch_size: Batch size for GPU tensor scoring (default 1024).
        allow_cpu_fallback: Allow CPU fallback when 'gpu' is requested without CUDA.
        max_mismatches: Optional non-negative mismatch filter threshold (None = no filter).

    Returns:
        ``SearchResult`` aggregating aligned candidates across all FASTA records.
    """
    norm_guide = validate_guide_sequence(guide, expected_length=DEFAULT_GUIDE_LENGTH)
    threshold = validate_max_mismatches(max_mismatches)
    actual_backend, device, used_fallback = _resolve_backend(
        backend, allow_cpu_fallback=allow_cpu_fallback
    )

    records = read_fasta(fasta_path)
    all_candidates: List[CandidateResult] = []
    for seq_id, seq in records:
        all_candidates.extend(
            find_pam_candidates(
                sequence=seq,
                sequence_id=seq_id,
                protospacer_len=DEFAULT_GUIDE_LENGTH,
                strands=strands,
                sort_by_coordinate=sort_by_coordinate,
            )
        )

    if actual_backend == "gpu":
        aligned = align_candidates_gpu(
            guide=norm_guide,
            candidates=all_candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
            batch_size=batch_size,
            device="cuda",
            allow_cpu_fallback=False,
        )
    else:
        aligned = align_candidates_cpu(
            guide=norm_guide,
            candidates=all_candidates,
            expected_length=DEFAULT_GUIDE_LENGTH,
        )

    filtered = filter_candidates_by_mismatches(aligned, max_mismatches=threshold)
    final_results = filtered if sort_by_coordinate else rank_candidates(filtered)

    return SearchResult(
        results=final_results,
        requested_backend=backend.strip().lower(),
        actual_backend=actual_backend,
        device=device,
        used_fallback=used_fallback,
    )
