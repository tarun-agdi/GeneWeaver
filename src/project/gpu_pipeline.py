
from pathlib import Path
from dataclasses import replace
from typing import Iterator

from .parser import iter_fasta
from .pam_scanner import scan_pam
from .cuda_alignment import (
    align_candidates_cuda,
    is_cuda_available,
)


def iter_chunked_candidates(
    sequence_id: str,
    sequence: str,
    chunk_size: int = 1_000_000,
    overlap: int = 22,
) -> Iterator:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 22 or overlap >= chunk_size:
        raise ValueError("Overlap must be at least 22 and smaller than chunk_size")

    step = chunk_size - overlap
    sequence_length = len(sequence)

    for chunk_start in range(0, sequence_length, step):

        chunk = sequence[
            chunk_start:chunk_start + chunk_size
        ]

        core_end = min(
            chunk_start + step,
            sequence_length
        )

        candidates = scan_pam(
            sequence_id,
            chunk
        )

        for candidate in candidates:

            global_candidate = replace(
                candidate,
                start=candidate.start + chunk_start,
                end=candidate.end + chunk_start,
                pam_start=candidate.pam_start + chunk_start,
                pam_end=candidate.pam_end + chunk_start,
            )

            # Assign each candidate to exactly one chunk.
            # This avoids retaining a genome-wide deduplication set.
            site_start = min(
                global_candidate.start,
                global_candidate.pam_start
            )

            if chunk_start <= site_start < core_end:
                yield global_candidate

        if chunk_start + chunk_size >= sequence_length:
            break


def run_gpu_pipeline(
    fasta_path: str | Path,
    guide_rna: str,
    max_mismatches: int = 3,
    chunk_size: int = 1_000_000,
    overlap: int = 22,
    candidate_batch_size: int = 10_000,
    max_device_bytes: int = 64 * 1024 * 1024,
):
    """
    GPU-accelerated GeneWeaver pipeline.

    FASTA -> Chunking -> PAM Scanning
          -> Candidate Batching -> CUDA Alignment
          -> Off-target Results
    """

    guide = guide_rna.upper().replace("U", "T")

    if len(guide) != 20 or any(
        base not in "ACGT" for base in guide
    ):
        raise ValueError("Guide RNA must contain 20 valid DNA bases")

    if candidate_batch_size <= 0:
        raise ValueError("Candidate batch size must be positive")

    if not is_cuda_available():
        raise RuntimeError("CUDA GPU is not available")

    all_results = []
    candidate_batch = []

    def process_batch():
        if not candidate_batch:
            return

        results = align_candidates_cuda(
            guide=guide,
            candidates=candidate_batch,
            max_mismatches=max_mismatches,
            batch_size=candidate_batch_size,
            max_device_bytes=max_device_bytes,
        )

        all_results.extend(results)
        candidate_batch.clear()

    for record in iter_fasta(fasta_path):

        sequence = record.sequence

        if any(base not in "ACGT" for base in sequence):
            raise ValueError(
                f"Record {record.id} contains unsupported bases"
            )

        for candidate in iter_chunked_candidates(
            sequence_id=record.id,
            sequence=sequence,
            chunk_size=chunk_size,
            overlap=overlap,
        ):

            candidate_batch.append(candidate)

            if len(candidate_batch) >= candidate_batch_size:
                process_batch()

    # Process remaining candidates.
    process_batch()

    return sorted(
        all_results,
        key=lambda result: (
            result.mismatches,
            result.sequence_id,
            result.position,
        ),
    )
