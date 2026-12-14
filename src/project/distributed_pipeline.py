
"""Dask-based distributed GPU pipeline for GeneWeaver."""

from dataclasses import replace
from pathlib import Path

from .parser import iter_fasta
from .pam_scanner import scan_pam
from .cuda_alignment import (
    align_candidates_cuda,
    is_cuda_available,
)


def iter_sequence_chunks(sequence, chunk_size=1_000_000, overlap=22):
    """Yield overlapping chunks with exclusive ownership boundaries."""

    if chunk_size <= overlap or overlap < 22:
        raise ValueError("chunk_size must exceed overlap; overlap must be >= 22")

    step = chunk_size - overlap
    sequence_length = len(sequence)

    for start in range(0, sequence_length, step):
        end = min(start + chunk_size, sequence_length)
        core_end = min(start + step, sequence_length)

        yield start, core_end, sequence[start:end]

        if end == sequence_length:
            break


def process_chunk_on_gpu(
    sequence_id,
    chunk,
    chunk_start,
    core_end,
    guide,
    max_mismatches,
    batch_size,
    max_device_bytes,
):
    """Process one genomic chunk on a CUDA-enabled Dask worker."""

    if not is_cuda_available():
        raise RuntimeError(
            "This Dask worker does not have a CUDA-enabled GPU."
        )

    local_candidates = scan_pam(sequence_id, chunk)

    owned_candidates = []

    for candidate in local_candidates:

        global_start = candidate.start + chunk_start
        global_pam_start = candidate.pam_start + chunk_start

        # Assign each candidate to exactly one chunk.
        ownership_position = min(global_start, global_pam_start)

        if not chunk_start <= ownership_position < core_end:
            continue

        owned_candidates.append(
            replace(
                candidate,
                start=global_start,
                end=candidate.end + chunk_start,
                pam_start=global_pam_start,
                pam_end=candidate.pam_end + chunk_start,
            )
        )

    if not owned_candidates:
        return []

    return align_candidates_cuda(
        guide=guide,
        candidates=owned_candidates,
        max_mismatches=max_mismatches,
        batch_size=batch_size,
        max_device_bytes=max_device_bytes,
    )


def run_distributed_gpu_pipeline(
    client,
    fasta_path: str | Path,
    guide_rna: str,
    max_mismatches=3,
    chunk_size=1_000_000,
    overlap=22,
    candidate_batch_size=10_000,
    max_device_bytes=64 * 1024 * 1024,
    max_in_flight=4,
    gpu_resource=None,
):
    """
    Distribute genomic chunks across CUDA-enabled Dask workers.

    The caller supplies an already-connected Dask Client.
    """

    guide = guide_rna.upper().replace("U", "T")

    if len(guide) != 20 or any(base not in "ACGT" for base in guide):
        raise ValueError("Guide RNA must contain exactly 20 valid DNA bases.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if candidate_batch_size <= 0 or max_in_flight <= 0:
        raise ValueError("Batch size and max_in_flight must be positive.")

    if not Path(fasta_path).is_file():
        raise FileNotFoundError(fasta_path)

    if max_device_bytes <= 0:
        raise ValueError("max_device_bytes must be positive.")

    results = []
    pending = []

    def collect_pending():
        if pending:
            results.extend(client.gather(pending))
            pending.clear()

    for record in iter_fasta(fasta_path):

        sequence = record.sequence

        if any(base not in "ACGT" for base in sequence):
            raise ValueError(
                f"Record {record.id} contains unsupported bases."
            )

        for start, core_end, chunk in iter_sequence_chunks(
            sequence,
            chunk_size,
            overlap,
        ):

            task_kwargs = {
                "pure": False,
            }

            # Workers must be configured with this Dask resource.
            if gpu_resource:
                task_kwargs["resources"] = {gpu_resource: 1}

            future = client.submit(
                process_chunk_on_gpu,
                record.id,
                chunk,
                start,
                core_end,
                guide,
                max_mismatches,
                candidate_batch_size,
                max_device_bytes,
                **task_kwargs,
            )

            pending.append(future)

            # Bound the number of outstanding distributed tasks.
            if len(pending) >= max_in_flight:
                collect_pending()

    collect_pending()

    return sorted(
        results,
        key=lambda item: (
            item.mismatches,
            item.sequence_id,
            item.position,
        ),
    )
