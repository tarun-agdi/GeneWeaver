
"""
GeneWeaver CUDA Alignment Engine

Compares PAM candidates against a guide RNA using
Numba CUDA, processing candidates in bounded batches.
"""

import numpy as np

from .pam_alignment import OffTarget

try:
    from numba import cuda
except ImportError:
    cuda = None


# --------------------------------------------------
# 1. CUDA KERNEL
# --------------------------------------------------

if cuda is not None:

    @cuda.jit
    def mismatch_kernel(targets, guide, results, n, guide_length):

        idx = cuda.grid(1)

        if idx < n:

            mismatches = 0

            for j in range(guide_length):

                if targets[idx, j] != guide[j]:
                    mismatches += 1

            results[idx] = mismatches


# --------------------------------------------------
# 2. GPU AVAILABILITY
# --------------------------------------------------

def is_cuda_available():

    if cuda is None:
        return False

    try:
        return cuda.is_available()
    except Exception:
        return False


# --------------------------------------------------
# 3. CUDA ALIGNMENT
# --------------------------------------------------

def align_candidates_cuda(
    guide,
    candidates,
    max_mismatches=3,
    batch_size=100_000,
    max_device_bytes=64 * 1024 * 1024
):
    """
    Align PAM candidates using GPU parallel processing.

    GPU allocations are limited by max_device_bytes
    and candidates are processed in batches.
    """

    guide = guide.upper().replace("U", "T")

    if not guide or any(base not in "ACGT" for base in guide):
        raise ValueError("Invalid guide RNA sequence.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    if batch_size <= 0 or max_device_bytes <= 0:
        raise ValueError("Batch size and memory budget must be positive.")

    if not is_cuda_available():
        raise RuntimeError("CUDA GPU is not available.")

    candidates = list(candidates)

    if not candidates:
        return []

    guide_length = len(guide)

    for candidate in candidates:
        if len(candidate.protospacer) != guide_length:
            raise ValueError(
                "Candidate and guide sequences must have equal lengths."
            )

        if any(base not in "ACGT" for base in candidate.protospacer.upper()):
            raise ValueError("Invalid candidate DNA sequence.")

    # Estimate target matrix + mismatch output memory.
    bytes_per_candidate = guide_length + np.dtype(np.int32).itemsize

    memory_batch_limit = max(
        1,
        max_device_bytes // bytes_per_candidate
    )

    effective_batch_size = min(
        batch_size,
        memory_batch_limit
    )

    threads_per_block = 128

    # Transfer guide sequence once.
    guide_array = np.frombuffer(
        guide.encode("ascii"),
        dtype=np.uint8
    )

    device_guide = cuda.to_device(guide_array)

    off_targets = []

    # --------------------------------------------------
    # 4. PROCESS BATCHES
    # --------------------------------------------------

    for start in range(0, len(candidates), effective_batch_size):

        batch = candidates[
            start:start + effective_batch_size
        ]

        n = len(batch)

        # Convert DNA sequences to a compact uint8 matrix.
        encoded = np.frombuffer(
            "".join(
                candidate.protospacer.upper()
                for candidate in batch
            ).encode("ascii"),
            dtype=np.uint8
        ).reshape(n, guide_length).copy()

        # Allocate bounded GPU buffers.
        device_targets = cuda.to_device(encoded)

        device_results = cuda.device_array(
            n,
            dtype=np.int32
        )

        blocks = (n + threads_per_block - 1) // threads_per_block

        # Execute GPU kernel.
        mismatch_kernel[blocks, threads_per_block](
            device_targets,
            device_guide,
            device_results,
            n,
            guide_length
        )

        # Transfer mismatch counts back to CPU.
        mismatch_counts = device_results.copy_to_host()

        # Release batch buffers before next batch.
        del device_targets
        del device_results
        del encoded

        # --------------------------------------------------
        # 5. BUILD OFF-TARGET RESULTS
        # --------------------------------------------------

        for candidate, mismatches in zip(batch, mismatch_counts):

            mismatches = int(mismatches)

            if mismatches <= max_mismatches:

                score = (
                    1 - mismatches / guide_length
                ) * 100

                off_targets.append(
                    OffTarget(
                        sequence_id=candidate.sequence_id,
                        position=candidate.position,
                        strand=candidate.strand,
                        protospacer=candidate.protospacer,
                        pam=candidate.pam,
                        mismatches=mismatches,
                        score=round(score, 2)
                    )
                )

    return sorted(
        off_targets,
        key=lambda result: (
            result.mismatches,
            result.position
        )
    )
