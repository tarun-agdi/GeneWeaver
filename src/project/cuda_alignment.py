"""CUDA mismatch-counting engine with bounded explicit device allocations."""
from .pam_alignment import OffTarget, find_mismatch_positions
from .scoring import calculate_risk_score, classify_risk

try:
    from numba import cuda
except ImportError:  # permits CPU-only installs and test collection
    cuda = None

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


def is_cuda_available() -> bool:
    if cuda is None:
        return False
    try:
        return bool(cuda.is_available())
    except Exception:
        return False


def align_candidates_cuda(
    guide,
    candidates,
    max_mismatches=3,
    batch_size=100_000,
    max_device_bytes=64 * 1024 * 1024,
):
    guide = guide.upper().replace("U", "T")
    if not guide or any(base not in "ACGT" for base in guide):
        raise ValueError("Invalid guide RNA sequence")
    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative")
    if batch_size <= 0 or max_device_bytes <= 0:
        raise ValueError("batch_size and max_device_bytes must be positive")
    if not is_cuda_available():
        raise RuntimeError("CUDA GPU is not available")

    candidates = list(candidates)
    if not candidates:
        return []

    guide_length = len(guide)
    for candidate in candidates:
        target = candidate.protospacer.upper()
        if len(target) != guide_length:
            raise ValueError("Candidate and guide sequences must have equal lengths")
        if any(base not in "ACGT" for base in target):
            raise ValueError("Invalid candidate DNA sequence")

    # Budget explicit live buffers: guide + (target bytes + int32 result) per row.
    fixed_bytes = guide_length
    bytes_per_candidate = guide_length + np.dtype(np.int32).itemsize
    available_bytes = max_device_bytes - fixed_bytes
    memory_batch_limit = available_bytes // bytes_per_candidate
    if memory_batch_limit < 1:
        raise ValueError(
            "max_device_bytes is too small for the guide and one candidate; "
            f"need at least {fixed_bytes + bytes_per_candidate} bytes"
        )
    effective_batch_size = min(batch_size, int(memory_batch_limit))

    guide_array = np.frombuffer(guide.encode("ascii"), dtype=np.uint8).copy()
    device_guide = cuda.to_device(guide_array)
    results_out = []
    threads_per_block = 128

    try:
            for start in range(0, len(candidates), effective_batch_size):
                batch = candidates[start : start + effective_batch_size]
                n = len(batch)
                encoded = np.frombuffer(
                    "".join(c.protospacer.upper() for c in batch).encode("ascii"),
                    dtype=np.uint8,
                ).reshape(n, guide_length).copy()

                device_targets = cuda.to_device(encoded)
                device_results = cuda.device_array(n, dtype=np.int32)
                blocks = (n + threads_per_block - 1) // threads_per_block
                mismatch_kernel[blocks, threads_per_block](
                    device_targets, device_guide, device_results, n, guide_length
                )
                mismatch_counts = device_results.copy_to_host()

                # Build CPU result objects only after the device result copy completes.
                for candidate, mismatch_count in zip(batch, mismatch_counts):
                    mismatches = int(mismatch_count)

                if mismatches > max_mismatches:
                    continue

                mismatch_positions = find_mismatch_positions(
                    guide,
                    candidate.protospacer,
    )

                similarity = (
                    1 - mismatches / guide_length
                ) * 100

                risk = calculate_risk_score(
                candidate.pam,
                list(mismatch_positions),
            )

            results_out.append(
                OffTarget(
                    sequence_id=candidate.sequence_id,
                    position=candidate.position,
                    strand=candidate.strand,
                    protospacer=candidate.protospacer.upper(),
                    pam=candidate.pam,
                    mismatches=mismatches,
                    score=round(similarity, 2),
                    mismatch_positions=mismatch_positions,
                    risk_score=risk,
                    risk_level=classify_risk(risk),
                )
            )