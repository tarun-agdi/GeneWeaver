"""GPU memory/batching tests. These tests require a CUDA-capable NVIDIA GPU."""
import pytest

from src.project.cuda_alignment import align_candidates_cuda, is_cuda_available
from src.project.pam_scanner import Candidate

pytestmark = pytest.mark.skipif(not is_cuda_available(), reason="CUDA GPU not available")


def make_candidates(count, guide):
    return [
        Candidate(
            sequence_id="chr_test", start=i, end=i + 20, strand="+",
            protospacer=guide, pam="AGG", pam_start=i + 20, pam_end=i + 23,
        )
        for i in range(count)
    ]


def test_small_memory_budget_forces_small_batches():
    guide = "A" * 20
    # Explicit buffers: 20 bytes guide + 24 bytes per candidate.
    results = align_candidates_cuda(
        guide, make_candidates(25, guide), max_mismatches=0,
        batch_size=1000, max_device_bytes=20 + 24 * 2,
    )
    assert len(results) == 25
    assert all(result.mismatches == 0 for result in results)


def test_reject_budget_too_small_for_one_candidate():
    guide = "A" * 20
    with pytest.raises(ValueError, match="too small"):
        align_candidates_cuda(
            guide, make_candidates(1, guide), max_device_bytes=40,
        )


def test_large_candidate_list_completes_in_batches():
    guide = "A" * 20
    candidates = make_candidates(20_000, guide)
    results = align_candidates_cuda(
        guide, candidates, max_mismatches=0,
        batch_size=512, max_device_bytes=64 * 1024,
    )
    assert len(results) == len(candidates)
