
import pytest

from src.project.cuda_alignment import (
    align_candidates_cuda,
    is_cuda_available
)

from src.project.pam_scanner import Candidate


@pytest.mark.skipif(
    not is_cuda_available(),
    reason="CUDA GPU not available"
)
def test_cuda_exact_match():

    guide = "A" * 20

    candidate = Candidate(
        sequence_id="chr1",
        start=100,
        end=120,
        strand="+",
        protospacer="A" * 20,
        pam="AGG",
        pam_start=120,
        pam_end=123
    )

    results = align_candidates_cuda(
        guide,
        [candidate],
        max_mismatches=0
    )

    assert len(results) == 1
    assert results[0].mismatches == 0
    assert results[0].score == 100.0


@pytest.mark.skipif(
    not is_cuda_available(),
    reason="CUDA GPU not available"
)
def test_cuda_mismatch_detection():

    guide = "A" * 20

    candidate = Candidate(
        sequence_id="chr1",
        start=100,
        end=120,
        strand="+",
        protospacer="A" * 19 + "C",
        pam="AGG",
        pam_start=120,
        pam_end=123
    )

    results = align_candidates_cuda(
        guide,
        [candidate],
        max_mismatches=1
    )

    assert len(results) == 1
    assert results[0].mismatches == 1


def test_cuda_requires_gpu():

    if is_cuda_available():
        pytest.skip("CUDA GPU is available")

    with pytest.raises(RuntimeError):
        align_candidates_cuda("A" * 20, [])
