"""
Unit and CPU-parity tests for the GPU batched mismatch scoring prototype.

Tests that run locally without a CUDA GPU exercise the CPU/NumPy fallback path
and explicitly distinguish themselves from actual CUDA GPU execution tests.
"""

from pathlib import Path
import sys
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.alignment import align_candidates_cpu, search_and_align_cpu
from geneweaver.gpu_alignment import (
    align_candidates_gpu,
    is_cuda_available,
    resolve_gpu_device,
    search_and_align_gpu,
)
from geneweaver.models import CandidateResult


def _make_candidates() -> list[CandidateResult]:
    return [
        CandidateResult(
            sequence_id="seq1", coordinates=(0, 23), strand="+",
            protospacer="ACGTACGTACGTACGTACGT", pam="AGG", mismatch_count=0,
        ),
        CandidateResult(
            sequence_id="seq1", coordinates=(30, 53), strand="-",
            protospacer="ACGTTCGTACGTACGTACGT", pam="TGG", mismatch_count=0,
        ),
        CandidateResult(
            sequence_id="seq2", coordinates=(10, 33), strand="+",
            protospacer="TCGTACGTACGTACGTACGA", pam="CGG", mismatch_count=0,
        ),
        CandidateResult(
            sequence_id="seq2", coordinates=(50, 73), strand="-",
            protospacer="TGCATGCATGCATGCATGCA", pam="GGG", mismatch_count=0,
        ),
        CandidateResult(
            sequence_id="seq3", coordinates=(5, 28), strand="+",
            protospacer="AAAAAAAAAAAAAAAAAAAA", pam="AGG", mismatch_count=0,
        ),
    ]


class TestCpuGpuFallbackParity:
    """Verify exact output parity between CPU reference and batched fallback scoring."""

    GUIDE = "ACGTACGTACGTACGTACGT"

    def test_parity_with_cpu_reference(self):
        candidates = _make_candidates()
        cpu_results = align_candidates_cpu(self.GUIDE, candidates)
        gpu_results = align_candidates_gpu(
            self.GUIDE, candidates, allow_cpu_fallback=True
        )

        assert len(gpu_results) == len(cpu_results)
        for cpu_r, gpu_r in zip(cpu_results, gpu_results):
            assert gpu_r.sequence_id == cpu_r.sequence_id
            assert gpu_r.coordinates == cpu_r.coordinates
            assert gpu_r.strand == cpu_r.strand
            assert gpu_r.protospacer == cpu_r.protospacer
            assert gpu_r.pam == cpu_r.pam
            assert gpu_r.mismatch_count == cpu_r.mismatch_count
            assert gpu_r.mismatch_positions == cpu_r.mismatch_positions
            assert gpu_r.score == cpu_r.score

    def test_multiple_batches_preserve_order_and_parity(self):
        candidates = _make_candidates()  # 5 items
        cpu_results = align_candidates_cpu(self.GUIDE, candidates)
        # Force 3 batches: [2, 2, 1]
        batched_results = align_candidates_gpu(
            self.GUIDE, candidates, batch_size=2, allow_cpu_fallback=True
        )
        assert batched_results == cpu_results

    def test_empty_batch_returns_empty_list(self):
        assert align_candidates_gpu(self.GUIDE, [], allow_cpu_fallback=True) == []

    def test_rna_u_and_lowercase_normalization_parity(self):
        candidates = _make_candidates()
        cpu_results = align_candidates_cpu("acguacguacguacguacgu", candidates)
        gpu_results = align_candidates_gpu(
            "acguacguacguacguacgu", candidates, allow_cpu_fallback=True
        )
        assert gpu_results == cpu_results

    def test_does_not_mutate_input_candidates(self):
        candidates = _make_candidates()
        _ = align_candidates_gpu(self.GUIDE, candidates, allow_cpu_fallback=True)
        for c in candidates:
            assert c.mismatch_count == 0
            assert c.mismatch_positions == ()
            assert c.score == 0.0

    def test_end_to_end_search_and_align_parity(self):
        seq = (
            "ACGTACGTACGTACGTACGT" + "TGG"
            + "ATAT"
            + "CCA" + "ACGTACGTACGTACGTACGA"
        )
        cpu_res = search_and_align_cpu(self.GUIDE, seq, sequence_id="syn_1")
        gpu_res = search_and_align_gpu(
            self.GUIDE, seq, sequence_id="syn_1", batch_size=1, allow_cpu_fallback=True
        )
        assert gpu_res == cpu_res


class TestDeviceAndValidation:
    """Tests for device resolution and invalid input handling."""

    GUIDE = "ACGTACGTACGTACGTACGT"

    def test_invalid_device_raises_value_error(self):
        with pytest.raises(ValueError, match="device must be 'cuda', 'cpu', or None"):
            resolve_gpu_device(device="tpu")

    def test_explicit_cuda_without_gpu_raises_runtime_error(self):
        if not is_cuda_available():
            with pytest.raises(RuntimeError, match="CUDA"):
                align_candidates_gpu(self.GUIDE, _make_candidates(), device="cuda")

            with pytest.raises(RuntimeError, match="allow_cpu_fallback=False"):
                align_candidates_gpu(
                    self.GUIDE, _make_candidates(), allow_cpu_fallback=False
                )

    def test_invalid_batch_size_raises_value_error(self):
        for bad_bs in (0, -4, True, "8"):
            with pytest.raises(ValueError, match="batch_size must be a positive integer"):
                align_candidates_gpu(
                    self.GUIDE, _make_candidates(), batch_size=bad_bs  # type: ignore[arg-type]
                )

    def test_invalid_candidates_rejected(self):
        with pytest.raises(TypeError, match="candidates must be an iterable"):
            align_candidates_gpu(self.GUIDE, None)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="candidates must be an iterable"):
            align_candidates_gpu(self.GUIDE, self.GUIDE)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="CandidateResult instance"):
            align_candidates_gpu(self.GUIDE, [{"protospacer": self.GUIDE}])  # type: ignore[list-item]

    def test_invalid_guide_or_protospacer_length_rejected(self):
        with pytest.raises(ValueError, match="exactly 20 nucleotides"):
            align_candidates_gpu("ACGT", _make_candidates())

        bad_cand = CandidateResult(
            sequence_id="s1", coordinates=(0, 18), strand="+",
            protospacer="ACGTACGTACGTACGTAC", pam="AGG", mismatch_count=0,
        )
        with pytest.raises(ValueError, match="Candidate protospacer must be exactly 20"):
            align_candidates_gpu(self.GUIDE, [bad_cand])


class TestActualCudaExecution:
    """Actual CUDA GPU tests (skipped automatically when CUDA is unavailable)."""

    @pytest.mark.skipif(
        not is_cuda_available(),
        reason="CUDA GPU not available in this environment",
    )
    def test_cuda_execution_parity_with_cpu(self):
        guide = "ACGTACGTACGTACGTACGT"
        candidates = _make_candidates()
        cpu_results = align_candidates_cpu(guide, candidates)
        cuda_results = align_candidates_gpu(
            guide, candidates, batch_size=2, device="cuda", allow_cpu_fallback=False
        )
        assert cuda_results == cpu_results
