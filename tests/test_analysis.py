"""
Unit and integration tests for candidate ranking, PAM-proximal analysis, and filtering.
"""

from pathlib import Path
import sys
from unittest.mock import patch
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.analysis import (
    filter_candidates_by_mismatches,
    get_pam_proximal_mismatch_positions,
    rank_candidates,
)
from geneweaver.engine import run_search
from geneweaver.models import CandidateResult


def _cand(
    seq_id: str = "seq1",
    coords: tuple[int, int] = (0, 23),
    strand: str = "+",
    protospacer: str = "ACGTACGTACGTACGTACGT",
    pam: str = "AGG",
    mismatch_count: int = 0,
    mismatch_positions: tuple[int, ...] = (),
    score: float = 20.0,
) -> CandidateResult:
    return CandidateResult(
        sequence_id=seq_id,
        coordinates=coords,
        strand=strand,
        protospacer=protospacer,
        pam=pam,
        mismatch_count=mismatch_count,
        mismatch_positions=mismatch_positions,
        score=score,
    )


class TestCandidateRanking:
    """Tests for transparent candidate ranking."""

    def test_rank_by_mismatch_count_ascending(self):
        c2 = _cand(coords=(0, 23), mismatch_count=2, mismatch_positions=(0, 1), score=16.0)
        c0 = _cand(coords=(30, 53), mismatch_count=0, mismatch_positions=(), score=20.0)
        c1 = _cand(coords=(60, 83), mismatch_count=1, mismatch_positions=(4,), score=18.0)

        ranked = rank_candidates([c2, c0, c1])
        assert [c.mismatch_count for c in ranked] == [0, 1, 2]

    def test_rank_by_score_descending_when_mismatches_equal(self):
        c_low = _cand(coords=(0, 23), mismatch_count=1, mismatch_positions=(2,), score=15.0)
        c_high = _cand(coords=(30, 53), mismatch_count=1, mismatch_positions=(2,), score=18.0)

        ranked = rank_candidates([c_low, c_high])
        assert [c.score for c in ranked] == [18.0, 15.0]

    def test_deterministic_tie_breaking(self):
        c_b = _cand(seq_id="chr2", coords=(10, 33), strand="+", mismatch_count=1, mismatch_positions=(0,), score=18.0)
        c_a2 = _cand(seq_id="chr1", coords=(50, 73), strand="-", mismatch_count=1, mismatch_positions=(0,), score=18.0)
        c_a1 = _cand(seq_id="chr1", coords=(10, 33), strand="+", mismatch_count=1, mismatch_positions=(0,), score=18.0)

        ranked1 = rank_candidates([c_b, c_a2, c_a1])
        ranked2 = rank_candidates([c_a2, c_a1, c_b])
        assert ranked1 == [c_a1, c_a2, c_b]
        assert ranked1 == ranked2

    def test_rank_empty_candidates(self):
        assert rank_candidates([]) == []


class TestPamProximalMismatchPositions:
    """Tests for 1-based PAM-proximal mismatch position reporting."""

    def test_forward_strand_pam_proximal_positions(self):
        # Index 19 is 1 bp from PAM; index 0 is 20 bp from PAM
        c = _cand(strand="+", mismatch_count=2, mismatch_positions=(0, 19), score=16.0)
        assert get_pam_proximal_mismatch_positions(c) == (1, 20)
        # Original mismatch_positions preserved
        assert c.mismatch_positions == (0, 19)

    def test_reverse_strand_pam_proximal_positions(self):
        # Reverse-strand protospacer is stored 5'->3' with PAM at the 3' end,
        # so index 18 is 2 bp from PAM and index 19 is 1 bp from PAM.
        c = _cand(strand="-", mismatch_count=2, mismatch_positions=(18, 19), score=16.0)
        assert get_pam_proximal_mismatch_positions(c) == (1, 2)
        assert c.mismatch_positions == (18, 19)

    def test_zero_mismatch_candidate(self):
        c = _cand(mismatch_count=0, mismatch_positions=(), score=20.0)
        assert get_pam_proximal_mismatch_positions(c) == ()

    def test_invalid_candidate_type_raises_type_error(self):
        with pytest.raises(TypeError, match="CandidateResult instance"):
            get_pam_proximal_mismatch_positions({"mismatch_positions": (0,)})  # type: ignore[arg-type]


class TestMismatchFiltering:
    """Tests for configurable max_mismatches filtering across backends."""

    GUIDE = "ACGTACGTACGTACGTACGT"
    # Contains 0-mismatch fwd at (0, 23) and 1-mismatch rev at (27, 50)
    SEQ = (
        "ACGTACGTACGTACGTACGT" + "TGG"
        + "ATAT"
        + "CCA" + "ACGTACGTACGTACGTACGA"
    )

    def test_filter_none_returns_all_candidates(self):
        c0 = _cand(mismatch_count=0, mismatch_positions=(), score=20.0)
        c2 = _cand(mismatch_count=2, mismatch_positions=(0, 1), score=16.0)
        assert filter_candidates_by_mismatches([c0, c2], max_mismatches=None) == [c0, c2]

    def test_filter_at_different_thresholds(self):
        c0 = _cand(mismatch_count=0, mismatch_positions=(), score=20.0)
        c1 = _cand(mismatch_count=1, mismatch_positions=(0,), score=18.0)
        c3 = _cand(mismatch_count=3, mismatch_positions=(0, 1, 2), score=14.0)

        assert filter_candidates_by_mismatches([c0, c1, c3], max_mismatches=0) == [c0]
        assert filter_candidates_by_mismatches([c0, c1, c3], max_mismatches=1) == [c0, c1]
        assert filter_candidates_by_mismatches([c0, c1, c3], max_mismatches=5) == [c0, c1, c3]

    def test_filter_empty_candidates(self):
        assert filter_candidates_by_mismatches([], max_mismatches=2) == []

    def test_invalid_max_mismatches_rejected(self):
        with pytest.raises(ValueError, match="max_mismatches must be >= 0"):
            filter_candidates_by_mismatches([], max_mismatches=-1)

        for bad in (True, False, 1.5, "2"):
            with pytest.raises(TypeError, match="max_mismatches must be a non-negative integer"):
                filter_candidates_by_mismatches([], max_mismatches=bad)  # type: ignore[arg-type]

    def test_engine_max_mismatches_cpu_auto_and_mocked_gpu(self):
        res_none = run_search(self.GUIDE, self.SEQ, backend="cpu", max_mismatches=None)
        res_zero = run_search(self.GUIDE, self.SEQ, backend="cpu", max_mismatches=0)
        res_auto = run_search(self.GUIDE, self.SEQ, backend="auto", max_mismatches=0)

        assert len(res_none.results) == 2
        assert len(res_zero.results) == 1
        assert res_zero.results[0].mismatch_count == 0
        assert res_auto.results == res_zero.results

        # Verify mocked GPU path applies the exact same filter
        with (
            patch("geneweaver.engine.is_cuda_available", return_value=True),
            patch("geneweaver.engine.align_candidates_gpu", return_value=res_none.results),
        ):
            res_gpu = run_search(self.GUIDE, self.SEQ, backend="gpu", max_mismatches=0)
            assert res_gpu.actual_backend == "gpu"
            assert res_gpu.results == res_zero.results

    def test_engine_rejects_invalid_max_mismatches(self):
        with pytest.raises(ValueError, match="max_mismatches must be >= 0"):
            run_search(self.GUIDE, self.SEQ, backend="cpu", max_mismatches=-2)

        with pytest.raises(TypeError, match="max_mismatches must be a non-negative integer"):
            run_search(self.GUIDE, self.SEQ, backend="cpu", max_mismatches=True)
