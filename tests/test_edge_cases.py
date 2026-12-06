"""
Expanded edge-case tests for duplicate candidates, sequence boundaries,
reverse-strand coordinate mapping, and CPU/GPU parity.
"""

from pathlib import Path
import sys
from unittest.mock import patch
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.alignment import align_candidates_cpu
from geneweaver.analysis import rank_candidates
from geneweaver.engine import run_search
from geneweaver.gpu_alignment import align_candidates_gpu
from geneweaver.scanner import find_pam_candidates
from geneweaver.sequence import reverse_complement


GUIDE = "ACGTACGTACGTACGTACGT"


class TestDuplicateCandidates:
    """Tests for duplicate target sites and identical candidate handling."""

    def test_duplicate_forward_candidates_retained_with_distinct_coordinates(self):
        # Identical 20-nt protospacer + TGG repeated at (0, 23) and (27, 50)
        target = GUIDE + "TGG"
        seq = target + "ATAT" + target

        cands = find_pam_candidates(seq, sequence_id="dup_fwd", strands="+")
        assert len(cands) == 2
        assert cands[0].coordinates == (0, 23)
        assert cands[1].coordinates == (27, 50)
        assert cands[0].protospacer == cands[1].protospacer == GUIDE
        assert cands[0].pam == cands[1].pam == "TGG"

        cpu_out = run_search(GUIDE, seq, sequence_id="dup_fwd", backend="cpu")
        assert len(cpu_out.results) == 2
        assert [r.coordinates for r in cpu_out.results] == [(0, 23), (27, 50)]
        assert all(r.mismatch_count == 0 and r.score == 20.0 for r in cpu_out.results)

    def test_duplicate_candidates_on_opposite_strands_both_preserved(self):
        # Forward target at (0, 23) and identical protospacer on reverse strand at (27, 50)
        seq = (
            GUIDE + "TGG"
            + "ATAT"
            + "CCA" + reverse_complement(GUIDE)
        )
        out = run_search(GUIDE, seq, sequence_id="dup_dual", backend="cpu")
        assert len(out.results) == 2
        assert out.results[0].coordinates == (0, 23)
        assert out.results[0].strand == "+"
        assert out.results[1].coordinates == (27, 50)
        assert out.results[1].strand == "-"
        assert out.results[0].protospacer == out.results[1].protospacer == GUIDE

    def test_rank_candidates_deterministic_on_identical_protospacers(self):
        target = GUIDE + "AGG"
        seq = target + "ATAT" + target
        cands = align_candidates_cpu(GUIDE, find_pam_candidates(seq, sequence_id="dup", strands="+"))
        ranked_ab = rank_candidates([cands[0], cands[1]])
        ranked_ba = rank_candidates([cands[1], cands[0]])
        assert ranked_ab == ranked_ba
        assert [c.coordinates for c in ranked_ab] == [(0, 23), (27, 50)]


class TestBoundaryAndPartialWindows:
    """Tests for PAMs and partial/incomplete windows at sequence boundaries."""

    def test_partial_pam_truncated_at_sequence_ends_skipped(self):
        # Truncated 2-nt 'TG' at 3' end on forward strand -> no complete NGG PAM
        fwd_truncated = GUIDE + "TG"
        assert find_pam_candidates(fwd_truncated, strands="+") == []

        # Truncated 2-nt 'CC' at 5' end on reverse strand -> no complete NGG PAM
        rev_truncated = "CC" + reverse_complement(GUIDE)
        assert find_pam_candidates(rev_truncated, strands="-") == []

    def test_boundary_targets_on_both_strands_simultaneously(self):
        # Reverse target at exact 5' start (0, 23) and forward target at exact 3' end (27, 50)
        seq = (
            "CCA" + reverse_complement(GUIDE)  # (0, 23) on '-'
            + "ATAT"
            + GUIDE + "AGG"                    # (27, 50) on '+'
        )
        cands = find_pam_candidates(seq, sequence_id="ends", sort_by_coordinate=True)
        assert len(cands) == 2

        rev, fwd = cands
        assert rev.strand == "-"
        assert rev.coordinates == (0, 23)
        assert rev.pam == "TGG"
        assert rev.protospacer == GUIDE
        assert reverse_complement(seq[rev.start : rev.end]) == rev.protospacer + rev.pam

        assert fwd.strand == "+"
        assert fwd.coordinates == (27, 50)
        assert fwd.end == len(seq)
        assert fwd.pam == "AGG"
        assert fwd.protospacer == GUIDE

    def test_incomplete_pam_near_start_ignored_while_later_complete_extracted(self):
        # 'AGG' at index 19 has only 19 upstream nt (skipped),
        # while the second 'TGG' at index 42 has 20 upstream nt (extracted at 22..45).
        seq = "A" * 19 + "AGG" + "ACGTACGTACGTACGTACGT" + "TGG"
        cands = find_pam_candidates(seq, sequence_id="boundary_mix", strands="+")
        assert len(cands) == 1
        assert cands[0].coordinates == (22, 45)
        assert cands[0].pam == "TGG"
        assert cands[0].protospacer == "ACGTACGTACGTACGTACGT"


class TestCpuGpuParityEdgeCases:
    """Tests for CPU/GPU parity across duplicates, boundaries, and mocked CUDA."""

    def test_cpu_vs_gpu_fallback_parity_on_duplicates_and_boundaries(self):
        seq = (
            "CCA" + reverse_complement(GUIDE)          # 0-mm rev at (0, 23)
            + "ATAT"
            + "TCGTACGTACGTACGTACGA" + "AGG"           # 2-mm fwd at (27, 50)
            + "ATAT"
            + GUIDE + "TGG"                            # 0-mm fwd at (54, 77)
        )
        cands = find_pam_candidates(seq, sequence_id="parity_edge")
        cpu_res = align_candidates_cpu(GUIDE, cands)
        gpu_res = align_candidates_gpu(
            GUIDE, cands, batch_size=2, allow_cpu_fallback=True
        )
        assert gpu_res == cpu_res

    def test_engine_cpu_vs_mocked_cuda_parity_with_ranking_and_filtering(self):
        seq = (
            "TCGTACGTACGTACGTACGA" + "AGG"             # 2-mm fwd (pos 0, 19)
            + "ATAT"
            + "CCA" + reverse_complement(GUIDE)        # 0-mm rev
            + "ATAT"
            + GUIDE + "TGG"                            # 0-mm fwd
        )
        cpu_out = run_search(GUIDE, seq, sequence_id="eng_parity", backend="cpu", max_mismatches=1)
        assert len(cpu_out.results) == 2
        assert all(r.mismatch_count == 0 for r in cpu_out.results)

        all_cands = find_pam_candidates(seq, sequence_id="eng_parity")
        expected_gpu_aligned = align_candidates_gpu(
            GUIDE, all_cands, batch_size=2, allow_cpu_fallback=True
        )

        with (
            patch("geneweaver.engine.is_cuda_available", return_value=True),
            patch("geneweaver.engine.align_candidates_gpu", return_value=expected_gpu_aligned) as mock_gpu,
        ):
            gpu_out = run_search(
                GUIDE, seq, sequence_id="eng_parity", backend="gpu", max_mismatches=1, batch_size=2
            )
            assert gpu_out.actual_backend == "gpu"
            assert gpu_out.device == "cuda"
            assert gpu_out.used_fallback is False
            assert gpu_out.results == cpu_out.results
            mock_gpu.assert_called_once()
