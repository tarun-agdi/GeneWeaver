"""
Unit and integration tests for the unified CPU/GPU search engine (engine.py).
"""

from pathlib import Path
import sys
from unittest.mock import patch
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.alignment import align_candidates_cpu, search_and_align_cpu
from geneweaver.engine import SearchResult, align_candidates, run_fasta_search, run_search
from geneweaver.models import CandidateResult
from geneweaver.scanner import find_pam_candidates


SAMPLE_GUIDE = "ACGTACGTACGTACGTACGT"
SAMPLE_SEQ = (
    "ACGTACGTACGTACGTACGT" + "TGG"  # fwd perfect match at (0, 23)
    + "ATAT"
    + "CCA" + "ACGTACGTACGTACGTACGA"  # rev 1-mismatch at (27, 50)
)


class TestCpuBackend:
    """Tests for explicit backend='cpu' execution."""

    def test_run_search_cpu_both_strands(self):
        out = run_search(
            guide=SAMPLE_GUIDE,
            sequence=SAMPLE_SEQ,
            sequence_id="locus_1",
            backend="cpu",
        )
        assert isinstance(out, SearchResult)
        assert out.requested_backend == "cpu"
        assert out.actual_backend == "cpu"
        assert out.device == "cpu"
        assert out.used_fallback is False

        expected = search_and_align_cpu(SAMPLE_GUIDE, SAMPLE_SEQ, sequence_id="locus_1")
        assert out.results == expected
        assert len(out.results) == 2
        assert {r.strand for r in out.results} == {"+", "-"}
        assert all(isinstance(r, CandidateResult) for r in out.results)

    def test_run_fasta_search_cpu(self):
        fasta_path = Path(__file__).resolve().parent.parent / "data" / "sample.fasta"
        out = run_fasta_search(
            guide="GUCGAUCGAUCGAUCGAUCA",
            fasta_path=fasta_path,
            backend="cpu",
        )
        assert out.actual_backend == "cpu"
        assert out.used_fallback is False
        assert len(out.results) == 4
        assert out.results[0].mismatch_count == 0
        assert out.results[0].score == 20.0


class TestGpuAndAutoBackendSelection:
    """Tests for backend='gpu' and backend='auto' including mocked CUDA paths."""

    def test_gpu_requested_without_cuda_uses_transparent_fallback(self):
        with patch("geneweaver.engine.is_cuda_available", return_value=False):
            out = run_search(
                guide=SAMPLE_GUIDE,
                sequence=SAMPLE_SEQ,
                sequence_id="locus_1",
                backend="gpu",
                allow_cpu_fallback=True,
            )
            assert out.requested_backend == "gpu"
            assert out.actual_backend == "cpu"
            assert out.device == "cpu"
            assert out.used_fallback is True
            assert len(out.results) == 2

    def test_gpu_requested_without_cuda_and_fallback_disabled_raises(self):
        with patch("geneweaver.engine.is_cuda_available", return_value=False):
            with pytest.raises(RuntimeError, match="CUDA is unavailable"):
                run_search(
                    guide=SAMPLE_GUIDE,
                    sequence=SAMPLE_SEQ,
                    backend="gpu",
                    allow_cpu_fallback=False,
                )

    def test_auto_selects_cpu_when_cuda_unavailable(self):
        with patch("geneweaver.engine.is_cuda_available", return_value=False):
            out = run_search(
                guide=SAMPLE_GUIDE,
                sequence=SAMPLE_SEQ,
                backend="auto",
            )
            assert out.requested_backend == "auto"
            assert out.actual_backend == "cpu"
            assert out.device == "cpu"
            assert out.used_fallback is False
            assert len(out.results) == 2

    def test_auto_and_gpu_dispatch_to_gpu_when_cuda_available(self):
        cands = find_pam_candidates(SAMPLE_SEQ, sequence_id="locus_1")
        cpu_expected = align_candidates_cpu(SAMPLE_GUIDE, cands)

        with (
            patch("geneweaver.engine.is_cuda_available", return_value=True),
            patch("geneweaver.engine.align_candidates_gpu", return_value=cpu_expected) as mock_gpu,
        ):
            out_auto = run_search(
                guide=SAMPLE_GUIDE,
                sequence=SAMPLE_SEQ,
                sequence_id="locus_1",
                backend="auto",
                batch_size=16,
            )
            assert out_auto.requested_backend == "auto"
            assert out_auto.actual_backend == "gpu"
            assert out_auto.device == "cuda"
            assert out_auto.used_fallback is False
            assert out_auto.results == cpu_expected
            mock_gpu.assert_called_once()
            assert mock_gpu.call_args.kwargs["device"] == "cuda"
            assert mock_gpu.call_args.kwargs["batch_size"] == 16

    def test_align_candidates_with_mocked_gpu(self):
        cands = find_pam_candidates(SAMPLE_SEQ, sequence_id="locus_1")
        cpu_expected = align_candidates_cpu(SAMPLE_GUIDE, cands)

        with (
            patch("geneweaver.engine.is_cuda_available", return_value=True),
            patch("geneweaver.engine.align_candidates_gpu", return_value=cpu_expected) as mock_gpu,
        ):
            out = align_candidates(SAMPLE_GUIDE, cands, backend="gpu")
            assert out.actual_backend == "gpu"
            assert out.device == "cuda"
            assert out.used_fallback is False
            assert out.results == cpu_expected
            mock_gpu.assert_called_once()


class TestValidationAndErrorHandling:
    """Tests for invalid backend names and invalid sequence inputs."""

    def test_invalid_backend_name_raises_value_error(self):
        with pytest.raises(ValueError, match="Invalid backend"):
            run_search(SAMPLE_GUIDE, SAMPLE_SEQ, backend="tpu")

    def test_non_string_backend_raises_type_error(self):
        with pytest.raises(TypeError, match="backend must be a string"):
            run_search(SAMPLE_GUIDE, SAMPLE_SEQ, backend=123)  # type: ignore[arg-type]

    def test_invalid_guide_sequence_raises_value_error(self):
        with pytest.raises(ValueError, match="exactly 20 nucleotides"):
            run_search("ACGT", SAMPLE_SEQ, backend="cpu")

        with pytest.raises(ValueError, match=r"Invalid character\(s\)"):
            run_search("ACGTACGTACGTACGTACGN", SAMPLE_SEQ, backend="cpu")

    def test_invalid_reference_sequence_raises_value_error(self):
        with pytest.raises(ValueError, match=r"Invalid character\(s\)"):
            run_search(SAMPLE_GUIDE, "ACGTACGTACGTACGTACGNNAGG", backend="cpu")

        with pytest.raises(ValueError, match="Sequence cannot be empty"):
            run_search(SAMPLE_GUIDE, "", backend="cpu")


class TestAutomaticRankingIntegration:
    """Tests verifying automatic ranking in run_search() and run_fasta_search()."""

    def test_run_search_automatically_ranks_by_mismatches_and_score(self):
        # Forward site at (0, 23) has 1 mismatch; reverse site at (27, 50) has 0 mismatches
        seq = (
            "TCGTACGTACGTACGTACGT" + "TGG"
            + "ATAT"
            + "CCA" + "ACGTACGTACGTACGTACGT"
        )
        out = run_search(guide=SAMPLE_GUIDE, sequence=seq, sequence_id="rank_seq", backend="cpu")
        assert len(out.results) == 2
        assert [r.mismatch_count for r in out.results] == [0, 1]
        assert out.results[0].strand == "-"
        assert out.results[1].strand == "+"

    def test_run_search_sort_by_coordinate_preserves_coordinate_order(self):
        seq = (
            "TCGTACGTACGTACGTACGT" + "TGG"
            + "ATAT"
            + "CCA" + "ACGTACGTACGTACGTACGT"
        )
        out = run_search(
            guide=SAMPLE_GUIDE,
            sequence=seq,
            sequence_id="coord_seq",
            backend="cpu",
            sort_by_coordinate=True,
        )
        assert [r.start for r in out.results] == [0, 27]

    def test_run_fasta_search_automatically_ranks_across_records(self, tmp_path: Path):
        fasta = tmp_path / "ranked.fasta"
        fasta.write_text(
            ">two_mm\n" + "TTGTACGTACGTACGTACGT" + "AGG\n"
            ">zero_mm\n" + "ACGTACGTACGTACGTACGT" + "TGG\n"
            ">one_mm\n" + "TCGTACGTACGTACGTACGT" + "CGG\n",
            encoding="utf-8",
        )
        out = run_fasta_search(guide=SAMPLE_GUIDE, fasta_path=fasta, backend="cpu")
        assert [r.sequence_id for r in out.results] == ["zero_mm", "one_mm", "two_mm"]
        assert [r.mismatch_count for r in out.results] == [0, 1, 2]
