"""
Unit and integration tests for basic performance summary utilities (performance.py).
"""

from pathlib import Path
import sys
from unittest.mock import patch
import pytest

# Ensure src/ and repo root are on sys.path
repo_root = Path(__file__).resolve().parent.parent
src_path = repo_root / "src"
for p in (str(src_path), str(repo_root)):
    if p not in sys.path:
        sys.path.insert(0, p)

from app import SAMPLE_FASTA_PATH, execute_timed_dashboard_search, format_performance_summary
from geneweaver.alignment import align_candidates_cpu
from geneweaver.performance import (
    PerformanceSummary,
    TimedSearchResult,
    compute_throughput,
    run_timed_fasta_search,
    run_timed_search,
)
from geneweaver.scanner import find_pam_candidates


GUIDE = "ACGTACGTACGTACGTACGT"
SAMPLE_SEQ = (
    GUIDE + "TGG"
    + "ATAT"
    + "CCA" + "ACGTACGTACGTACGTACGA"
)


class TestComputeThroughput:
    """Tests for safe throughput calculation."""

    def test_positive_count_and_duration(self):
        assert compute_throughput(100, 0.5) == pytest.approx(200.0)

    def test_zero_or_negative_edges_return_none(self):
        assert compute_throughput(0, 1.0) is None
        assert compute_throughput(10, 0.0) is None
        assert compute_throughput(10, -0.1) is None


class TestTimedSearchExecution:
    """Tests for run_timed_search and run_timed_fasta_search."""

    def test_timed_cpu_search_reports_metrics_and_preserves_scores(self):
        timed = run_timed_search(GUIDE, SAMPLE_SEQ, sequence_id="s1", backend="cpu")
        assert isinstance(timed, TimedSearchResult)
        s = timed.summary
        assert isinstance(s, PerformanceSummary)
        assert s.requested_backend == "cpu"
        assert s.actual_backend == "cpu"
        assert s.device == "cpu"
        assert s.used_fallback is False
        assert s.cuda_synchronized is False
        assert s.candidates_processed == 2
        assert s.elapsed_seconds >= 0.0
        assert "CPU wall-clock" in s.timing_note
        assert timed.search_result.results[0].score == 20.0

    def test_empty_results_handle_throughput_safely(self):
        timed = run_timed_search(GUIDE, "ATATATATATATATATATATATATA", backend="cpu")
        assert timed.summary.candidates_processed == 0
        assert timed.summary.candidates_per_second is None

    def test_zero_duration_edge_case_returns_none_throughput(self):
        with patch("geneweaver.performance.time.perf_counter", side_effect=[10.0, 10.0]):
            timed = run_timed_search(GUIDE, SAMPLE_SEQ, backend="cpu")
            assert timed.summary.elapsed_seconds == 0.0
            assert timed.summary.candidates_processed == 2
            assert timed.summary.candidates_per_second is None

    def test_gpu_fallback_distinguished_from_actual_gpu(self):
        with patch("geneweaver.engine.is_cuda_available", return_value=False):
            timed = run_timed_search(
                GUIDE, SAMPLE_SEQ, backend="gpu", allow_cpu_fallback=True
            )
            s = timed.summary
            assert s.requested_backend == "gpu"
            assert s.actual_backend == "cpu"
            assert s.device == "cpu"
            assert s.used_fallback is True
            assert s.cuda_synchronized is False
            assert "CPU fallback" in s.timing_note

    def test_mocked_gpu_without_torch_cuda_notes_unsynchronized(self):
        cands = find_pam_candidates(SAMPLE_SEQ, sequence_id="s1")
        expected = align_candidates_cpu(GUIDE, cands)
        with (
            patch("geneweaver.engine.is_cuda_available", return_value=True),
            patch("geneweaver.engine.align_candidates_gpu", return_value=expected),
            patch("geneweaver.performance.is_cuda_available", return_value=False),
        ):
            timed = run_timed_search(GUIDE, SAMPLE_SEQ, sequence_id="s1", backend="gpu")
            s = timed.summary
            assert s.actual_backend == "gpu"
            assert s.device == "cuda"
            assert s.cuda_synchronized is False
            assert "without CUDA hardware synchronization" in s.timing_note

    def test_timed_fasta_search_and_dashboard_formatting(self):
        timed = run_timed_fasta_search(
            guide="GUCGAUCGAUCGAUCGAUCA",
            fasta_path=SAMPLE_FASTA_PATH,
            backend="cpu",
        )
        assert timed.summary.candidates_processed == 4

        dash_timed = execute_timed_dashboard_search(
            guide="GUCGAUCGAUCGAUCGAUCA",
            use_sample_fasta=True,
            sample_fasta_path=SAMPLE_FASTA_PATH,
            backend="cpu",
        )
        formatted = format_performance_summary(dash_timed.summary)
        assert formatted["Backend"] == "CPU"
        assert formatted["Device"] == "CPU"
        assert formatted["Execution Time"].endswith(" ms")
        assert formatted["Throughput"].endswith(" cand/s") or formatted["Throughput"] == "N/A"
