"""
Unit and integration tests for repeatable CPU/GPU benchmarking (benchmark.py).
"""

from pathlib import Path
import sys
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.benchmark import (
    BenchmarkRecord,
    benchmark_records_to_json,
    export_benchmark_to_json,
    generate_synthetic_candidates,
    load_benchmark_records_from_json,
    run_benchmark_case,
    run_benchmark_suite,
)
from geneweaver.engine import run_fasta_search
from geneweaver.gpu_alignment import is_cuda_available


GUIDE = "ACGTACGTACGTACGTACGT"


class TestSyntheticBenchmarkGeneration:
    """Tests for deterministic synthetic candidate generation."""

    def test_generate_synthetic_candidates_counts_and_validity(self):
        cands = generate_synthetic_candidates(10, guide=GUIDE)
        assert len(cands) == 10
        assert all(len(c.protospacer) == 20 for c in cands)
        assert {c.strand for c in cands} == {"+", "-"}

    def test_generate_zero_and_invalid_count(self):
        assert generate_synthetic_candidates(0) == []
        with pytest.raises(ValueError, match="non-negative integer"):
            generate_synthetic_candidates(-1)


class TestBenchmarkExecutionAndSerialization:
    """Tests for benchmark execution, JSON export/load, and validation."""

    def test_run_benchmark_case_cpu_and_honest_gpu_reporting(self):
        cands = generate_synthetic_candidates(200, guide=GUIDE)
        rec = run_benchmark_case(
            guide=GUIDE,
            candidates=cands,
            batch_size=64,
            repeats=3,
            warmup_runs=1,
        )
        assert isinstance(rec, BenchmarkRecord)
        assert rec.input_size == 200
        assert rec.batch_size == 64
        assert rec.repeats == 3
        assert rec.warmup_runs == 1
        assert rec.cpu_median_seconds >= 0.0

        if not is_cuda_available():
            assert rec.gpu_available is False
            assert rec.gpu_device_name is None
            assert rec.gpu_compute_median_seconds is None
            assert rec.gpu_transfer_median_seconds is None
            assert rec.gpu_end_to_end_median_seconds is None
            assert rec.gpu_throughput_cps is None
            assert "unavailable" in rec.notes.lower()

    def test_run_benchmark_suite_multiple_sizes_and_batches(self):
        records = run_benchmark_suite(
            guide=GUIDE,
            input_sizes=(50, 150),
            batch_sizes=(32, 64),
            repeats=2,
            warmup_runs=1,
        )
        assert len(records) == 4
        assert [(r.input_size, r.batch_size) for r in records] == [
            (50, 32),
            (50, 64),
            (150, 32),
            (150, 64),
        ]

    def test_benchmark_json_roundtrip(self, tmp_path: Path):
        records = run_benchmark_suite(
            guide=GUIDE,
            input_sizes=(40,),
            batch_sizes=(20,),
            repeats=2,
            warmup_runs=0,
        )
        out_path = tmp_path / "bench.json"
        export_benchmark_to_json(records, out_path)
        loaded = load_benchmark_records_from_json(out_path.read_text(encoding="utf-8"))
        assert loaded == records

    def test_invalid_benchmark_parameters_rejected(self):
        cands = generate_synthetic_candidates(5, guide=GUIDE)
        with pytest.raises(ValueError, match="batch_size"):
            run_benchmark_case(GUIDE, cands, batch_size=0)
        with pytest.raises(ValueError, match="repeats"):
            run_benchmark_case(GUIDE, cands, repeats=0)
        with pytest.raises(ValueError, match="warmup_runs"):
            run_benchmark_case(GUIDE, cands, warmup_runs=-1)
        with pytest.raises(ValueError, match="Invalid benchmark JSON"):
            load_benchmark_records_from_json('{"foo": []}')

    def test_synthetic_benchmark_fasta_dataset(self):
        fasta_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "geneweaver_synthetic_benchmark.fasta"
        )
        assert fasta_path.exists()
        out = run_fasta_search(guide=GUIDE, fasta_path=fasta_path, backend="cpu")
        assert len(out.results) == 4
        # Ranked: 2 exact matches (+ and -), 1-mismatch, 2-mismatch; negative control skipped
        assert [r.mismatch_count for r in out.results] == [0, 0, 1, 2]
        assert {r.strand for r in out.results[:2]} == {"+", "-"}
