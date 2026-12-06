"""
Focused unit tests for dashboard helper logic in app.py.
"""

from pathlib import Path
import sys
import pytest

# Ensure repo root and src/ are on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from app import (
    DEFAULT_GUIDE,
    SAMPLE_FASTA_PATH,
    execute_dashboard_search,
    format_candidates_for_table,
)


class TestDashboardHelpers:
    """Tests for dashboard search dispatch and table formatting."""

    def test_sample_fasta_search_via_dashboard_helper(self):
        out = execute_dashboard_search(
            guide=DEFAULT_GUIDE,
            use_sample_fasta=True,
            sample_fasta_path=SAMPLE_FASTA_PATH,
            backend="cpu",
            strands="+-",
            max_mismatches=None,
        )
        assert out.actual_backend == "cpu"
        assert len(out.results) == 4
        assert out.results[0].mismatch_count == 0

        rows = format_candidates_for_table(out.results)
        assert len(rows) == 4
        assert rows[0]["Strand"] in ("+", "-")
        assert rows[0]["Mismatch Count"] == 0
        assert rows[0]["Mismatch Positions (0-based)"] == "-"
        assert rows[0]["PAM-Proximal (1-based)"] == "-"
        assert rows[0]["Score"] == 20.0

    def test_uploaded_fasta_bytes_search_and_filter(self):
        fasta_bytes = (
            b">target_locus\n"
            b"ACGTACGTACGTACGTACGTAGG\n"
            b">mismatch_locus\n"
            b"TCGTACGTACGTACGTACGTTGG\n"
        )
        out = execute_dashboard_search(
            guide="ACGTACGTACGTACGTACGT",
            use_sample_fasta=False,
            uploaded_bytes=fasta_bytes,
            backend="auto",
            strands="+",
            max_mismatches=0,
        )
        assert len(out.results) == 1
        assert out.results[0].sequence_id == "target_locus"
        assert out.results[0].mismatch_count == 0

    def test_dashboard_validation_errors(self):
        with pytest.raises(ValueError, match="enter a 20-nucleotide guide"):
            execute_dashboard_search(guide="   ", use_sample_fasta=True)

        with pytest.raises(ValueError, match="upload a FASTA file"):
            execute_dashboard_search(
                guide=DEFAULT_GUIDE, use_sample_fasta=False, uploaded_bytes=None
            )

        with pytest.raises(ValueError, match="Uploaded FASTA file is empty"):
            execute_dashboard_search(
                guide=DEFAULT_GUIDE, use_sample_fasta=False, uploaded_bytes=b""
            )

        with pytest.raises(FileNotFoundError, match="Sample FASTA not found"):
            execute_dashboard_search(
                guide=DEFAULT_GUIDE,
                use_sample_fasta=True,
                sample_fasta_path=Path("non_existent_sample.fasta"),
            )
