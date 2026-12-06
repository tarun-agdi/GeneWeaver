"""
Unit and integration tests for CSV and JSON export utilities (export.py).
"""

import csv
import io
import json
from pathlib import Path
import sys
import pytest

# Ensure src/ is on sys.path
src_path = Path(__file__).resolve().parent.parent / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from geneweaver.analysis import rank_candidates
from geneweaver.engine import run_search
from geneweaver.export import (
    CSV_COLUMNS,
    export_results_to_csv,
    export_results_to_json,
    results_to_csv_string,
    results_to_json_string,
)
from geneweaver.models import CandidateResult
from geneweaver.sequence import reverse_complement


GUIDE = "ACGTACGTACGTACGTACGT"
DUAL_SEQ = (
    "TCGTACGTACGTACGTACGA" + "AGG"             # 2-mm fwd (pos 0, 19) at (0, 23)
    + "ATAT"
    + "CCA" + reverse_complement(GUIDE)        # 0-mm rev at (27, 50)
)


class TestCsvExport:
    """Tests for CSV string and file export."""

    def test_csv_export_ranked_and_reverse_strand_results(self, tmp_path: Path):
        search_out = run_search(GUIDE, DUAL_SEQ, sequence_id="locus_csv", backend="cpu")
        out_path = tmp_path / "nested" / "results.csv"

        written = export_results_to_csv(search_out, out_path)
        assert written == out_path
        assert out_path.exists()

        rows = list(csv.DictReader(io.StringIO(out_path.read_text(encoding="utf-8"))))
        assert len(rows) == 2
        assert tuple(rows[0].keys()) == CSV_COLUMNS

        # Ranked: 0-mm reverse strand first, 2-mm forward strand second
        assert rows[0]["sequence_id"] == "locus_csv"
        assert rows[0]["start"] == "27"
        assert rows[0]["end"] == "50"
        assert rows[0]["strand"] == "-"
        assert rows[0]["protospacer"] == GUIDE
        assert rows[0]["pam"] == "TGG"
        assert rows[0]["mismatch_count"] == "0"
        assert rows[0]["mismatch_positions"] == ""
        assert rows[0]["score"] == "20.0"

        assert rows[1]["start"] == "0"
        assert rows[1]["end"] == "23"
        assert rows[1]["strand"] == "+"
        assert rows[1]["pam"] == "AGG"
        assert rows[1]["mismatch_count"] == "2"
        assert rows[1]["mismatch_positions"] == "0;19"
        assert rows[1]["score"] == "16.0"

    def test_csv_export_empty_results(self, tmp_path: Path):
        csv_str = results_to_csv_string([])
        lines = csv_str.strip().splitlines()
        assert len(lines) == 1
        assert lines[0] == ",".join(CSV_COLUMNS)

        empty_search = run_search(GUIDE, "ATATATATATATATATATATATATA", backend="cpu")
        out_path = tmp_path / "empty.csv"
        export_results_to_csv(empty_search, out_path)
        rows = list(csv.DictReader(io.StringIO(out_path.read_text(encoding="utf-8"))))
        assert rows == []


class TestJsonExport:
    """Tests for JSON string and file export."""

    def test_json_export_search_result_preserves_types_and_metadata(self, tmp_path: Path):
        search_out = run_search(GUIDE, DUAL_SEQ, sequence_id="locus_json", backend="cpu")
        out_path = tmp_path / "results.json"

        written = export_results_to_json(search_out, out_path)
        assert written == out_path
        data = json.loads(out_path.read_text(encoding="utf-8"))

        assert data["total_candidates"] == 2
        assert data["metadata"]["actual_backend"] == "cpu"
        assert len(data["candidates"]) == 2

        rev_cand = data["candidates"][0]
        assert rev_cand["sequence_id"] == "locus_json"
        assert rev_cand["start"] == 27
        assert rev_cand["end"] == 50
        assert rev_cand["strand"] == "-"
        assert rev_cand["protospacer"] == GUIDE
        assert rev_cand["pam"] == "TGG"
        assert rev_cand["mismatch_count"] == 0
        assert rev_cand["mismatch_positions"] == []
        assert rev_cand["score"] == 20.0
        assert isinstance(rev_cand["start"], int)
        assert isinstance(rev_cand["score"], float)

        fwd_cand = data["candidates"][1]
        assert fwd_cand["mismatch_count"] == 2
        assert fwd_cand["mismatch_positions"] == [0, 19]
        assert fwd_cand["score"] == 16.0

    def test_json_export_filtered_and_ranked_list(self):
        filtered = run_search(GUIDE, DUAL_SEQ, backend="cpu", max_mismatches=0)
        ranked = rank_candidates(filtered.results)
        data = json.loads(results_to_json_string(ranked))

        assert data["total_candidates"] == 1
        assert "metadata" not in data
        assert data["candidates"][0]["strand"] == "-"
        assert data["candidates"][0]["mismatch_count"] == 0

    def test_json_export_empty_results(self, tmp_path: Path):
        data = json.loads(results_to_json_string([]))
        assert data == {"total_candidates": 0, "candidates": []}

        out_path = tmp_path / "empty.json"
        export_results_to_json([], out_path)
        assert json.loads(out_path.read_text(encoding="utf-8")) == {
            "total_candidates": 0,
            "candidates": [],
        }


class TestExportValidation:
    """Tests for invalid export inputs."""

    def test_invalid_results_input_raises_type_error(self):
        for bad in (None, "ACGT", 123, [{"sequence_id": "s1"}]):
            with pytest.raises(TypeError):
                results_to_csv_string(bad)  # type: ignore[arg-type]
            with pytest.raises(TypeError):
                results_to_json_string(bad)  # type: ignore[arg-type]

    def test_invalid_file_path_raises_type_error(self):
        with pytest.raises(TypeError, match="file_path must be a str or Path"):
            export_results_to_csv([], 123)  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="file_path must be a str or Path"):
            export_results_to_json([], None)  # type: ignore[arg-type]
