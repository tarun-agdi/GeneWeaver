"""
CSV and JSON export utilities for GeneWeaver search results.

Reuses ``CandidateResult.to_dict()`` and accepts either ``SearchResult`` or a
sequence of ``CandidateResult`` objects.
"""

from __future__ import annotations

from collections.abc import Iterable
import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Union

from geneweaver.engine import SearchResult
from geneweaver.models import CandidateResult

CSV_COLUMNS = (
    "sequence_id",
    "start",
    "end",
    "strand",
    "protospacer",
    "pam",
    "mismatch_count",
    "mismatch_positions",
    "score",
)

__all__ = [
    "CSV_COLUMNS",
    "results_to_csv_string",
    "export_results_to_csv",
    "results_to_json_string",
    "export_results_to_json",
]

ResultsInput = Union[SearchResult, Sequence[CandidateResult]]


def _extract_candidates(
    results: ResultsInput,
) -> tuple[List[CandidateResult], Dict[str, Any] | None]:
    """Extract CandidateResult list and optional SearchResult metadata."""
    if isinstance(results, SearchResult):
        candidates = results.results
        metadata: Dict[str, Any] | None = {
            "requested_backend": results.requested_backend,
            "actual_backend": results.actual_backend,
            "device": results.device,
            "used_fallback": results.used_fallback,
        }
        return list(candidates), metadata

    if isinstance(results, (str, bytes)) or not isinstance(results, Iterable):
        raise TypeError(
            f"results must be a SearchResult or iterable of CandidateResult, got {type(results).__name__}"
        )

    candidate_list = list(results)
    for item in candidate_list:
        if not isinstance(item, CandidateResult):
            raise TypeError(
                f"Each item in results must be a CandidateResult, got {type(item).__name__}"
            )
    return candidate_list, None


def _candidate_to_export_dict(candidate: CandidateResult) -> Dict[str, Any]:
    """Build a standardized export dictionary reusing CandidateResult.to_dict()."""
    raw = candidate.to_dict()
    return {
        "sequence_id": raw["sequence_id"],
        "start": raw["start"],
        "end": raw["end"],
        "strand": raw["strand"],
        "protospacer": raw["protospacer"],
        "pam": raw["pam"],
        "mismatch_count": raw["mismatch_count"],
        "mismatch_positions": raw["mismatch_positions"],
        "score": raw["score"],
    }


def results_to_csv_string(results: ResultsInput) -> str:
    """Serialize search results to a CSV-formatted string."""
    candidates, _ = _extract_candidates(results)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()

    for candidate in candidates:
        row = _candidate_to_export_dict(candidate)
        row["mismatch_positions"] = ";".join(str(p) for p in row["mismatch_positions"])
        writer.writerow(row)

    return buffer.getvalue()


def export_results_to_csv(
    results: ResultsInput, file_path: Union[str, Path]
) -> Path:
    """Write search results to a CSV file and return its Path."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(f"file_path must be a str or Path, got {type(file_path).__name__}")

    csv_text = results_to_csv_string(results)
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(csv_text, encoding="utf-8")
    return path


def results_to_json_string(
    results: ResultsInput, indent: int = 2
) -> str:
    """Serialize search results to a JSON-formatted string."""
    candidates, metadata = _extract_candidates(results)
    payload: Dict[str, Any] = {
        "total_candidates": len(candidates),
        "candidates": [_candidate_to_export_dict(c) for c in candidates],
    }
    if metadata is not None:
        payload["metadata"] = metadata

    return json.dumps(payload, indent=indent)


def export_results_to_json(
    results: ResultsInput, file_path: Union[str, Path], indent: int = 2
) -> Path:
    """Write search results to a JSON file and return its Path."""
    if not isinstance(file_path, (str, Path)):
        raise TypeError(f"file_path must be a str or Path, got {type(file_path).__name__}")

    json_text = results_to_json_string(results, indent=indent)
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json_text, encoding="utf-8")
    return path
