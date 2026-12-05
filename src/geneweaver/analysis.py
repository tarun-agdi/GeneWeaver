"""
Candidate analysis, ranking, PAM-proximal mismatch reporting, and filtering.

Note:
    Ranking and mismatch filtering are based purely on ungapped sequence-comparison
    metrics (``mismatch_count`` and ``score``). They are NOT biological
    cleavage-risk predictions.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import List, Optional, Sequence, Tuple

from geneweaver.models import CandidateResult

__all__ = [
    "validate_max_mismatches",
    "rank_candidates",
    "filter_candidates_by_mismatches",
    "get_pam_proximal_mismatch_positions",
]


def _validate_candidates_iterable(
    candidates: Sequence[CandidateResult],
) -> List[CandidateResult]:
    """Validate that candidates is an iterable of CandidateResult objects."""
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError(
            f"candidates must be an iterable of CandidateResult instances, got {type(candidates).__name__}"
        )
    candidate_list = list(candidates)
    for item in candidate_list:
        if not isinstance(item, CandidateResult):
            raise TypeError(
                f"Each item in candidates must be a CandidateResult instance, got {type(item).__name__}"
            )
    return candidate_list


def validate_max_mismatches(max_mismatches: Optional[int]) -> Optional[int]:
    """Validate the optional max_mismatches threshold.

    Args:
        max_mismatches: Non-negative integer threshold, or None for no filtering.

    Returns:
        Validated integer threshold or None.

    Raises:
        TypeError: If max_mismatches is a boolean or non-integer.
        ValueError: If max_mismatches is negative.
    """
    if max_mismatches is None:
        return None
    if type(max_mismatches) is not int:
        raise TypeError(
            f"max_mismatches must be a non-negative integer or None, got {type(max_mismatches).__name__}"
        )
    if max_mismatches < 0:
        raise ValueError(
            f"max_mismatches must be >= 0, got {max_mismatches}"
        )
    return max_mismatches


def rank_candidates(candidates: Sequence[CandidateResult]) -> List[CandidateResult]:
    """Rank candidates using transparent computational search criteria.

    Ranking order:
        1. Lower ``mismatch_count`` ranks higher.
        2. Higher ``score`` ranks higher.
        3. Deterministic tie-break by ``(sequence_id, start, end, strand, protospacer, pam)``.

    This is a deterministic search-metric ranking, not a biological
    cleavage-risk prediction.
    """
    candidate_list = _validate_candidates_iterable(candidates)
    return sorted(
        candidate_list,
        key=lambda c: (
            c.mismatch_count,
            -c.score,
            c.sequence_id,
            c.start,
            c.end,
            c.strand,
            c.protospacer,
            c.pam,
        ),
    )


def filter_candidates_by_mismatches(
    candidates: Sequence[CandidateResult],
    max_mismatches: Optional[int] = None,
) -> List[CandidateResult]:
    """Filter candidates to those with mismatch_count <= max_mismatches.

    Args:
        candidates: Sequence of ``CandidateResult`` objects.
        max_mismatches: Maximum allowed mismatches (inclusive), or None for no filter.

    Returns:
        New list of ``CandidateResult`` objects matching the filter.
    """
    threshold = validate_max_mismatches(max_mismatches)
    candidate_list = _validate_candidates_iterable(candidates)
    if threshold is None:
        return candidate_list
    return [c for c in candidate_list if c.mismatch_count <= threshold]


def get_pam_proximal_mismatch_positions(
    candidate: CandidateResult,
) -> Tuple[int, ...]:
    """Compute 1-based mismatch positions relative to the PAM-proximal end.

    Convention:
        In ``CandidateResult``, ``protospacer`` is always stored in 5' -> 3'
        target-strand orientation (with the PAM immediately adjacent at the 3'
        end of the protospacer) for both '+' and '-' strands.
        ``mismatch_positions`` stores 0-based indices (``0`` = 5' PAM-distal,
        ``len(protospacer) - 1`` = 3' PAM-proximal).

        This function converts each 0-based index ``pos`` into a 1-based
        distance from the PAM-proximal end: ``len(protospacer) - pos``,
        returned in ascending order (closest to PAM first):
            - ``1``: immediately adjacent to the PAM (``pos == 19`` for 20-nt)
            - ``20``: farthest from the PAM (``pos == 0`` for 20-nt)
    """
    if not isinstance(candidate, CandidateResult):
        raise TypeError(
            f"candidate must be a CandidateResult instance, got {type(candidate).__name__}"
        )

    proto_len = len(candidate.protospacer)
    return tuple(sorted(proto_len - pos for pos in candidate.mismatch_positions))
