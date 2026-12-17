
from dataclasses import dataclass
from typing import Iterable

from .scoring import calculate_risk_score, classify_risk


@dataclass
class OffTarget:
    sequence_id: str
    position: int
    strand: str
    protospacer: str
    pam: str
    mismatches: int
    score: float

    mismatch_positions: tuple[int, ...] = ()
    risk_score: float = 0.0
    risk_level: str = "LOW"


def find_mismatch_positions(guide: str, target: str) -> tuple[int, ...]:
    guide = guide.upper().replace("U", "T")
    target = target.upper().replace("U", "T")

    if len(guide) != len(target):
        raise ValueError("Guide and target must have equal lengths.")

    return tuple(
        index
        for index, (guide_base, target_base)
        in enumerate(zip(guide, target))
        if guide_base != target_base
    )


def count_mismatches(guide: str, target: str) -> int:
    return len(find_mismatch_positions(guide, target))


def align_pam_candidates(
    guide: str,
    candidates: Iterable,
    max_mismatches: int = 3,
) -> list[OffTarget]:

    guide = guide.upper().replace("U", "T")

    if len(guide) != 20 or any(base not in "ACGT" for base in guide):
        raise ValueError("Guide must contain exactly 20 valid DNA bases.")

    if max_mismatches < 0:
        raise ValueError("max_mismatches cannot be negative.")

    results = []

    for candidate in candidates:
        target = candidate.protospacer.upper()
        mismatch_positions = find_mismatch_positions(guide, target)

        if len(mismatch_positions) > max_mismatches:
            continue

        similarity = (1 - len(mismatch_positions) / len(guide)) * 100

        risk = calculate_risk_score(
            candidate.pam,
            list(mismatch_positions),
        )

        results.append(
            OffTarget(
                sequence_id=candidate.sequence_id,
                position=candidate.position,
                strand=candidate.strand,
                protospacer=target,
                pam=candidate.pam,
                mismatches=len(mismatch_positions),
                score=round(similarity, 2),
                mismatch_positions=mismatch_positions,
                risk_score=risk,
                risk_level=classify_risk(risk),
            )
        )

    return sorted(
        results,
        key=lambda item: (
            -item.risk_score,
            item.mismatches,
            item.sequence_id,
            item.position,
        ),
    )
