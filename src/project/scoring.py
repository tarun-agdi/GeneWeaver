
from dataclasses import dataclass
from typing import Any


PAM_WEIGHTS = {
    "NGG": 1.0,
    "NAG": 0.6,
}

# Guide-oriented positions:
# 0 = PAM-distal, 19 = PAM-proximal.
SEED_START = 10
TOTAL_GUIDE_LENGTH = 20


@dataclass
class OffTargetScore:
    sequence_id: str
    position: int
    pam: str
    mismatch_count: int
    risk_score: float
    risk_level: str


def classify_risk(score: float) -> str:
    if score >= 75:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    return "LOW"


def calculate_risk_score(
    pam: str,
    mismatch_positions: list[int]
) -> float:

    pam = pam.upper()

    # Identify PAM strength.
    if pam.endswith("GG") and len(pam) == 3:
        pam_weight = PAM_WEIGHTS["NGG"]
    elif pam.endswith("AG") and len(pam) == 3:
        pam_weight = PAM_WEIGHTS["NAG"]
    else:
        pam_weight = 0.0

    penalty = 0.0

    for position in mismatch_positions:

        if not 0 <= position < TOTAL_GUIDE_LENGTH:
            raise ValueError(
                f"Invalid mismatch position: {position}"
            )

        # PAM-proximal seed mismatches receive
        # a larger heuristic penalty.
        if position >= SEED_START:
            penalty += 0.12
        else:
            penalty += 0.06

    score = pam_weight * max(0.0, 1.0 - penalty) * 100

    return round(score, 2)


def score_candidate(
    candidate: Any,
    mismatch_positions: list[int]
) -> OffTargetScore:

    score = calculate_risk_score(
        candidate.pam,
        mismatch_positions
    )

    return OffTargetScore(
        sequence_id=candidate.sequence_id,
        position=candidate.start,
        pam=candidate.pam,
        mismatch_count=len(mismatch_positions),
        risk_score=score,
        risk_level=classify_risk(score)
    )


def rank_candidates(scored_candidates: list) -> list:
    """Rank candidates from highest to lowest heuristic risk."""

    return sorted(
        scored_candidates,
        key=lambda item: item.risk_score,
        reverse=True
    )
