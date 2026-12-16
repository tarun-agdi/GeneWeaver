
from types import SimpleNamespace

from geneweaver.scoring import (
    calculate_risk_score,
    score_candidate,
    rank_candidates,
)


def test_canonical_pam():
    score = calculate_risk_score("AGG", [])
    assert score == 100.0


def test_alternative_pam():
    score = calculate_risk_score("AAG", [])
    assert score == 60.0


def test_seed_mismatch_penalty():
    score = calculate_risk_score("AGG", [15])
    assert score == 88.0


def test_candidate_scoring():
    candidate = SimpleNamespace(
        sequence_id="chr1",
        start=100,
        pam="AGG"
    )

    result = score_candidate(candidate, [15, 16])

    assert result.sequence_id == "chr1"
    assert result.mismatch_count == 2
    assert result.risk_score == 76.0


def test_candidate_ranking():
    high = SimpleNamespace(risk_score=90)
    low = SimpleNamespace(risk_score=30)

    ranked = rank_candidates([low, high])

    assert ranked[0].risk_score == 90
