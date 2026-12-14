
import pytest

from src.scoring.mutation_scoring import (
    score_candidate,
    rank_candidates
)


def test_perfect_match():
    result = score_candidate("ATGCGT", "ATGCGT")

    assert result["mismatch_count"] == 0
    assert result["match_percentage"] == 100.0


def test_one_mismatch():
    result = score_candidate("ATGCGT", "ATGAGT")

    assert result["mismatch_count"] == 1
    assert result["match_percentage"] == 83.33


def test_all_mismatches():
    result = score_candidate("AAAA", "TTTT")

    assert result["mismatch_count"] == 4
    assert result["match_percentage"] == 0.0


def test_different_lengths():
    with pytest.raises(ValueError):
        score_candidate("ATGC", "ATG")


def test_empty_sequence():
    with pytest.raises(ValueError):
        score_candidate("", "")


def test_candidate_ranking():
    candidates = [
        {"candidate_id": "C1", "sequence": "ATGAGT"},
        {"candidate_id": "C2", "sequence": "ATGCGT"},
        {"candidate_id": "C3", "sequence": "ATGATT"}
    ]

    results = rank_candidates("ATGCGT", candidates)

    assert results[0]["candidate_id"] == "C2"
    assert results[0]["match_percentage"] == 100.0
