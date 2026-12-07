
def score_candidate(target_sequence, candidate_sequence):
    """Calculate basic sequence similarity."""

    target_sequence = target_sequence.upper()
    candidate_sequence = candidate_sequence.upper()

    if not target_sequence or not candidate_sequence:
        raise ValueError("DNA sequences cannot be empty.")

    if len(target_sequence) != len(candidate_sequence):
        raise ValueError(
            "Target and candidate sequences must have equal lengths."
        )

    mismatch_count = sum(
        target_base != candidate_base
        for target_base, candidate_base
        in zip(target_sequence, candidate_sequence)
    )

    match_count = len(target_sequence) - mismatch_count

    match_percentage = (
        match_count / len(target_sequence)
    ) * 100

    return {
        "mismatch_count": mismatch_count,
        "match_count": match_count,
        "match_percentage": round(match_percentage, 2)
    }


def rank_candidates(target_sequence, candidates):
    """
    Rank candidates by sequence similarity.

    Expected candidate structure:
    {
        "candidate_id": "candidate_001",
        "sequence": "ATGCGT",
        "start": 10,
        "end": 16,
        "pam_sequence": "AGG",
        "pam_present": True,
        "pam_proximity": "adjacent"
    }

    PAM fields are optional metadata, not part of the
    numerical score in this initial implementation.
    """

    results = []

    for candidate in candidates:

        score = score_candidate(
            target_sequence,
            candidate["sequence"]
        )

        result = {
            **candidate,
            **score
        }

        results.append(result)

    results.sort(
        key=lambda item: (
            item["match_percentage"],
            -item["mismatch_count"]
        ),
        reverse=True
    )

    for rank, candidate in enumerate(results, start=1):
        candidate["rank"] = rank

    return results
