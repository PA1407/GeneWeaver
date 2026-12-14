
def score_candidate(target_sequence, candidate_sequence):
    """Calculate sequence similarity."""

    target_sequence = target_sequence.upper()
    candidate_sequence = candidate_sequence.upper()

    if not target_sequence or not candidate_sequence:
        raise ValueError("DNA sequences cannot be empty.")

    if len(target_sequence) != len(candidate_sequence):
        raise ValueError(
            "Target and candidate sequences must have equal lengths."
        )

    mismatch_count = sum(
        a != b for a, b in zip(target_sequence, candidate_sequence)
    )

    match_count = len(target_sequence) - mismatch_count

    match_percentage = (
        match_count / len(target_sequence)
    ) * 100

    return {
        "match_count": match_count,
        "mismatch_count": mismatch_count,
        "match_percentage": round(match_percentage, 2)
    }


def rank_candidates(target_sequence, candidates):
    """Rank candidates using similarity and PAM presence."""

    results = []

    for candidate in candidates:

        score = score_candidate(
            target_sequence,
            candidate["sequence"]
        )

        result = {**candidate, **score}

        # PAM is used as a ranking preference, not a
        # biologically validated off-target score.
        results.append(result)

    results.sort(
        key=lambda item: (
            item["match_percentage"],
            bool(item.get("pam_present")),
            -item["mismatch_count"]
        ),
        reverse=True
    )

    for rank, candidate in enumerate(results, start=1):
        candidate["rank"] = rank

    return results
