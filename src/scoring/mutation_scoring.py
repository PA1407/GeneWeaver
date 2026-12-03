
def score_candidate(target_sequence, candidate_sequence):
    """
    Compare a target DNA sequence with a candidate sequence.

    This is a basic sequence-similarity score, not a
    validated CRISPR off-target scoring model.
    """
    target_sequence = target_sequence.upper()
    candidate_sequence = candidate_sequence.upper()

    if len(target_sequence) != len(candidate_sequence):
        raise ValueError("Target and candidate sequences must have equal lengths.")

    if not target_sequence:
        raise ValueError("DNA sequences cannot be empty.")

    mismatch_count = 0

    for target_base, candidate_base in zip(
        target_sequence, candidate_sequence
    ):
        if target_base != candidate_base:
            mismatch_count += 1

    match_count = len(target_sequence) - mismatch_count
    match_percentage = (match_count / len(target_sequence)) * 100

    return {
        "mismatch_count": mismatch_count,
        "match_count": match_count,
        "match_percentage": round(match_percentage, 2)
    }


def rank_candidates(target_sequence, candidates):
    """
    Rank candidates by sequence match percentage.

    Each candidate must contain:
    candidate_id and sequence.
    """
    results = []

    for candidate in candidates:
        score = score_candidate(
            target_sequence,
            candidate["sequence"]
        )

        results.append({
            "candidate_id": candidate["candidate_id"],
            "sequence": candidate["sequence"],
            **score
        })

    results.sort(
        key=lambda item: (
            item["match_percentage"],
            -item["mismatch_count"]
        ),
        reverse=True
    )

    return results
