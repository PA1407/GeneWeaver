
def identify_pam(sequence):
    """
    Identify the SpCas9 PAM pattern NGG.
    N represents any DNA base.
    """

    sequence = sequence.upper()

    if len(sequence) != 3:
        return False

    return sequence[1:] == "GG"


def check_candidate_pam(genomic_sequence, start, end):
    """
    Check the three bases immediately after a candidate
    on the reference strand.
    """

    genomic_sequence = genomic_sequence.upper()

    if start < 0 or end > len(genomic_sequence):
        raise ValueError("Candidate coordinates are invalid.")

    pam_sequence = genomic_sequence[end:end + 3]

    if identify_pam(pam_sequence):
        return {
            "pam_sequence": pam_sequence,
            "pam_present": True
        }

    return {
        "pam_sequence": pam_sequence or None,
        "pam_present": False
    }
