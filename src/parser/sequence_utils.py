DNA_COMPLEMENT = {
    "A": "T",
    "T": "A",
    "G": "C",
    "C": "G"
}


def reverse_complement(sequence):
    """
    Generate the reverse complement of a DNA sequence.
    """
    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    sequence = sequence.upper()

    invalid_bases = set(sequence) - set(DNA_COMPLEMENT)

    if invalid_bases:
        raise ValueError(
            f"Invalid DNA bases found: {sorted(invalid_bases)}"
        )

    return "".join(
        DNA_COMPLEMENT[base]
        for base in reversed(sequence)
    )