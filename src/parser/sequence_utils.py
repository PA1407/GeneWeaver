
def reverse_complement(sequence):
    """Generate the reverse complement of a DNA sequence."""

    sequence = sequence.upper().strip()

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    invalid = set(sequence) - set("ATGC")

    if invalid:
        raise ValueError(f"Invalid DNA bases: {invalid}")

    complement = {
        "A": "T",
        "T": "A",
        "G": "C",
        "C": "G"
    }

    return "".join(
        complement[base] for base in reversed(sequence)
    )
