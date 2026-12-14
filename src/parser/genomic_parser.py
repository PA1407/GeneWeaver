
from pathlib import Path
from Bio import SeqIO


VALID_DNA_BASES = {"A", "T", "G", "C"}


def validate_dna_sequence(sequence):
    """Validate a DNA sequence using A, T, G and C."""

    sequence = sequence.upper()

    invalid_bases = set(sequence) - VALID_DNA_BASES

    if invalid_bases:
        return False, invalid_bases

    return True, set()


def parse_fasta(file_path):
    """Parse a FASTA file and return structured genomic records."""

    fasta_path = Path(file_path)

    if not fasta_path.is_file():
        raise FileNotFoundError(
            f"FASTA file not found: {file_path}"
        )

    records = []

    try:
        for record in SeqIO.parse(str(fasta_path), "fasta"):

            sequence = str(record.seq).upper()

            if not sequence:
                raise ValueError(
                    f"Empty DNA sequence in record: {record.id}"
                )

            is_valid, invalid_bases = validate_dna_sequence(sequence)

            if not is_valid:
                raise ValueError(
                    f"Invalid DNA bases in {record.id}: "
                    f"{sorted(invalid_bases)}"
                )

            records.append({
                "record_id": record.id,
                "description": record.description,
                "sequence": sequence,
                "length": len(sequence)
            })

    except ValueError:
        raise

    except Exception as error:
        raise ValueError(
            f"Unable to read FASTA file: {error}"
        ) from error

    if not records:
        raise ValueError("No FASTA records found in the file.")

    return records


if __name__ == "__main__":
    file_path = "data/input/sample_genome.fasta"

    parsed_records = parse_fasta(file_path)

    for record in parsed_records:
        print(f"Record ID: {record['record_id']}")
        print(f"Description: {record['description']}")
        print(f"Length: {record['length']}")
        print(f"Sequence: {record['sequence']}")
        print("-" * 50)
