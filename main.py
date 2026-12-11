
from src.parser.genomic_parser import parse_fasta
from src.parser.sequence_chunker import chunk_records
from src.scoring.mutation_scoring import rank_candidates
from src.dashboard.app import run_dashboard


def run_pipeline(
    fasta_path,
    target_sequence,
    chunk_size=1000,
    overlap=100
):
    print("\n========== GENEWEAVER ==========")
    print("Starting genomic analysis...\n")

    # Step 1: Parse FASTA
    print("[1/4] Parsing FASTA file...")

    records = parse_fasta(fasta_path)

    print(f"Parsed {len(records)} genomic records.")

    # Step 2: Chunk sequences
    print("\n[2/4] Creating sequence chunks...")

    chunks = chunk_records(
        records,
        chunk_size=chunk_size,
        overlap=overlap
    )

    print(f"Created {len(chunks)} chunks.")

    # Step 3: Alignment integration point
    print("\n[3/4] Preparing alignment input...")

    print(
        "Chunks are ready for the teammate's "
        "CPU/GPU alignment engine."
    )

    # Temporary demonstration candidates.
    # Replace these with actual alignment results.
    print("\n[4/4] Demonstrating candidate scoring...")

    candidates = []

    for index, chunk in enumerate(chunks, start=1):

        if len(chunk["sequence"]) != len(target_sequence):
            continue

        candidates.append({
            "candidate_id": chunk["chunk_id"],
            "sequence": chunk["sequence"],
            "start": chunk["start"],
            "end": chunk["end"],
            "record_id": chunk["record_id"],
            "pam_sequence": None,
            "pam_present": None
        })

    if not candidates:
        print(
            "No same-length demonstration candidates found. "
            "Connect the alignment engine to supply candidates."
        )
        return

    ranked_candidates = rank_candidates(
        target_sequence,
        candidates
    )

    print(f"Ranked {len(ranked_candidates)} candidates.")

    run_dashboard(
        target_sequence,
        ranked_candidates
    )


if __name__ == "__main__":

    run_pipeline(
        fasta_path="data/input/sample_genome.fasta",
        target_sequence="ATGCGT",
        chunk_size=6,
        overlap=2
    )
