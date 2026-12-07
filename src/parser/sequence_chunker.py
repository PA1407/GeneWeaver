
def chunk_sequence(sequence, record_id, chunk_size, overlap=0):
    """Split a DNA sequence into chunks with optional overlap."""

    if not sequence:
        raise ValueError("DNA sequence cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []
    step_size = chunk_size - overlap

    for start in range(0, len(sequence), step_size):

        chunk = sequence[start:start + chunk_size]

        chunk_data = {
            "chunk_id": f"{record_id}_chunk_{len(chunks) + 1}",
            "record_id": record_id,
            "start": start,
            "end": start + len(chunk),
            "sequence": chunk
        }

        chunks.append(chunk_data)

    return chunks


def chunk_records(records, chunk_size, overlap=0):
    """Chunk multiple parsed FASTA records."""

    all_chunks = []

    for record in records:

        record_chunks = chunk_sequence(
            sequence=record["sequence"],
            record_id=record["record_id"],
            chunk_size=chunk_size,
            overlap=overlap
        )

        all_chunks.extend(record_chunks)

    return all_chunks
