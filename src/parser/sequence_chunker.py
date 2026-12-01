
def chunk_sequence(sequence, record_id, chunk_size, overlap=0):
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    chunks = []
    step_size = chunk_size - overlap

    for i in range(0, len(sequence), step_size):
        chunk = sequence[i:i + chunk_size]

        chunk_data = {
            "chunk_id": f"{record_id}_chunk_{len(chunks) + 1}",
            "record_id": record_id,
            "start": i,
            "end": i + len(chunk),
            "sequence": chunk
        }

        chunks.append(chunk_data)

    return chunks
