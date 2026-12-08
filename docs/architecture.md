
# GeneWeaver Architecture

## Processing Pipeline

1. FASTA Input
2. Genomic Parser
3. DNA Validation
4. Sequence Chunking
5. CPU/GPU Alignment Engine
6. Candidate Scoring
7. Candidate Ranking
8. Textual Dashboard

## Teammate 2 Responsibilities

- FASTA parsing
- DNA validation
- Sequence chunking
- Candidate scoring
- Textual dashboard
- Unit testing and documentation

## Integration

The parser provides genomic records.
The chunker creates sequence chunks with coordinates.
The alignment engine processes the chunks.
The scoring module ranks returned candidates.
The dashboard displays the results.
