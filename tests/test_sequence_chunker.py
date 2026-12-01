
import pytest
from src.parser.sequence_chunker import chunk_sequence


def test_basic_chunking():
    result = chunk_sequence("ATGCGTAC", "gene_001", 4, 0)

    assert len(result) == 2
    assert result[0]["sequence"] == "ATGC"
    assert result[1]["sequence"] == "GTAC"


def test_chunk_ids():
    result = chunk_sequence("ATGCGTAC", "gene_001", 4)

    assert result[0]["chunk_id"] == "gene_001_chunk_1"
    assert result[1]["chunk_id"] == "gene_001_chunk_2"


def test_chunk_coordinates():
    result = chunk_sequence("ATGCGTAC", "gene_001", 4)

    assert result[0]["start"] == 0
    assert result[0]["end"] == 4
    assert result[1]["start"] == 4
    assert result[1]["end"] == 8


def test_overlap_chunking():
    result = chunk_sequence("ATGCGTACGT", "gene_001", 6, 2)

    assert result[0]["sequence"] == "ATGCGT"
    assert result[1]["sequence"] == "GTACGT"
    assert result[1]["start"] == 4


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        chunk_sequence("ATGCGT", "gene_001", 0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_sequence("ATGCGT", "gene_001", 4, 4)
