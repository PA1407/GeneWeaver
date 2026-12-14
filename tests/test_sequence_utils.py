
import pytest
from src.parser.sequence_utils import reverse_complement


def test_reverse_complement():
    assert reverse_complement("ATGC") == "GCAT"


def test_reverse_complement_lowercase():
    assert reverse_complement("atgc") == "GCAT"


def test_reverse_complement_invalid():
    with pytest.raises(ValueError):
        reverse_complement("ATGX")


def test_reverse_complement_empty():
    with pytest.raises(ValueError):
        reverse_complement("")
