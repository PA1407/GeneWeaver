
from src.scoring.pam_scoring import identify_pam


def test_valid_pam():
    assert identify_pam("AGG") is True


def test_invalid_pam():
    assert identify_pam("ATA") is False


def test_invalid_length():
    assert identify_pam("AG") is False


def test_pam_with_any_first_base():
    assert identify_pam("TGG") is True
