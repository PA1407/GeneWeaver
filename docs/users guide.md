
# GeneWeaver User Guide

## Requirements
- Python 3.11+
- BioPython
- Textual
- Pytest

## Installation

Install project dependencies:

pip install -r requirements.txt

## Input

Place a FASTA file inside:

data/input/

## Execution

Run:

python main.py

## Testing

Run:

python -m pytest tests/ -v

## Output

The application displays:
- Target sequence
- Candidate count
- Candidate ranking
- Mismatch count
- Match percentage
- PAM metadata when available

## Note

The current sequence scoring is a basic similarity
demonstration and is not a validated biological
off-target prediction model.
