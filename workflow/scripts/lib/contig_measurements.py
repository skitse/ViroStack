"""Measurements shared by produced contigs and explicitly supplied contigs."""

from __future__ import annotations

from pathlib import Path

from lib.fasta import n50, sequence_lengths
from lib.states import COMPLETED, EMPTY_CANDIDATES, read_state


def contig_measurements(sample: str, fasta: Path, origin: str, status: Path) -> dict:
    """Use the historical statistics and public states for the selected contigs."""
    lengths = list(sequence_lengths(fasta).values())
    state = read_state(status) if origin == "produced" else COMPLETED
    if not lengths:
        state = EMPTY_CANDIDATES
    return {
        "sample_id": sample,
        "origin": origin,
        "contigs": len(lengths),
        "total_bases": sum(lengths),
        "n50": n50(lengths),
        "max_length": max(lengths, default=None),
        "state": state,
    }
