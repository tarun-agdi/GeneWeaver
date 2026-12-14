
from src.project.distributed_pipeline import (
    iter_sequence_chunks,
)
from src.project.pam_scanner import scan_pam


def test_chunks_cover_entire_sequence():
    sequence = "ACGT" * 100

    chunks = list(
        iter_sequence_chunks(
            sequence,
            chunk_size=100,
            overlap=22,
        )
    )

    assert chunks[0][0] == 0
    assert chunks[-1][1] == len(sequence)

    for _, _, chunk in chunks:
        assert len(chunk) > 0


def test_chunk_scanning_has_no_duplicate_candidates():
    sequence = ("A" * 20 + "AGG" + "C" * 30) * 10

    expected = scan_pam("chr1", sequence)

    distributed_candidates = []

    for start, core_end, chunk in iter_sequence_chunks(
        sequence,
        chunk_size=100,
        overlap=22,
    ):
        for candidate in scan_pam("chr1", chunk):

            position = candidate.start + start
            pam_position = candidate.pam_start + start

            if start <= min(position, pam_position) < core_end:
                distributed_candidates.append(
                    (
                        position,
                        candidate.strand,
                        pam_position,
                        candidate.protospacer,
                    )
                )

    expected_keys = sorted(
        (
            c.start,
            c.strand,
            c.pam_start,
            c.protospacer,
        )
        for c in expected
    )

    assert sorted(distributed_candidates) == expected_keys
    assert len(distributed_candidates) == len(set(distributed_candidates))


def test_invalid_chunk_configuration():
    import pytest

    with pytest.raises(ValueError):
        list(
            iter_sequence_chunks(
                "ACGT" * 100,
                chunk_size=20,
                overlap=22,
            )
        )
