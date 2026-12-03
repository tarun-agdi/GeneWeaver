
from pathlib import Path

import pytest

from src.project.parser import (
    FastaFormatError,
    FastaRecord,
    iter_fasta,
)


def create_fasta(tmp_path: Path, content: str) -> Path:
    file_path = tmp_path / "sample.fasta"
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_parse_valid_fasta(tmp_path):
    path = create_fasta(
        tmp_path,
        ">seq1 Human chromosome\nATCGATCG\n>seq2\nGGGCCC\n",
    )

    records = list(iter_fasta(path))

    assert len(records) == 2
    assert records[0].id == "seq1"
    assert records[0].sequence == "ATCGATCG"
    assert records[0].length == 8


def test_sequence_is_uppercase(tmp_path):
    path = create_fasta(tmp_path, ">seq1\natcg\n")

    records = list(iter_fasta(path))

    assert records[0].sequence == "ATCG"


def test_convert_u_to_t(tmp_path):
    path = create_fasta(tmp_path, ">seq1\nAUCG\n")

    records = list(
        iter_fasta(path, convert_u_to_t=True)
    )

    assert records[0].sequence == "ATCG"


def test_reject_invalid_bases(tmp_path):
    path = create_fasta(tmp_path, ">seq1\nATCGXYZ\n")

    with pytest.raises(FastaFormatError):
        list(iter_fasta(path))


def test_reject_ambiguous_bases_when_disabled(tmp_path):
    path = create_fasta(tmp_path, ">seq1\nATCNNN\n")

    with pytest.raises(FastaFormatError):
        list(iter_fasta(path, allow_ambiguous=False))


def test_reject_empty_sequence(tmp_path):
    path = create_fasta(tmp_path, ">seq1\n")

    with pytest.raises(FastaFormatError):
        list(iter_fasta(path))


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        list(iter_fasta("data/nonexistent.fasta"))


def test_record_length():
    record = FastaRecord(
        id="test",
        description="test sequence",
        sequence="ATCG"
    )

    assert record.length == 4
