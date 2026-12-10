"""Streaming FASTA parser using BioPython SeqIO."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from Bio import SeqIO

VALID_DNA_BASES = set("ACGT")
VALID_IUPAC_BASES = set("ACGTRYSWKMBDHVN")


@dataclass(frozen=True)
class FastaRecord:
    id: str
    description: str
    sequence: str

    @property
    def length(self) -> int:
        return len(self.sequence)


class FastaFormatError(ValueError):
    """Raised when a FASTA file contains invalid or unsupported data."""


def iter_fasta(
    file_path: str | Path,
    allow_ambiguous: bool = True,
    convert_u_to_t: bool = False,
) -> Iterator[FastaRecord]:
    """Yield validated FASTA records one at a time (never load all records)."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {path}")

    allowed = VALID_IUPAC_BASES if allow_ambiguous else VALID_DNA_BASES
    count = 0

    try:
        with path.open("r", encoding="utf-8") as handle:
            for record in SeqIO.parse(handle, "fasta"):
                count += 1
                sequence = str(record.seq).upper()
                if convert_u_to_t:
                    sequence = sequence.replace("U", "T")
                if not sequence:
                    raise FastaFormatError(f"Empty sequence found in record: {record.id}")

                for index, base in enumerate(sequence, start=1):
                    if base not in allowed:
                        raise FastaFormatError(
                            f"Invalid nucleotide {base!r} in record {record.id!r} "
                            f"at position {index}"
                        )

                yield FastaRecord(
                    id=record.id,
                    description=record.description,
                    sequence=sequence,
                )
    except UnicodeDecodeError as exc:
        raise FastaFormatError(f"Unable to decode FASTA file: {path}") from exc
    except OSError as exc:
        raise FastaFormatError(f"Unable to read FASTA file: {path}") from exc

    if count == 0:
        raise FastaFormatError(f"No FASTA records found in: {path}")
