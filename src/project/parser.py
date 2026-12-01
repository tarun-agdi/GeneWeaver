'''Objective: Read a FASTA file, validate its DNA sequences, normalize them, and provide clean records to the next stages of GeneWeaver.
Step-by-step algorithm
1. Accept the FASTA file path.
2. Check whether the file exists.
3. Open the file using Python's file handling.
4. Use BioPython's SeqIO.parse() to read FASTA records.
5. For every record:
   - Extract the sequence ID.
   - Extract its description.
   - Convert the sequence to uppercase.
   - Validate the DNA characters.
   - Reject empty or invalid sequences.
6. Create a structured record containing the ID, description, sequence and length.
7. Yield each record individually instead of storing the entire genome in memory.
8. Raise an error if the FASTA file contains no records.'''
'''          FASTA File
               |
               v
       Check File Exists
               |
               v
       BioPython SeqIO
               |
               v
        Read One Record
               |
               v
       Extract Sequence
               |
               v
        Convert Uppercase
               |
               v
       Validate DNA Bases
               |
          +----+----+
          |         |
        Valid     Invalid
          |         |
          v         v
     Create       Raise
     Record       Error
          |
          v
      Yield Record
          |
          v
     Next FASTA Record
     '''

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

# Standard DNA bases + ambiguous N base
VALID_DNA_BASES = set("ACGTN")

# IUPAC nucleotide ambiguity codes
VALID_IUPAC_BASES = set("ACGTRYSWKMBDHVN")


@dataclass(frozen=True)
class FastaRecord:
    """
    Represents one validated FASTA sequence.
    """
    id: str
    description: str
    sequence: str

    @property
    def length(self) -> int:
        return len(self.sequence)


class FastaFormatError(ValueError):
    """Raised when a FASTA file contains invalid data."""


def _iter_fasta_records(fasta_file):
    """Yield ID, description, and sequence from a text FASTA stream."""
    record_id = None
    description = None
    sequence_parts = []

    for line_number, line in enumerate(fasta_file, start=1):
        line = line.strip()
        if not line:
            continue

        if line.startswith(">"):
            if record_id is not None:
                yield record_id, description, "".join(sequence_parts)

            description = line[1:].strip()
            record_id = description.split(maxsplit=1)[0] if description else ""
            sequence_parts = []
        elif record_id is None:
            raise FastaFormatError(
                f"Sequence data found before the first FASTA header at line {line_number}"
            )
        else:
            sequence_parts.append("".join(line.split()))

    if record_id is not None:
        yield record_id, description, "".join(sequence_parts)


def iter_fasta(
    file_path: str | Path,
    allow_ambiguous: bool = True,
    convert_u_to_t: bool = False
) -> Iterator[FastaRecord]:
    """
    Stream and validate records from a FASTA file.

    Parameters
    ----------
    file_path:
        Path to the FASTA file.

    allow_ambiguous:
        If True, accepts IUPAC ambiguity codes.
        If False, accepts only A, C, G, T and N.

    convert_u_to_t:
        If True, converts RNA base U into DNA base T.

    Yields
    ------
    FastaRecord:
        One validated sequence at a time.
    """

    path = Path(file_path)

    # Step 1: Check file existence
    if not path.is_file():
        raise FileNotFoundError(
            f"FASTA file not found: {path}"
        )

    # Step 2: Select allowed nucleotide characters
    allowed_bases = (
        VALID_IUPAC_BASES
        if allow_ambiguous
        else VALID_DNA_BASES
    )

    record_count = 0

    # Step 3: Open and parse FASTA records
    try:
        with path.open("r", encoding="utf-8") as fasta_file:

            for record_id, description, raw_sequence in _iter_fasta_records(fasta_file):
                record_count += 1

                # Step 4: Extract and normalize sequence
                sequence = raw_sequence.upper()

                if convert_u_to_t:
                    sequence = sequence.replace("U", "T")

                # Step 5: Reject empty sequences
                if not sequence:
                    raise FastaFormatError(
                        f"Empty sequence found in record: {record_id}"
                    )

                # Step 6: Validate nucleotide characters
                invalid_positions = [
                    (index + 1, base)
                    for index, base in enumerate(sequence)
                    if base not in allowed_bases
                ]

                if invalid_positions:
                    position, base = invalid_positions[0]

                    raise FastaFormatError(
                        f"Invalid nucleotide '{base}' "
                        f"in record '{record_id}' "
                        f"at position {position}"
                    )

                # Step 7: Create structured record
                fasta_record = FastaRecord(
                    id=record_id,
                    description=description,
                    sequence=sequence
                )

                # Step 8: Yield one record at a time
                yield fasta_record

    except UnicodeDecodeError as error:
        raise FastaFormatError(
            f"Unable to decode FASTA file: {path}"
        ) from error

    except OSError as error:
        raise FastaFormatError(
            f"Unable to read FASTA file: {path}"
        ) from error

    # Step 9: Check whether any records were found
    if record_count == 0:
        raise FastaFormatError(
            f"No FASTA records found in: {path}"
        )
