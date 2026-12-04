# src/project/pipeline.py

from pathlib import Path
from types import SimpleNamespace

from .parser import iter_fasta
from .chunking import scan_chunked_sequence
from .pam_alignment import align_pam_candidates


def run_pipeline(
    fasta_path: str | Path,
    guide_rna: str,
    chunk_size: int = 1_000_000,
    overlap: int = 22,
    max_mismatches: int = 3,
):
    """
    Run the complete CPU-based GeneWeaver pipeline.

    FASTA -> Parser -> Chunking -> PAM Scanning
          -> PAM Alignment -> Off-target Results
    """

    guide = guide_rna.upper().replace("U", "T")

    if len(guide) != 20:
        raise ValueError("Guide RNA must be 20 nucleotides long.")

    if any(base not in "ACGT" for base in guide):
        raise ValueError("Guide RNA must contain only A, C, G and T.")

    all_results = []

    # 1. Read FASTA records one at a time
    for record in iter_fasta(fasta_path):

        sequence = record.sequence

        # Current PAM scanner supports only A, C, G and T
        if any(base not in "ACGT" for base in sequence):
            raise ValueError(
                f"Record '{record.id}' contains ambiguous bases. "
                "The current PAM scanner supports only A, C, G and T."
            )

        # 2. Split sequence and scan for NGG PAM sites
        candidates = scan_chunked_sequence(
            sequence_id=record.id,
            sequence=sequence,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        # 3. Temporary adapter for the position attribute mismatch
        # Candidate currently defines 'start', not 'position'.
        compatible_candidates = [
            SimpleNamespace(
                **vars(candidate),
                position=candidate.start,
            )
            for candidate in candidates
        ]

        # 4. Align PAM candidates against the guide
        results = align_pam_candidates(
            guide=guide,
            candidates=compatible_candidates,
            max_mismatches=max_mismatches,
        )

        all_results.extend(results)

    # 5. Return results sorted by mismatch count
    return sorted(
        all_results,
        key=lambda result: (
            result.mismatches,
            result.sequence_id,
            result.position,
        ),
    )


if __name__ == "__main__":

    results = run_pipeline(
        fasta_path="data/sample.fasta",
        guide_rna="ACGTACGTACGTACGTACGT",
    )

    print(f"\nTotal off-targets found: {len(results)}")

    for result in results:
        print(
            f"Sequence: {result.sequence_id} | "
            f"Position: {result.position} | "
            f"Strand: {result.strand} | "
            f"Mismatches: {result.mismatches} | "
            f"Score: {result.score}"
        )