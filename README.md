# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

**GeneWeaver** is a Python-based bioinformatics prototype designed to search DNA sequences for potential CRISPR-Cas9 (SpCas9) target matches, compare candidate protospacers against a 20-nucleotide guide sequence, and evaluate CPU and GPU scoring performance.

---

## Project Overview

GeneWeaver screens reference DNA sequences (or FASTA files) for SpCas9 `NGG` PAM sites across both forward (`+`) and reverse-complement (`-`) strands, extracts adjacent 20-nucleotide protospacer candidates with 0-based half-open reference coordinates, and computes fixed-length ungapped mismatch counts, mismatch positions, and alignment scores.

> **Note:** GeneWeaver computes a transparent ungapped sequence-comparison metric (`matches - mismatches`), **not** a biological cleavage-risk prediction. Bulge-aware alignment and alternative Cas enzymes/PAMs are outside the current baseline scope.

---

## Current Repository Structure

```text
GeneWeaver/
├── data/
│   └── sample.fasta                  # Synthetic multi-sequence test dataset
├── src/
│   └── geneweaver/
│       ├── __init__.py               # Package exports
│       ├── models.py                 # CandidateResult dataclass & validation
│       ├── sequence.py               # DNA/RNA validation, reverse complement, FASTA reader
│       ├── scanner.py                # SpCas9 NGG PAM scanning & 20-nt extraction
│       ├── alignment.py              # CPU reference ungapped mismatch scoring
│       └── gpu_alignment.py          # PyTorch batched GPU scoring + CPU fallback
├── tests/
│   ├── test_models.py
│   ├── test_sequence.py
│   ├── test_forward_pam.py
│   ├── test_protospacer_extraction.py
│   ├── test_scanner.py
│   ├── test_alignment.py
│   └── test_gpu_alignment.py
├── requirements.txt
└── README.md
```

---

## Implemented Features

* **Data Contract (`models.py`):** Typed `CandidateResult` dataclass storing `sequence_id`, 0-based half-open `coordinates`, `strand` (`+`/`-`), `protospacer`, `pam`, `mismatch_count`, `mismatch_positions`, and `score`, with strict validation and `.to_dict()` serialization.
* **Sequence Utilities (`sequence.py`):**
  * `validate_dna_sequence()`: Normalizes case, converts RNA `U` $\rightarrow$ DNA `T`, and rejects non-canonical bases (`A`, `C`, `G`, `T` only).
  * `reverse_complement()`: Computes 5' $\rightarrow$ 3' reverse complement.
  * `read_fasta()`: Parses single- and multi-sequence, multiline FASTA files with validation.
* **PAM Scanning & Extraction (`scanner.py`):**
  * `find_pam_candidates()`: Scans both `+` and `-` strands for `NGG` PAMs, extracts adjacent 20-nt protospacers, skips incomplete boundary windows, and maps reverse-strand positions back to original reference coordinates.
* **CPU Reference Scoring (`alignment.py`):**
  * Fixed-length, ungapped position-by-position comparison (`+1` match, `-1` mismatch; `score = matches - mismatches`, range `20.0` to `-20.0`).
  * Provides `align_protospacer_cpu()`, `align_candidates_cpu()`, `search_and_align_cpu()`, and `align_fasta_cpu()`.
* **GPU Batched Scoring (`gpu_alignment.py`):**
  * Batched PyTorch tensor comparison (`cand_tensor != guide_tensor`) targeting CUDA when available, with automatic CPU/NumPy fallback when CUDA or PyTorch is unavailable.
  * Preserves the exact `CandidateResult` input/output contract and ordering as the CPU reference.

---

## GPU Feasibility Decision (`GASAL2-Py` vs. PyTorch)

1. **Evaluated `GASAL2-Py` (`1.0.1`) in Google Colab (Tesla T4 CUDA):**
   * Controlled tests showed `GASAL2-Py` returning constant incorrect scores (e.g., `Score: 8` even when aligning `"AAAA"` vs. `"TTTT"` with `mismatch=-5`).
2. **Selected Fallback — PyTorch Batched Tensor Scoring:**
   * Per the project execution plan, `GASAL2-Py` was not adopted for the scoring backend.
   * Implemented batched fixed-length ungapped mismatch scoring using PyTorch (`torch.uint8` tensors) in `src/geneweaver/gpu_alignment.py`, verified against the CPU reference on a Tesla T4 GPU in Google Colab.

---

## Setup & Testing

### 1. Local Setup
```bash
pip install -r requirements.txt
```
*(For GPU execution, install PyTorch with CUDA support or run in a Google Colab GPU runtime.)*

### 2. Run the Test Suite
```bash
python -m pytest -v
```
* **Local environment (no CUDA GPU):** `142 passed, 1 skipped` (`test_cuda_execution_parity_with_cpu` is skipped when CUDA is unavailable).
* **Google Colab (Tesla T4 GPU):** All tests including `test_cuda_execution_parity_with_cpu` execute against CUDA.

---

## Quick Usage Example

```python
import sys
sys.path.insert(0, "src")

from geneweaver.alignment import align_fasta_cpu

results = align_fasta_cpu("GUCGAUCGAUCGAUCGAUCA", "data/sample.fasta")
for r in results:
    print(
        r.sequence_id.split()[0],
        r.coordinates,
        r.strand,
        r.pam,
        f"mismatches={r.mismatch_count}",
        r.mismatch_positions,
        f"score={r.score}",
    )
```

---

## Upcoming Development (Weeks 3–4)

* Unified CPU/GPU backend interface
* Candidate ranking, PAM-proximal mismatch reporting, and configurable max-mismatch filtering
* CSV and JSON result export
* Streamlit interactive dashboard
* Repeatable CPU-vs-GPU performance benchmarking (e.g., *E. coli* K-12 + synthetic datasets)
