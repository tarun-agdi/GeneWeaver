# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

**GeneWeaver** is a Python-based bioinformatics application for searching reference DNA sequences (or FASTA files) for potential CRISPR-Cas9 (**SpCas9**, `NGG` PAM) target matches, comparing 20-nucleotide candidate protospacers against a user-provided guide RNA/DNA sequence, and evaluating CPU and GPU scoring performance.

---

## 1. Problem Statement & Objectives

Searching large DNA sequences for potential CRISPR-Cas9 target sites requires scanning both DNA strands for Protospacer Adjacent Motif (PAM) sites, extracting fixed-length candidate protospacers, and comparing each candidate against a 20-nt guide sequence. GeneWeaver provides:

- Validated DNA/RNA sequence ingestion and FASTA parsing.
- Strand-aware SpCas9 (`NGG`) PAM detection and 20-nt protospacer extraction with exact 0-based half-open reference coordinates.
- Deterministic CPU reference mismatch scoring and PyTorch batched GPU scoring with CPU fallback.
- Candidate ranking, PAM-proximal mismatch analysis, configurable mismatch filtering, CSV/JSON export, repeatable benchmarking, and a Streamlit dashboard.

> **Scope Disclaimer:** GeneWeaver computes a transparent ungapped sequence-comparison score (`matches - mismatches`), **not** a biological cleavage-risk prediction. Bulge-aware alignment and alternative Cas enzymes/PAMs are outside the current baseline scope.

---

## 2. Project Architecture & Technology Stack

- **Language:** Python (`>=3.9`, tested on Python `3.13.5`)
- **Core Libraries:** Python Standard Library, `numpy>=1.24.0`
- **Optional GPU Backend:** PyTorch (`torch>=2.0.0`) for batched CUDA tensor comparison (with automatic CPU/NumPy fallback)
- **Dashboard:** Streamlit (`streamlit>=1.30.0`)
- **Testing:** Pytest (`pytest>=8.0.0`)

```text
User Input (20-nt Guide + DNA / FASTA)
   │
   ▼  sequence.py + alignment.py
Validation & Normalization (A/C/G/T, RNA U -> T)
   │
   ▼  scanner.py
Dual-Strand SpCas9 NGG PAM Scanning & 20-nt Extraction (+ / -)
   │
   ▼  engine.py (backend="cpu" | "gpu" | "auto")
CPU Reference (alignment.py) OR PyTorch Batched Scorer (gpu_alignment.py)
   │
   ▼  analysis.py
Mismatch Filtering (max_mismatches), Ranking & PAM-Proximal Positions
   │
   ├──► export.py (CSV / JSON)
   ├──► performance.py / benchmark.py (Single-run & Median Benchmarks)
   └──► app.py (Streamlit Dashboard & Charts)
```

---

## 3. Folder Structure

```text
GeneWeaver/
├── app.py                              # Streamlit interactive dashboard & benchmark UI
├── pyproject.toml                      # Package metadata, optional extras, pytest config
├── requirements.txt                    # Runtime & dashboard dependencies
├── README.md                           # Project documentation
├── data/
│   ├── sample.fasta                          # Synthetic multi-sequence test dataset
│   └── geneweaver_synthetic_benchmark.fasta  # Benchmark FASTA (exact, 1-mm, 2-mm, rev, negative)
├── src/
│   └── geneweaver/
│       ├── __init__.py                 # Package exports
│       ├── models.py                   # CandidateResult dataclass & validation
│       ├── sequence.py                 # DNA/RNA validation, reverse complement, FASTA reader
│       ├── scanner.py                  # SpCas9 NGG PAM scanning & protospacer extraction
│       ├── alignment.py                # CPU reference ungapped mismatch scoring
│       ├── gpu_alignment.py            # PyTorch batched GPU scoring + CPU/NumPy fallback
│       ├── engine.py                   # Unified CPU/GPU search interface (SearchResult)
│       ├── analysis.py                 # Ranking, PAM-proximal positions, mismatch filtering
│       ├── export.py                   # CSV and JSON serialization
│       ├── performance.py              # Single-run wall-clock timing & throughput summary
│       └── benchmark.py                # Repeatable CPU/GPU benchmark suite & JSON I/O
└── tests/
    ├── test_models.py
    ├── test_sequence.py
    ├── test_forward_pam.py
    ├── test_protospacer_extraction.py
    ├── test_scanner.py
    ├── test_alignment.py
    ├── test_gpu_alignment.py
    ├── test_engine.py
    ├── test_analysis.py
    ├── test_edge_cases.py
    ├── test_export.py
    ├── test_dashboard.py
    ├── test_performance.py
    └── test_benchmark.py
```

---

## 4. Features & Methodology

### Sequence Processing & PAM Detection (`sequence.py`, `scanner.py`)
- **Validation:** Uppercases sequences, converts RNA `U` $\rightarrow$ `T`, and rejects any characters outside `A`, `C`, `G`, `T`.
- **FASTA Reading:** Streams single-sequence, multi-sequence, and multiline FASTA files while rejecting empty or malformed records.
- **Dual-Strand `NGG` Scanning:** Scans forward (`+`) and reverse-complement (`-`) strands for 3-nt `NGG` PAM motifs, extracts the adjacent 20-nt protospacer, skips incomplete boundary windows (`< 20` upstream bases), and maps reverse-strand intervals `[j_start, j_end)` back to 0-based half-open reference coordinates (`[L - j_end, L - j_start)`).

### CPU Alignment & Scoring (`alignment.py`)
- Performs fixed-length, ungapped position-by-position comparison across all 20 positions (`0..19`).
- **Scoring:** `+1` per match, `-1` per mismatch (`score = matches - mismatches`, range `20.0` down to `-20.0`).
- Records `mismatch_count` and ascending 0-based `mismatch_positions` in new `CandidateResult` instances without mutating inputs.

### GPU Backend & Feasibility Decision (`gpu_alignment.py`)
- **GASAL2-Py Evaluation:** Tested `gasal2-py==1.0.1` on a Tesla T4 GPU in Google Colab; controlled tests returned incorrect constant scores (e.g. `Score: 8` on `"AAAA"` vs. `"TTTT"`). Per the project plan, `GASAL2-Py` was not adopted.
- **PyTorch Fallback:** Implemented batched `torch.uint8` tensor comparison (`cand_tensor != guide_tensor`) on CUDA when available, with automatic CPU/NumPy fallback when CUDA or PyTorch is unavailable.

### Candidate Result, Ranking & Filtering (`models.py`, `analysis.py`)
- **`CandidateResult` Fields:** `sequence_id`, `coordinates` `(start, end)`, `strand` (`+`/`-`), `protospacer`, `pam`, `mismatch_count`, `mismatch_positions`, and `score`.
- **Ranking:** Sorts deterministically by `mismatch_count` ascending, then `score` descending, then `(sequence_id, start, end, strand, protospacer, pam)`.
- **PAM-Proximal Positions:** Converts 0-based protospacer indices (`0..19`) to 1-based distance from the PAM-proximal 3' end (`20 - pos`, closest to PAM first) for both `+` and `-` strands.
- **Filtering:** Optional `max_mismatches` threshold (`None` = no filtering).

---

## 5. Installation & Environment Setup (Windows)

- **Required Python version:** Python `>= 3.9` (tested on Python `3.13.5`).

```powershell
# 1. Navigate to the repository root
cd GeneWeaver

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install base, testing, and dashboard dependencies
pip install -r requirements.txt

# 4. Optional: install editable package + PyTorch for CUDA GPU execution
pip install -e ".[gpu,dev,dashboard]"
```
*(In Google Colab with a T4 GPU runtime, PyTorch with CUDA is pre-installed; `pip install -r requirements.txt` is sufficient.)*

---

## 6. Running the Application & Tests

### Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```
1. Enter a 20-nt guide sequence:
   - Use **`ACGTACGTACGTACGTACGT`** with **`data/geneweaver_synthetic_benchmark.fasta`**, or
   - Use **`GUCGAUCGAUCGAUCGAUCA`** with **`data/sample.fasta`**, or upload your own `.fasta`/`.fa` file.
2. Choose **Execution Backend** (`auto`, `cpu`, or `gpu`), **Strands** (`Both`, `+`, or `-`), and optional **Max mismatches** filter.
3. Click **Run Search** to inspect metrics, mismatch/strand distribution charts, the ranked candidate table, and **Download CSV** / **Download JSON** buttons.
4. Switch to the **CPU vs. GPU Benchmarks** tab to run repeatable benchmarks, view speedup/throughput charts, download `geneweaver_benchmarks.json`, or upload a saved Colab GPU benchmark JSON report.

### Example Python Usage & CSV/JSON Export
```python
from geneweaver.engine import run_fasta_search
from geneweaver.export import export_results_to_csv, export_results_to_json

out = run_fasta_search(
    guide="ACGTACGTACGTACGTACGT",
    fasta_path="data/geneweaver_synthetic_benchmark.fasta",
    backend="auto",
    max_mismatches=2,
)
print(f"Backend={out.actual_backend}, Device={out.device}, Found={len(out.results)}")

export_results_to_csv(out, "results/candidates.csv")
export_results_to_json(out, "results/candidates.json")
```

### Run CPU/GPU Benchmarking in Google Colab (CUDA GPU)
1. Upload `GeneWeaver_GPU_Benchmark.ipynb` to Google Colab and select **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU**.
2. Run all cells in order (`Runtime -> Run all`). The notebook clones the repository, verifies CUDA, checks CPU/GPU parity on `data/geneweaver_synthetic_benchmark.fasta` (`ACGTACGTACGTACGTACGT`), runs `run_benchmark_suite()` (`input_sizes=(100, 500, 2000)`, `batch_sizes=(64, 256, 1024)`, `warmup_runs=1`, `repeats=5`), displays tables/charts, and downloads `geneweaver_benchmarks.json`.
3. Launch the local Streamlit dashboard (`streamlit run app.py`), open the **CPU vs. GPU Benchmarks** tab, and upload `geneweaver_benchmarks.json` to inspect live GPU timings, transfer overhead, throughput, and speedup charts.

### Run CPU Benchmarking from CLI (Local Windows)
```powershell
$env:PYTHONPATH="src"; python -c "from geneweaver.benchmark import run_benchmark_suite, export_benchmark_to_json; recs = run_benchmark_suite('ACGTACGTACGTACGTACGT'); export_benchmark_to_json(recs, 'results/geneweaver_benchmarks.json'); print(f'Saved {len(recs)} benchmark records to results/geneweaver_benchmarks.json')"
```

### Run the Automated Test Suite
```powershell
python -m pytest -v
```
- **Local CPU-only Windows environment:** `205 passed, 1 skipped` (`TestActualCudaExecution::test_cuda_execution_parity_with_cpu` skips automatically when CUDA is unavailable).
- **Google Colab GPU runtime (Tesla T4):** Executes all tests including live CUDA parity.

---

## 7. Benchmark Methodology & Observed Results (`benchmark.py`)

`run_benchmark_case()` and `run_benchmark_suite()` measure repeatable performance on identical synthetic candidate sets:
- Executes unmeasured **warm-up** runs (`warmup_runs=1`) before timing.
- Records **median** CPU time (`time.perf_counter()`), and when CUDA is available, separates **host/device transfer time**, **CUDA compute time** (with `torch.cuda.synchronize()`), **end-to-end GPU time**, and computes `Speedup = CPU median / GPU median` alongside CPU/GPU parity verification.
- When CUDA is unavailable, GPU timing and speedup fields are explicitly omitted (`None`) rather than fabricated.

**Observed Local CPU Baseline (Windows, Python 3.13.5, `repeats=5`, `warmup_runs=1`, `gpu_available=False`):**

| Input Size (Candidates) | Batch Size | CPU Median (ms) | CPU Throughput (cand/s) | GPU Timings / Speedup |
| :-: | :-: | :-: | :-: | :-: |
| 100 | 64 | 1.392 | 71,828.8 | N/A (CUDA unavailable locally) |
| 500 | 256 | 5.372 | 93,070.0 | N/A (CUDA unavailable locally) |
| 2000 | 256 | 14.378 | 139,103.3 | N/A (CUDA unavailable locally) |

*(Run `run_benchmark_suite()` in Google Colab T4 and upload `geneweaver_benchmarks.json` in the dashboard to compare live CUDA transfer/compute times and speedup.)*

---

## 8. Limitations & Future Improvements

- **Limitations:**
  - Restricted to SpCas9 (`NGG` PAM) and fixed-length 20-nt ungapped comparison (`matches - mismatches`).
  - Does not model DNA/RNA bulges, chromatin accessibility, or biological cleavage efficiency.
  - Local CPU-only machines cannot validate CUDA kernel speedups without an NVIDIA GPU runtime (e.g. Google Colab).
- **Future Improvements:**
  - Support additional Cas enzymes/PAMs (e.g., Cas12a `TTTV`).
  - Vectorized or compiled PAM scanning for multi-megabase genomes.
  - Optional bulge-aware gapped alignment backend.
