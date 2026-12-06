"""
Streamlit dashboard for GeneWeaver: GPU-Accelerated CRISPR Alignment Engine.

Provides an interactive interface over the existing ``geneweaver`` pipeline
without duplicating scanning, alignment, ranking, filtering, or export logic.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import streamlit as st

# Ensure src/ is importable when running via `streamlit run app.py`
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from geneweaver.analysis import get_pam_proximal_mismatch_positions
from geneweaver.engine import SearchResult, run_fasta_search
from geneweaver.export import results_to_csv_string, results_to_json_string
from geneweaver.models import CandidateResult
from geneweaver.performance import PerformanceSummary, TimedSearchResult, run_timed_fasta_search

SAMPLE_FASTA_PATH = Path(__file__).resolve().parent / "data" / "sample.fasta"
DEFAULT_GUIDE = "GUCGAUCGAUCGAUCGAUCA"


def execute_fasta_bytes_search(
    guide: str,
    fasta_bytes: bytes,
    backend: str = "auto",
    strands: str = "+-",
    max_mismatches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> SearchResult:
    """Write uploaded FASTA bytes to a temp file and invoke ``run_fasta_search``."""
    if not fasta_bytes:
        raise ValueError("Uploaded FASTA file is empty.")

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".fasta", delete=False
        ) as tmp_file:
            tmp_file.write(fasta_bytes)
            tmp_path = Path(tmp_file.name)

        return run_fasta_search(
            guide=guide,
            fasta_path=tmp_path,
            backend=backend,
            strands=strands,
            max_mismatches=max_mismatches,
            allow_cpu_fallback=allow_cpu_fallback,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def execute_dashboard_search(
    guide: str,
    use_sample_fasta: bool,
    uploaded_bytes: Optional[bytes] = None,
    sample_fasta_path: Path = SAMPLE_FASTA_PATH,
    backend: str = "auto",
    strands: str = "+-",
    max_mismatches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> SearchResult:
    """Dispatch dashboard inputs to ``run_fasta_search`` cleanly."""
    clean_guide = guide.strip()
    if not clean_guide:
        raise ValueError("Please enter a 20-nucleotide guide sequence.")

    if use_sample_fasta:
        if not sample_fasta_path.exists():
            raise FileNotFoundError(f"Sample FASTA not found: {sample_fasta_path}")
        return run_fasta_search(
            guide=clean_guide,
            fasta_path=sample_fasta_path,
            backend=backend,
            strands=strands,
            max_mismatches=max_mismatches,
            allow_cpu_fallback=allow_cpu_fallback,
        )

    if uploaded_bytes is None:
        raise ValueError("Please upload a FASTA file or select the sample FASTA option.")

    return execute_fasta_bytes_search(
        guide=clean_guide,
        fasta_bytes=uploaded_bytes,
        backend=backend,
        strands=strands,
        max_mismatches=max_mismatches,
        allow_cpu_fallback=allow_cpu_fallback,
    )


def execute_timed_dashboard_search(
    guide: str,
    use_sample_fasta: bool,
    uploaded_bytes: Optional[bytes] = None,
    sample_fasta_path: Path = SAMPLE_FASTA_PATH,
    backend: str = "auto",
    strands: str = "+-",
    max_mismatches: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> TimedSearchResult:
    """Dispatch dashboard inputs to ``run_timed_fasta_search`` cleanly."""
    clean_guide = guide.strip()
    if not clean_guide:
        raise ValueError("Please enter a 20-nucleotide guide sequence.")

    if use_sample_fasta:
        if not sample_fasta_path.exists():
            raise FileNotFoundError(f"Sample FASTA not found: {sample_fasta_path}")
        return run_timed_fasta_search(
            guide=clean_guide,
            fasta_path=sample_fasta_path,
            backend=backend,
            strands=strands,
            max_mismatches=max_mismatches,
            allow_cpu_fallback=allow_cpu_fallback,
        )

    if uploaded_bytes is None:
        raise ValueError("Please upload a FASTA file or select the sample FASTA option.")
    if not uploaded_bytes:
        raise ValueError("Uploaded FASTA file is empty.")

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", suffix=".fasta", delete=False
        ) as tmp_file:
            tmp_file.write(uploaded_bytes)
            tmp_path = Path(tmp_file.name)

        return run_timed_fasta_search(
            guide=clean_guide,
            fasta_path=tmp_path,
            backend=backend,
            strands=strands,
            max_mismatches=max_mismatches,
            allow_cpu_fallback=allow_cpu_fallback,
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def format_performance_summary(summary: PerformanceSummary) -> Dict[str, str]:
    """Format PerformanceSummary fields for clean dashboard display."""
    throughput_str = (
        f"{summary.candidates_per_second:,.1f} cand/s"
        if summary.candidates_per_second is not None
        else "N/A"
    )
    return {
        "Execution Time": f"{summary.elapsed_seconds * 1000:.2f} ms",
        "Throughput": throughput_str,
        "Backend": summary.actual_backend.upper(),
        "Device": summary.device.upper(),
        "Note": summary.timing_note,
    }


def format_candidates_for_table(
    candidates: Sequence[CandidateResult],
) -> List[Dict[str, Any]]:
    """Format CandidateResult objects into display rows for the dashboard table."""
    rows: List[Dict[str, Any]] = []
    for c in candidates:
        mm_pos = ", ".join(str(p) for p in c.mismatch_positions) or "-"
        pam_prox = ", ".join(
            str(p) for p in get_pam_proximal_mismatch_positions(c)
        ) or "-"
        rows.append(
            {
                "Sequence ID": c.sequence_id,
                "Start": c.start,
                "End": c.end,
                "Strand": c.strand,
                "Protospacer": c.protospacer,
                "PAM": c.pam,
                "Mismatch Count": c.mismatch_count,
                "Mismatch Positions (0-based)": mm_pos,
                "PAM-Proximal (1-based)": pam_prox,
                "Score": c.score,
            }
        )
    return rows


def main() -> None:
    """Render the GeneWeaver Streamlit dashboard."""
    st.set_page_config(page_title="GeneWeaver — CRISPR Alignment", layout="wide")
    st.title("GeneWeaver — GPU-Accelerated CRISPR Alignment Engine")
    st.caption(
        "SpCas9 (NGG PAM) 20-nt target search and ungapped mismatch scoring "
        "(computational search metric, not a biological cleavage-risk prediction)."
    )

    with st.sidebar:
        st.header("Search Configuration")
        guide_input = st.text_input(
            "20-nt Guide Sequence (DNA or RNA)",
            value=DEFAULT_GUIDE,
            help="Accepts A, C, G, T, and RNA U (converted to T).",
        )

        source_choice = st.radio(
            "Reference Sequence Source",
            options=["Use sample FASTA (data/sample.fasta)", "Upload FASTA file"],
        )
        use_sample = source_choice.startswith("Use sample FASTA")
        uploaded_file = None
        if not use_sample:
            uploaded_file = st.file_uploader(
                "Upload FASTA (.fasta, .fa, .fna)",
                type=["fasta", "fa", "fna", "txt"],
            )

        backend = st.selectbox(
            "Execution Backend",
            options=["auto", "cpu", "gpu"],
            index=0,
        )
        allow_fallback = st.checkbox(
            "Allow CPU fallback if CUDA GPU is unavailable",
            value=True,
        )

        strand_label = st.selectbox(
            "Strands to Scan",
            options=["Both (+ and -)", "Forward (+)", "Reverse (-)"],
            index=0,
        )
        strand_map = {
            "Both (+ and -)": "+-",
            "Forward (+)": "+",
            "Reverse (-)": "-",
        }
        strands = strand_map[strand_label]

        enable_filter = st.checkbox("Filter by max mismatches", value=False)
        max_mismatches: Optional[int] = None
        if enable_filter:
            max_mismatches = st.slider("Max mismatches allowed", 0, 20, 3)

        run_clicked = st.button("Run Search", type="primary", use_container_width=True)

    if not run_clicked:
        st.info("Configure your guide sequence and FASTA input in the sidebar, then click **Run Search**.")
        return

    uploaded_bytes = uploaded_file.getvalue() if uploaded_file is not None else None
    try:
        timed_result = execute_timed_dashboard_search(
            guide=guide_input,
            use_sample_fasta=use_sample,
            uploaded_bytes=uploaded_bytes,
            backend=backend,
            strands=strands,
            max_mismatches=max_mismatches,
            allow_cpu_fallback=allow_fallback,
        )
    except (ValueError, TypeError, FileNotFoundError, RuntimeError, UnicodeDecodeError) as exc:
        st.error(f"Search error: {exc}")
        return

    search_result = timed_result.search_result
    perf = timed_result.summary
    perf_display = format_performance_summary(perf)

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Candidates", len(search_result.results))
    col2.metric("Actual Backend", perf_display["Backend"])
    col3.metric("Device", perf_display["Device"])
    col4.metric("Execution Time", perf_display["Execution Time"])
    col5.metric("Throughput", perf_display["Throughput"])
    st.caption(perf_display["Note"])

    if search_result.used_fallback:
        st.warning(
            "GPU backend was requested, but CUDA is unavailable in this environment. "
            "Executed using the CPU fallback."
        )

    if not search_result.results:
        st.info("No matching SpCas9 NGG candidates were found for the current settings.")
        return

    table_rows = format_candidates_for_table(search_result.results)
    st.subheader("Ranked Candidate Results")
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.subheader("Export Results")
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download CSV",
            data=results_to_csv_string(search_result),
            file_name="geneweaver_results.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download JSON",
            data=results_to_json_string(search_result),
            file_name="geneweaver_results.json",
            mime="application/json",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()
