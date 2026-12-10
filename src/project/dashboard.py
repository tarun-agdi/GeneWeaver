"""Minimal Textual TUI for launching and observing a GeneWeaver scan."""
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical
from textual.widgets import Button, DataTable, Footer, Header, Input, ProgressBar, Static
from textual.worker import Worker, WorkerState

from .cuda_alignment import is_cuda_available
from .gpu_pipeline import run_gpu_pipeline


class GeneWeaverDashboard(App):
    TITLE = "GeneWeaver | GPU CRISPR Alignment"
    CSS = """
    Screen { padding: 1; }
    .field { width: 1fr; }
    #status { height: 3; border: round $accent; padding: 1; }
    #metrics { height: 3; }
    #results { height: 1fr; }
    """

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical():
            yield Static("FASTA input path")
            yield Input(placeholder="data/sample.fasta", id="fasta")
            yield Static("20-base guide RNA / DNA sequence")
            yield Input(placeholder="ACGTACGTACGTACGTACGT", id="guide")
            with Horizontal():
                yield Button("Start GPU scan", id="start", variant="success")
                yield Button("Quit", id="quit", variant="error")
            yield Static("Ready. CUDA availability: checking...", id="status")
            yield ProgressBar(total=100, show_eta=False, id="progress")
            yield Static("GPU memory: not sampled | Results: 0", id="metrics")
            yield DataTable(id="results")
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#results", DataTable)
        table.add_columns("Sequence", "Position", "Strand", "Mismatches", "Score")
        available = is_cuda_available()
        self.query_one("#status", Static).update(
            f"CUDA {'available' if available else 'NOT available'} — "
            "provide a FASTA path and guide sequence to begin."
        )
        self.query_one("#progress", ProgressBar).update(progress=0)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "quit":
            self.exit()
        elif event.button.id == "start":
            self.start_scan()

    def start_scan(self) -> None:
        fasta = self.query_one("#fasta", Input).value.strip()
        guide = self.query_one("#guide", Input).value.strip()
        if not fasta or not Path(fasta).is_file():
            self.query_one("#status", Static).update("ERROR: FASTA file does not exist.")
            return
        if len(guide.replace("U", "T").upper()) != 20:
            self.query_one("#status", Static).update("ERROR: guide must be exactly 20 bases.")
            return
        if not is_cuda_available():
            self.query_one("#status", Static).update("ERROR: compatible CUDA GPU not detected.")
            return
        self.query_one("#status", Static).update("Scanning… GPU work is running in a background thread.")
        self.query_one("#progress", ProgressBar).update(progress=25)
        self.run_worker(lambda: self._scan(fasta, guide), thread=True, name="geneweaver-scan", exclusive=True)

    def _scan(self, fasta: str, guide: str):
        try:
            results = run_gpu_pipeline(fasta, guide)
            self.call_from_thread(self._show_results, results)
        except Exception as exc:
            self.call_from_thread(self.query_one("#status", Static).update, f"SCAN FAILED: {exc}")

    def _show_results(self, results) -> None:
        table = self.query_one("#results", DataTable)
        table.clear()
        for item in results:
            table.add_row(item.sequence_id, str(item.position), item.strand,
                          str(item.mismatches), f"{item.score:.2f}")
        self.query_one("#progress", ProgressBar).update(progress=100)
        self.query_one("#metrics", Static).update(f"GPU memory: see nvidia-smi | Results: {len(results)}")
        self.query_one("#status", Static).update("Scan completed successfully.")


if __name__ == "__main__":
    GeneWeaverDashboard().run()
