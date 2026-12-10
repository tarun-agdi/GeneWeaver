"""End-to-end GPU pipeline consistency tests (requires CUDA)."""
import pytest

from src.project.cuda_alignment import is_cuda_available
from src.project.pipeline import run_pipeline
from src.project.gpu_pipeline import run_gpu_pipeline

pytestmark = pytest.mark.skipif(not is_cuda_available(), reason="CUDA GPU not available")


def test_cpu_and_gpu_pipeline_return_same_results(tmp_path):
    # 20-base protospacer followed by NGG PAM; repeated to create multiple sites.
    guide = "A" * 20
    fasta = tmp_path / "mini.fasta"
    fasta.write_text(">chr1\n" + (guide + "AGG" + "C" * 30) * 8 + "\n", encoding="utf-8")

    cpu = run_pipeline(fasta, guide, chunk_size=64, overlap=22, max_mismatches=0)
    gpu = run_gpu_pipeline(
        fasta, guide, chunk_size=64, overlap=22, candidate_batch_size=3,
        max_device_bytes=64 * 1024,
    )

    key = lambda rows: sorted(
        (r.sequence_id, r.position, r.strand, r.protospacer, r.pam, r.mismatches)
        for r in rows
    )
    assert key(cpu) == key(gpu)
