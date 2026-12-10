"""Run CPU-vs-GPU end-to-end benchmark on the same FASTA input."""
import argparse
import csv
import json
from pathlib import Path

from src.project.benchmark import benchmark_function, calculate_speedup
from src.project.cuda_alignment import is_cuda_available
from src.project.pipeline import run_pipeline
from src.project.gpu_pipeline import run_gpu_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", required=True, help="Input FASTA path")
    parser.add_argument("--guide", required=True, help="20-base guide DNA/RNA sequence")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=1_000_000)
    parser.add_argument("--overlap", type=int, default=22)
    parser.add_argument("--candidate-batch-size", type=int, default=10_000)
    parser.add_argument("--max-device-mb", type=int, default=64)
    parser.add_argument("--output", default="benchmark_results")
    args = parser.parse_args()

    fasta = Path(args.fasta)
    if not fasta.is_file():
        raise SystemExit(f"FASTA file not found: {fasta}")
    if not is_cuda_available():
        raise SystemExit("CUDA is unavailable. Run this benchmark on a compatible NVIDIA GPU.")

    cpu_fn = lambda: run_pipeline(
        fasta_path=fasta,
        guide_rna=args.guide,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )
    gpu_fn = lambda: run_gpu_pipeline(
        fasta_path=fasta,
        guide_rna=args.guide,
        chunk_size=args.chunk_size,
        overlap=args.overlap,
        candidate_batch_size=args.candidate_batch_size,
        max_device_bytes=args.max_device_mb * 1024 * 1024,
    )

    print("Warming up CPU and GPU implementations...")
    cpu_stats = benchmark_function(cpu_fn, repeats=args.repeats, warmup=args.warmup)
    gpu_stats = benchmark_function(gpu_fn, repeats=args.repeats, warmup=args.warmup)

    # Compare correctness separately from timing: identical result signatures required.
    cpu_results = cpu_fn()
    gpu_results = gpu_fn()
    signature = lambda rows: sorted(
        (r.sequence_id, r.position, r.strand, r.protospacer, r.pam, r.mismatches)
        for r in rows
    )
    results_match = signature(cpu_results) == signature(gpu_results)
    speedup = calculate_speedup(cpu_stats["median_ms"], gpu_stats["median_ms"])

    report = {
        "fasta": str(fasta),
        "guide": args.guide,
        "cpu": cpu_stats,
        "gpu": gpu_stats,
        "cpu_result_count": len(cpu_results),
        "gpu_result_count": len(gpu_results),
        "results_match": results_match,
        "median_speedup": speedup,
        "target_100x_met": speedup >= 100,
        "note": "Measured on this machine and dataset; not a universal performance claim.",
    }

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_report.json"
    csv_path = output_dir / "benchmark_report.csv"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["implementation", "runs", "average_ms", "median_ms", "min_ms", "max_ms"])
        for label, stats in (("CPU", cpu_stats), ("GPU", gpu_stats)):
            writer.writerow([label, stats["runs"], stats["average_ms"], stats["median_ms"], stats["min_ms"], stats["max_ms"]])

    print(f"CPU median: {cpu_stats['median_ms']:.3f} ms")
    print(f"GPU median: {gpu_stats['median_ms']:.3f} ms")
    print(f"Median speedup: {speedup:.2f}x")
    print(f"CPU/GPU outputs identical: {results_match}")
    print(f"100x target: {'MET' if speedup >= 100 else 'NOT MET'}")
    print(f"Reports: {json_path} and {csv_path}")
    if not results_match:
        raise SystemExit("CPU and GPU results differ; investigate before presenting benchmark results.")


if __name__ == "__main__":
    main()
