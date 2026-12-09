
import sys
import time
from pathlib import Path

import numpy as np
from numba import cuda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment.gpu_engine import encode_sequence_vectorized, alignment_kernel


def cpu_reference(guide, genome):
    """Independent CPU calculation of mismatch counts."""
    windows = np.lib.stride_tricks.sliding_window_view(
        genome, len(guide)
    )
    return np.count_nonzero(windows != guide, axis=1)


def profile_gpu_alignment(guide_sequence, genome_sequence):
    """Measure CPU encoding, GPU transfers and CUDA kernel time."""

    total_start = time.perf_counter()

    # 1. CPU encoding
    start = time.perf_counter()
    guide = encode_sequence_vectorized(guide_sequence)
    genome = encode_sequence_vectorized(genome_sequence)
    encoding_time = time.perf_counter() - start

    if len(guide) > len(genome):
        raise ValueError("Genome must be at least as long as guide")

    total_windows = len(genome) - len(guide) + 1

    threads_per_block = 128
    blocks_per_grid = (
        total_windows + threads_per_block - 1
    ) // threads_per_block

    # 2. Guide transfer
    start = time.perf_counter()
    d_guide = cuda.to_device(guide)
    cuda.synchronize()
    guide_transfer = time.perf_counter() - start

    # 3. Genome transfer
    start = time.perf_counter()
    d_genome = cuda.to_device(genome)
    cuda.synchronize()
    genome_transfer = time.perf_counter() - start

    # 4. Output allocation
    d_mismatch_counts = cuda.device_array(
        total_windows, dtype=np.int32
    )

    # 5. Kernel execution measured using CUDA events
    kernel_start = cuda.event(timing=True)
    kernel_end = cuda.event(timing=True)

    kernel_start.record()

    alignment_kernel[
        blocks_per_grid, threads_per_block
    ](
        d_guide,
        d_genome,
        d_mismatch_counts
    )

    kernel_end.record()
    kernel_end.synchronize()

    kernel_time = (
        cuda.event_elapsed_time(kernel_start, kernel_end) / 1000.0
    )

    # 6. GPU-to-CPU transfer
    start = time.perf_counter()
    mismatch_counts = d_mismatch_counts.copy_to_host()
    result_transfer = time.perf_counter() - start

    total_time = time.perf_counter() - total_start

    return {
        "encoding": encoding_time,
        "guide_transfer": guide_transfer,
        "genome_transfer": genome_transfer,
        "kernel_execution": kernel_time,
        "result_transfer": result_transfer,
        "total": total_time,
        "windows": total_windows,
        "mismatch_counts": mismatch_counts,
        "genome": genome,
        "guide": guide,
    }


def benchmark():
    guide = "ATGCGTACGTAGCTAGCTAA"
    genome = "ATGC" * 125_000

    warmup_runs = 2
    measured_runs = 9

    print("\nDAY 15: GPU EXECUTION AND TRANSFER ANALYSIS")
    print("=" * 65)

    # Warm-up CUDA compilation and execution.
    for _ in range(warmup_runs):
        profile_gpu_alignment(guide, genome)

    measurements = []

    for run in range(measured_runs):
        results = profile_gpu_alignment(guide, genome)

        # Validate every measured GPU execution.
        expected = cpu_reference(
            results["guide"], results["genome"]
        )

        if not np.array_equal(
            results["mismatch_counts"], expected
        ):
            raise AssertionError(
                f"GPU results differ from CPU reference on run {run + 1}"
            )

        measurements.append(results)

        print(f"Completed run {run + 1}/{measured_runs}")

    metrics = [
        ("CPU encoding", "encoding"),
        ("Guide H2D transfer", "guide_transfer"),
        ("Genome H2D transfer", "genome_transfer"),
        ("CUDA kernel execution", "kernel_execution"),
        ("Result D2H transfer", "result_transfer"),
        ("End-to-end execution", "total"),
    ]

    print("\nMEDIAN PERFORMANCE")
    print("-" * 65)

    for label, key in metrics:
        values = np.array([item[key] for item in measurements])

        print(
            f"{label:<27} "
            f"Median: {np.median(values):.6f}s  "
            f"Std: {np.std(values):.6f}s"
        )

    print("-" * 65)
    print(
        f"Genome size: {len(genome):,} bases"
    )
    print(
        f"Guide length: {len(guide)} bases"
    )
    print(
        f"Windows processed: {measurements[0]['windows']:,}"
    )

    print("\nAll GPU mismatch counts match the CPU reference.")
    print("DAY 15 BENCHMARK COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available")

    benchmark()
