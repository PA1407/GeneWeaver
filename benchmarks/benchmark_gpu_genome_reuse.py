
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import time
import numpy as np
from numba import cuda

from src.alignment.gpu_engine import (
    encode_sequence_vectorized,
    alignment_kernel,
    gpu_alignment,
    process_alignment_results,
)


def gpu_alignment_with_device_genome(
    d_genome,
    guide_sequence,
    genomic_sequence,
    max_mismatches=2,
):
    """Align using a genome that is already resident on the GPU."""

    if not guide_sequence:
        raise ValueError("Guide sequence cannot be empty")

    if max_mismatches < 0:
        raise ValueError("Maximum mismatches cannot be negative")

    guide = encode_sequence_vectorized(guide_sequence)

    if len(guide) > len(genomic_sequence):
        return []

    d_guide = cuda.to_device(guide)

    total_windows = len(genomic_sequence) - len(guide) + 1

    d_mismatch_counts = cuda.device_array(
        total_windows,
        dtype=np.int32,
    )

    threads_per_block = 128

    blocks_per_grid = (
        total_windows + threads_per_block - 1
    ) // threads_per_block

    alignment_kernel[
        blocks_per_grid,
        threads_per_block,
    ](
        d_guide,
        d_genome,
        d_mismatch_counts,
    )

    mismatch_counts = d_mismatch_counts.copy_to_host()

    return process_alignment_results(
        mismatch_counts,
        genomic_sequence,
        len(guide_sequence),
        max_mismatches,
    )


def create_test_data(genome_size, guide_count):
    rng = np.random.default_rng(42)

    bases = np.array(list("ACGT"))

    genome_array = rng.choice(bases, size=genome_size)
    genome = "".join(genome_array)

    positions = np.linspace(
        0,
        genome_size - 20,
        num=guide_count,
        dtype=int,
    )

    guides = [
        genome[position:position + 20]
        for position in positions
    ]

    return genome, guides


def benchmark():
    genome_sizes = [100_000, 500_000, 1_000_000]
    guide_counts = [1, 10, 50]

    runs = 7
    max_mismatches = 2

    print("\nGPU-RESIDENT GENOME REUSE BENCHMARK")
    print("=" * 80)

    for genome_size in genome_sizes:

        print(f"\nGenome size: {genome_size:,}")

        for guide_count in guide_counts:

            genome, guides = create_test_data(
                genome_size,
                guide_count,
            )

            # Warm up both implementations.
            gpu_alignment(
                guides[0],
                genome,
                max_mismatches,
            )

            warmup_genome = encode_sequence_vectorized(genome)
            d_warmup_genome = cuda.to_device(warmup_genome)

            gpu_alignment_with_device_genome(
                d_warmup_genome,
                guides[0],
                genome,
                max_mismatches,
            )

            baseline_times = []
            reuse_times = []

            for run in range(runs):

                # Baseline: genome is encoded and transferred
                # separately for every guide.
                start = time.perf_counter()

                baseline_results = [
                    gpu_alignment(
                        guide,
                        genome,
                        max_mismatches,
                    )
                    for guide in guides
                ]

                baseline_times.append(
                    time.perf_counter() - start
                )

                # Optimized: encode and transfer genome once.
                start = time.perf_counter()

                encoded_genome = encode_sequence_vectorized(
                    genome
                )

                d_genome = cuda.to_device(encoded_genome)

                reuse_results = [
                    gpu_alignment_with_device_genome(
                        d_genome,
                        guide,
                        genome,
                        max_mismatches,
                    )
                    for guide in guides
                ]

                reuse_times.append(
                    time.perf_counter() - start
                )

                if baseline_results != reuse_results:
                    raise AssertionError(
                        "Baseline and genome-reuse results differ"
                    )

            baseline_median = float(
                np.median(baseline_times)
            )

            reuse_median = float(
                np.median(reuse_times)
            )

            speedup = baseline_median / reuse_median

            print(
                f"\nGuides: {guide_count}"
            )

            print(
                f"Baseline total: {baseline_median:.6f}s"
            )

            print(
                f"Genome reuse total: {reuse_median:.6f}s"
            )

            print(
                f"Baseline per guide: "
                f"{baseline_median / guide_count:.6f}s"
            )

            print(
                f"Reuse per guide: "
                f"{reuse_median / guide_count:.6f}s"
            )

            print(
                f"Speedup: {speedup:.3f}x"
            )

    print("\nAll baseline and genome-reuse results matched.")
    print("Benchmark completed.")


if __name__ == "__main__":
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available")

    benchmark()
