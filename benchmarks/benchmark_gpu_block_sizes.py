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
    process_alignment_results,
)


def gpu_alignment_with_block_size(
    guide_sequence,
    genomic_sequence,
    max_mismatches,
    threads_per_block,
):
    guide = encode_sequence_vectorized(guide_sequence)
    genome = encode_sequence_vectorized(genomic_sequence)

    if len(guide) > len(genome):
        return []

    total_windows = len(genome) - len(guide) + 1

    d_guide = cuda.to_device(guide)
    d_genome = cuda.to_device(genome)

    d_mismatch_counts = cuda.device_array(
        total_windows,
        dtype=np.int32,
    )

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


def benchmark():
    rng = np.random.default_rng(42)

    guide = "ACGTACGTACGTACGTACGT"

    block_sizes = [64, 128, 256, 512, 1024]
    genome_sizes = [100_000, 500_000, 1_000_000]

    max_mismatches = 2
    runs = 15

    print("\nCUDA BLOCK SIZE BENCHMARK")
    print("=" * 75)

    for genome_size in genome_sizes:
        genome = "".join(
            rng.choice(
                np.array(list("ACGT")),
                size=genome_size,
            )
        )

        print(f"\nGenome size: {genome_size:,}")

        # Warm up CUDA compilation and execution.
        for block_size in block_sizes:
            gpu_alignment_with_block_size(
                guide,
                genome,
                max_mismatches,
                block_size,
            )

        baseline_results = None
        timings = {size: [] for size in block_sizes}

        # Alternate block-size order to reduce ordering bias.
        for run in range(runs):
            order = (
                block_sizes
                if run % 2 == 0
                else list(reversed(block_sizes))
            )

            for block_size in order:
                start = time.perf_counter()

                results = gpu_alignment_with_block_size(
                    guide,
                    genome,
                    max_mismatches,
                    block_size,
                )

                elapsed = time.perf_counter() - start
                timings[block_size].append(elapsed)

                if baseline_results is None:
                    baseline_results = results
                elif results != baseline_results:
                    raise AssertionError(
                        f"Results differ for block size {block_size}"
                    )

        medians = {
            size: float(np.median(values))
            for size, values in timings.items()
        }

        reference = medians[128]

        print("\nBlock size | Median time | Relative speed")
        print("-" * 48)

        for block_size in block_sizes:
            median = medians[block_size]
            speedup = reference / median

            print(
                f"{block_size:10} | "
                f"{median:.6f}s | "
                f"{speedup:.3f}x"
            )

    print("\nAll block sizes produced identical results.")
    print("Benchmark completed.")


if __name__ == "__main__":
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available")

    benchmark()
