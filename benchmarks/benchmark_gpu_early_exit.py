
import statistics
import time

import numpy as np
from numba import cuda

from src.alignment.gpu_engine import (
    encode_sequence_vectorized,
    alignment_kernel,
    gpu_alignment,
    process_alignment_results,
)


@cuda.jit
def early_exit_alignment_kernel(
    guide,
    genome,
    mismatch_counts,
    max_mismatches,
):
    """Compare one genomic window per thread, stopping early."""

    position = cuda.grid(1)

    if position < mismatch_counts.size:
        mismatches = 0

        for j in range(guide.size):
            if guide[j] != genome[position + j]:
                mismatches += 1

                # Stop once this window cannot qualify as a match.
                if mismatches > max_mismatches:
                    break

        mismatch_counts[position] = mismatches


def gpu_alignment_early_exit(
    guide_sequence,
    genomic_sequence,
    max_mismatches=2,
):
    """Run GPU alignment using the experimental early-exit kernel."""

    if not guide_sequence:
        raise ValueError("Guide sequence cannot be empty")

    if max_mismatches < 0:
        raise ValueError("Maximum mismatches cannot be negative")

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

    threads_per_block = 128

    blocks_per_grid = (
        total_windows + threads_per_block - 1
    ) // threads_per_block

    early_exit_alignment_kernel[
        blocks_per_grid,
        threads_per_block,
    ](
        d_guide,
        d_genome,
        d_mismatch_counts,
        max_mismatches,
    )

    mismatch_counts = d_mismatch_counts.copy_to_host()

    return process_alignment_results(
        mismatch_counts,
        genomic_sequence,
        len(guide_sequence),
        max_mismatches,
    )



def compare_kernels(guide, genome, threshold, runs=15):
    baseline_times = []
    early_times = []

    baseline_results = None
    early_results = None

    for run in range(runs):
        # Alternate execution order to reduce order bias.
        if run % 2 == 0:
            start = time.perf_counter()
            baseline_results = gpu_alignment(
                guide, genome, threshold
            )
            baseline_times.append(
                time.perf_counter() - start
            )

            start = time.perf_counter()
            early_results = gpu_alignment_early_exit(
                guide, genome, threshold
            )
            early_times.append(
                time.perf_counter() - start
            )

        else:
            start = time.perf_counter()
            early_results = gpu_alignment_early_exit(
                guide, genome, threshold
            )
            early_times.append(
                time.perf_counter() - start
            )

            start = time.perf_counter()
            baseline_results = gpu_alignment(
                guide, genome, threshold
            )
            baseline_times.append(
                time.perf_counter() - start
            )

    if baseline_results != early_results:
        raise AssertionError("Kernel results differ")

    baseline_median = statistics.median(baseline_times)
    early_median = statistics.median(early_times)

    return (
        baseline_results,
        baseline_median,
        early_median,
    )


def generate_genome(size, guide):
    """Generate a reproducible random genome with exact matches."""

    rng = np.random.default_rng(42)

    genome = "".join(
        rng.choice(
            np.array(list("ATGC")),
            size=size,
        )
    )

    genome = (
        genome[:100]
        + guide
        + genome[100 + len(guide):]
    )

    genome = (
        genome[:500]
        + guide
        + genome[500 + len(guide):]
    )

    return genome



def main():
    guide = "ATGCGTACGTAGCTAGCTAA"

    sizes = [100_000, 500_000, 1_000_000]
    thresholds = [0, 1, 2, 5, 10]

    print("CUDA EARLY-EXIT KERNEL EXPERIMENT")
    print("15-RUN ALTERNATING MEDIAN COMPARISON")
    print("=" * 75)

    for size in sizes:
        genome = generate_genome(size, guide)

        print(f"\n{'=' * 75}")
        print(f"GENOME SIZE: {size:,}")
        print(f"{'=' * 75}")

        for threshold in thresholds:

            # Warm up both implementations before measurement.
            baseline_warmup = gpu_alignment(
                guide,
                genome,
                threshold,
            )

            early_warmup = gpu_alignment_early_exit(
                guide,
                genome,
                threshold,
            )

            if baseline_warmup != early_warmup:
                raise AssertionError(
                    f"Warm-up results differ at threshold {threshold}"
                )

            (
                results,
                baseline_time,
                early_time,
            ) = compare_kernels(
                guide,
                genome,
                threshold,
                runs=15,
            )

            speedup = baseline_time / early_time

            print(f"\nThreshold: {threshold}")
            print(f"Matches found: {len(results):,}")
            print(f"Original kernel: {baseline_time:.6f} seconds")
            print(f"Early-exit kernel: {early_time:.6f} seconds")
            print(f"Speedup: {speedup:.3f}x")
            print("Results identical: True")

    print("\nEXPERIMENT COMPLETED SUCCESSFULLY")



if __name__ == "__main__":
    main()
