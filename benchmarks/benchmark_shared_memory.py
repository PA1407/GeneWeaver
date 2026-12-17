
import sys
import statistics
from pathlib import Path

import numpy as np
from numba import cuda

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.alignment.gpu_engine import (
    encode_sequence_vectorized,
    alignment_kernel,
)
from src.alignment.gpu_shared_memory import shared_alignment_kernel


def measure_kernel(kernel, blocks, threads, args, shared_bytes=0):
    """Measure kernel execution using CUDA events."""

    start_event = cuda.event(timing=True)
    end_event = cuda.event(timing=True)

    start_event.record()

    if shared_bytes:
        kernel[blocks, threads, 0, shared_bytes](*args)
    else:
        kernel[blocks, threads](*args)

    end_event.record()
    end_event.synchronize()

    return cuda.event_elapsed_time(start_event, end_event) / 1000.0


def benchmark():
    guide_sequence = "ATGCGTACGTAGCTAGCTAA"
    genome_sizes = [10_000, 100_000, 500_000, 1_000_000]
    block_sizes = [64, 128, 256]

    warmup_runs = 3
    measured_runs = 15

    print("\nDAY 16: CUDA BLOCK SIZE AND MEMORY STRATEGY")
    print("=" * 75)
    print("GPU: NVIDIA GeForce RTX 3050 Laptop GPU")
    print(f"Block sizes: {block_sizes}")

    guide = encode_sequence_vectorized(guide_sequence)
    d_guide = cuda.to_device(guide)

    for size in genome_sizes:
        print("\n" + "-" * 75)
        print(f"Genome size: {size:,} bases")

        rng = np.random.default_rng(42)
        genome = rng.integers(0, 4, size=size, dtype=np.int32)
        d_genome = cuda.to_device(genome)

        total_windows = size - len(guide) + 1

        for threads in block_sizes:
            blocks = (total_windows + threads - 1) // threads

            d_global_output = cuda.device_array(
                total_windows, dtype=np.int32
            )
            d_shared_output = cuda.device_array(
                total_windows, dtype=np.int32
            )

            shared_bytes = (
                threads + len(guide) - 1
            ) * np.dtype(np.int32).itemsize

            global_args = (
                d_guide, d_genome, d_global_output
            )
            shared_args = (
                d_guide, d_genome, d_shared_output
            )

            # Warm up both kernels for this block configuration.
            for _ in range(warmup_runs):
                measure_kernel(
                    alignment_kernel,
                    blocks,
                    threads,
                    global_args,
                )
                measure_kernel(
                    shared_alignment_kernel,
                    blocks,
                    threads,
                    shared_args,
                    shared_bytes,
                )

            global_times = []
            shared_times = []

            # Alternate execution order to reduce ordering bias.
            for run in range(measured_runs):
                if run % 2 == 0:
                    global_time = measure_kernel(
                        alignment_kernel,
                        blocks,
                        threads,
                        global_args,
                    )
                    shared_time = measure_kernel(
                        shared_alignment_kernel,
                        blocks,
                        threads,
                        shared_args,
                        shared_bytes,
                    )
                else:
                    shared_time = measure_kernel(
                        shared_alignment_kernel,
                        blocks,
                        threads,
                        shared_args,
                        shared_bytes,
                    )
                    global_time = measure_kernel(
                        alignment_kernel,
                        blocks,
                        threads,
                        global_args,
                    )

                global_times.append(global_time)
                shared_times.append(shared_time)

            # Validate results outside the timed sections.
            global_results = d_global_output.copy_to_host()
            shared_results = d_shared_output.copy_to_host()

            if not np.array_equal(global_results, shared_results):
                raise AssertionError(
                    f"Mismatch at genome size {size}, "
                    f"block size {threads}"
                )

            global_median = statistics.median(global_times)
            shared_median = statistics.median(shared_times)

            ratio = global_median / shared_median

            print(
                f"Block {threads:3d} | "
                f"Global: {global_median * 1000:.3f} ms | "
                f"Shared: {shared_median * 1000:.3f} ms | "
                f"Global/Shared: {ratio:.2f}x | "
                f"Correct: PASS"
            )

    print("\n" + "=" * 75)
    print("BLOCK SIZE EXPERIMENT COMPLETED")


if __name__ == "__main__":
    if not cuda.is_available():
        raise RuntimeError("CUDA is not available")

    benchmark()
