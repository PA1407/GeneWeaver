import random
import statistics
import time

from src.alignment.cpu_baseline import find_matches_with_mismatches
from src.alignment.gpu_async import GPUAsyncWorkspace, gpu_alignment_async


GUIDE = "ATGCGATCGATCGATCGATC"
GENOME_LENGTH = 100_000
THRESHOLDS = [0, 1, 2, 4]
RUNS = 7


def generate_genome(seed, match_count):
    rng = random.Random(seed)

    genome = [
        rng.choice("ACGT")
        for _ in range(GENOME_LENGTH)
    ]

    positions = []

    if match_count:
        spacing = GENOME_LENGTH // (match_count + 1)

        for index in range(1, match_count + 1):
            position = index * spacing

            genome[position:position + len(GUIDE)] = GUIDE
            positions.append(position)

    return "".join(genome)


def measure(function):
    timings = []
    result = None

    for _ in range(RUNS):
        start = time.perf_counter()
        result = function()
        timings.append(time.perf_counter() - start)

    return result, statistics.median(timings)


def verify_results(actual, expected, description):
    if actual != expected:
        raise AssertionError(
            f"Correctness failure: {description}"
        )


def main():
    workloads = {
        "Random": generate_genome(42, 0),
        "Sparse matches": generate_genome(43, 10),
        "Dense matches": generate_genome(44, 500),
    }

    workspace = GPUAsyncWorkspace(
        len(GUIDE),
        GENOME_LENGTH
    )

    print("\nGPU ASYNC WORKSPACE WORKLOAD BENCHMARK")
    print("=" * 75)
    print(f"Genome length: {GENOME_LENGTH:,}")
    print(f"Guide length: {len(GUIDE)}")
    print(f"Timing runs: {RUNS}")

    try:
        for workload_name, genome in workloads.items():
            print(f"\nWORKLOAD: {workload_name}")
            print("-" * 75)

            for threshold in THRESHOLDS:
                expected = find_matches_with_mismatches(
                    GUIDE,
                    genome,
                    threshold
                )

                fresh_results, fresh_time = measure(
                    lambda: gpu_alignment_async(
                        GUIDE,
                        genome,
                        threshold
                    )
                )

                reused_results, reused_time = measure(
                    lambda: gpu_alignment_async(
                        GUIDE,
                        genome,
                        threshold,
                        workspace
                    )
                )

                verify_results(
                    fresh_results,
                    expected,
                    f"{workload_name}, threshold {threshold}, fresh"
                )

                verify_results(
                    reused_results,
                    expected,
                    f"{workload_name}, threshold {threshold}, reused"
                )

                verify_results(
                    reused_results,
                    fresh_results,
                    f"{workload_name}, threshold {threshold}, GPU comparison"
                )

                speedup = (
                    fresh_time / reused_time
                    if reused_time > 0 else 0
                )

                print(f"\nMismatch threshold: {threshold}")
                print(f"Matches: {len(expected):,}")
                print(f"Fresh workspace: {fresh_time:.6f}s")
                print(f"Reused workspace: {reused_time:.6f}s")
                print(f"Fresh/reused ratio: {speedup:.2f}x")
                print("CPU/GPU correctness: PASSED")

        # Verify that lowercase sequences work with the same workspace.
        lowercase_guide = GUIDE.lower()
        lowercase_genome = workloads["Sparse matches"].lower()

        expected = find_matches_with_mismatches(
            lowercase_guide,
            lowercase_genome,
            2
        )

        actual = workspace.align(
            lowercase_guide,
            lowercase_genome,
            2
        )

        verify_results(
            actual,
            expected,
            "Lowercase sequence handling"
        )

        print("\nLowercase input verification: PASSED")
        print("\nALL WORKLOADS COMPLETED SUCCESSFULLY")

    finally:
        workspace.stream.synchronize()
        del workspace


if __name__ == "__main__":
    main()
