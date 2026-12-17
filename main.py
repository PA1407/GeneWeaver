"""
GeneWeaver Main Entry Point
"""

import argparse
from contextlib import ExitStack
from time import perf_counter

from numba import cuda
from distributed import Client, LocalCluster

from src.parser.genomic_parser import parse_fasta
from src.alignment.cpu_baseline import find_matches_with_mismatches
from src.alignment.gpu_shared_memory import gpu_alignment_shared
from src.scheduler.distributed import distributed_alignment
from src.scheduler.gpu_distributed import gpu_distributed_alignment
from src.scoring.pam_scoring import check_candidate_pam
from src.scoring.mutation_scoring import rank_candidates
from src.dashboard.app import run_dashboard


def run_pipeline(
    fasta_path,
    target_sequence,
    max_mismatches=2,
    chunk_size=100_000,
    mode="auto",
    launch_tui=True,
):
    target_sequence = target_sequence.strip().upper()

    print("\n========== GENEWEAVER ==========")
    print("Starting genomic analysis...\n")

    print("[1/4] Parsing FASTA file...")
    records = parse_fasta(fasta_path)
    print(f"Parsed {len(records)} genomic records.")

    cuda_ok = False
    try:
        cuda_ok = cuda.is_available()
    except Exception:
        cuda_ok = False

    use_gpu = mode in ("auto", "gpu", "shared") and cuda_ok

    if use_gpu and mode == "shared":
        backend_name = "CUDA Shared Memory GPU"
    elif use_gpu:
        backend_name = "CUDA GPU + Dask Distributed"
    elif mode == "cpu":
        backend_name = "Pure Python CPU Baseline"
    else:
        backend_name = "CPU + Dask Distributed (GPU Fallback)"

    print(f"\n[2/4] Running CRISPR off-target alignment ({backend_name})...")

    t0 = perf_counter()
    candidates = []

    # Reuse one GPU+Dask cluster across all FASTA records.
    with ExitStack() as stack:
        gpu_client = None

        if use_gpu and mode != "shared" and records:
            cluster = stack.enter_context(
                LocalCluster(
                    n_workers=1,
                    threads_per_worker=1,
                    processes=False,
                    dashboard_address=None,
                )
            )
            gpu_client = stack.enter_context(Client(cluster))

        for record in records:
            seq = record["sequence"]
            rec_id = record["record_id"]

            if use_gpu and mode == "shared":
                matches = gpu_alignment_shared(
                    target_sequence,
                    seq,
                    max_mismatches=max_mismatches,
                )
            elif use_gpu:
                matches = gpu_distributed_alignment(
                    target_sequence,
                    seq,
                    chunk_size=chunk_size,
                    max_mismatches=max_mismatches,
                    client=gpu_client,
                )
            elif mode == "cpu":
                matches = find_matches_with_mismatches(
                    target_sequence,
                    seq,
                    max_mismatches=max_mismatches,
                )
            else:
                matches = distributed_alignment(
                    target_sequence,
                    seq,
                    chunk_size=chunk_size,
                    max_mismatches=max_mismatches,
                )

            for match in matches:
                start = match["position"]
                end = start + len(target_sequence)
                pam_info = check_candidate_pam(seq, start, end)

                candidates.append({
                    "candidate_id": f"{rec_id}_{start}_{end}",
                    "record_id": rec_id,
                    "sequence": match["sequence"],
                    "start": start,
                    "end": end,
                    "pam_sequence": pam_info["pam_sequence"],
                    "pam_present": pam_info["pam_present"],
                })

    elapsed = perf_counter() - t0
    print(f"[3/4] Found {len(candidates)} candidates in {elapsed:.4f}s.")

    if not candidates:
        print("No matching CRISPR candidates found within the mismatch threshold.")
        return []

    print("\n[4/4] Scoring and ranking candidates...")
    ranked_candidates = rank_candidates(target_sequence, candidates)
    print(f"Ranked {len(ranked_candidates)} candidates.")

    if launch_tui:
        run_dashboard(
            target_sequence,
            ranked_candidates,
            backend_name=backend_name,
            elapsed_sec=elapsed,
        )
    else:
        for candidate in ranked_candidates[:20]:
            print(
                f"  #{candidate['rank']:<3} "
                f"{candidate['candidate_id']:<20} | "
                f"{candidate['sequence']} | "
                f"MM={candidate['mismatch_count']} | "
                f"Match={candidate['match_percentage']}% | "
                f"PAM={candidate.get('pam_sequence')} "
                f"({candidate.get('pam_present')})"
            )

    return ranked_candidates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GeneWeaver: GPU-Accelerated CRISPR Alignment Engine"
    )
    parser.add_argument("--fasta", default="data/input/sample_genome.fasta")
    parser.add_argument("--target", default="ATGCGT")
    parser.add_argument("--max-mismatches", type=int, default=2)
    parser.add_argument("--chunk-size", type=int, default=100_000)
    parser.add_argument(
        "--mode",
        choices=["auto", "gpu", "shared", "dask-cpu", "cpu"],
        default="auto",
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Print results instead of launching TUI",
    )

    args = parser.parse_args()

    run_pipeline(
        fasta_path=args.fasta,
        target_sequence=args.target,
        max_mismatches=args.max_mismatches,
        chunk_size=args.chunk_size,
        mode=args.mode,
        launch_tui=not args.no_tui,
    )
