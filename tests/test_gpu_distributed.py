import unittest
from types import SimpleNamespace
from unittest.mock import patch

from distributed import Client, LocalCluster

from src.alignment.cpu_baseline import find_matches_with_mismatches
from src.scheduler.gpu_distributed import (
    gpu_distributed_alignment,
    get_device_guide,
    _WORKER_CACHE_KEY
)

def inspect_worker_cache(guide_sequence):
    """Return cache and guide identities from the executing worker."""

    from distributed import get_worker

    worker = get_worker()

    guide = get_device_guide(
        guide_sequence,
        worker
    )

    cache = worker.extensions[_WORKER_CACHE_KEY]

    return {
        "worker": worker.address,
        "cache_id": id(cache),
        "guide_id": id(guide)
    }

class TestGPUDistributedAlignment(unittest.TestCase):

    def test_gpu_distributed_matches_cpu(self):
        guide = "ATGC"
        genome = "GGATGCTTATGC"

        expected = find_matches_with_mismatches(
            guide,
            genome,
            0
        )

        actual = gpu_distributed_alignment(
            guide,
            genome,
            chunk_size=5,
            max_mismatches=0,
            num_workers=1
        )

        self.assertEqual(actual, expected)

    def test_match_across_chunk_boundary(self):
        guide = "ATGC"
        genome = "A" * 4 + guide + "C" * 20

        results = gpu_distributed_alignment(
            guide,
            genome,
            chunk_size=6,
            max_mismatches=0,
            num_workers=1
        )

        self.assertEqual(
            [item["position"] for item in results],
            [4]
        )

    def test_no_matches(self):
        results = gpu_distributed_alignment(
            "AAAA",
            "CCCCCCCC",
            max_mismatches=0,
            num_workers=1
        )

        self.assertEqual(results, [])

    def test_empty_guide(self):
        with self.assertRaises(ValueError):
            gpu_distributed_alignment("", "ATGC")

    def test_negative_mismatch_threshold(self):
        with self.assertRaises(ValueError):
            gpu_distributed_alignment(
                "ATGC",
                "ATGC",
                max_mismatches=-1
            )

    def test_invalid_worker_count(self):
        with self.assertRaises(ValueError):
            gpu_distributed_alignment(
                "ATGC",
                "ATGC",
                num_workers=0
            )

    def test_same_worker_reuses_device_guide(self):
        worker = SimpleNamespace(extensions={})

        with patch(
            "src.scheduler.gpu_distributed.cuda.to_device"
        ) as mock_transfer:

            mock_transfer.side_effect = lambda sequence: object()

            first_guide = get_device_guide("ATGC", worker)
            second_guide = get_device_guide("ATGC", worker)

            self.assertIs(first_guide, second_guide)
            self.assertEqual(mock_transfer.call_count, 1)

    def test_different_workers_have_separate_caches(self):
        worker_one = SimpleNamespace(extensions={})
        worker_two = SimpleNamespace(extensions={})

        with patch(
            "src.scheduler.gpu_distributed.cuda.to_device"
        ) as mock_transfer:

            mock_transfer.side_effect = lambda sequence: object()

            first_guide = get_device_guide(
                "ATGC",
                worker_one
            )

            second_guide = get_device_guide(
                "ATGC",
                worker_two
            )

            self.assertIsNot(first_guide, second_guide)

            self.assertIn(
                _WORKER_CACHE_KEY,
                worker_one.extensions
            )

            self.assertIn(
                _WORKER_CACHE_KEY,
                worker_two.extensions
            )

            self.assertEqual(mock_transfer.call_count, 2)

    def test_real_workers_have_separate_caches(self):
         with LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None
        ) as cluster:

            with Client(cluster) as client:
                workers = list(client.scheduler_info()["workers"])

                self.assertEqual(len(workers), 2)

                results = {}

                for worker_address in workers:
                    first = client.submit(
                        inspect_worker_cache,
                        "ATGC",
                        workers=[worker_address],
                        allow_other_workers=False
                    ).result()

                    second = client.submit(
                        inspect_worker_cache,
                        "ATGC",
                        workers=[worker_address],
                        allow_other_workers=False
                    ).result()

                    self.assertEqual(
                        first["cache_id"],
                        second["cache_id"]
                    )

                    self.assertEqual(
                        first["guide_id"],
                        second["guide_id"]
                    )

                    results[worker_address] = first

                worker_results = list(results.values())

                self.assertNotEqual(
                    worker_results[0]["cache_id"],
                    worker_results[1]["cache_id"]
                )

                self.assertNotEqual(
                    worker_results[0]["guide_id"],
                    worker_results[1]["guide_id"]
                )

    def test_real_workers_have_separate_caches(self):
        with LocalCluster(
            n_workers=2,
            threads_per_worker=1,
            processes=False,
            dashboard_address=None
        ) as cluster:

            with Client(cluster) as client:
                workers = list(client.scheduler_info()["workers"])

                self.assertEqual(len(workers), 2)

                results = {}

                for worker_address in workers:
                    first = client.submit(
                        inspect_worker_cache,
                        "ATGC",
                        workers=[worker_address],
                        allow_other_workers=False,
                        pure=False
                    ).result()

                    second = client.submit(
                        inspect_worker_cache,
                        "ATGC",
                        workers=[worker_address],
                        allow_other_workers=False,
                        pure=False
                    ).result()

                    # Verify both tasks ran on the assigned worker.
                    self.assertEqual(first["worker"], worker_address)
                    self.assertEqual(second["worker"], worker_address)

                    # Verify guide and cache reuse on that worker.
                    self.assertEqual(
                        first["cache_id"],
                        second["cache_id"]
                    )

                    self.assertEqual(
                        first["guide_id"],
                        second["guide_id"]
                    )

                    results[worker_address] = first

                worker_results = list(results.values())

                # Verify separate workers have separate caches.
                self.assertNotEqual(
                    worker_results[0]["cache_id"],
                    worker_results[1]["cache_id"]
                )

                self.assertNotEqual(
                    worker_results[0]["guide_id"],
                    worker_results[1]["guide_id"]
                )


if __name__ == "__main__":
    unittest.main()
