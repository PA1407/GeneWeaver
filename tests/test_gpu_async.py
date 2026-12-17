from concurrent.futures import ThreadPoolExecutor
import unittest

from src.alignment.cpu_baseline import find_matches_with_mismatches
from src.alignment.gpu_engine import gpu_alignment
from src.alignment.gpu_async import GPUAsyncWorkspace, gpu_alignment_async


class TestGPUAsync(unittest.TestCase):

    def test_async_matches_original_gpu(self):
        guide = "ATGC"
        genome = "GGATGCTTATGC"

        original = gpu_alignment(guide, genome, 1)
        asynchronous = gpu_alignment_async(guide, genome, 1)

        self.assertEqual(original, asynchronous)

    def test_async_exact_matches(self):
        results = gpu_alignment_async("ATGC", "GGATGCTTATGC", 0)

        self.assertEqual(
            [item["position"] for item in results],
            [2, 8]
        )

    def test_async_mismatch_detection(self):
        results = gpu_alignment_async("ATGC", "ATGT", 1)

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["mismatches"], 1)

    def test_async_no_matches(self):
        results = gpu_alignment_async("AAAA", "CCCC", 0)

        self.assertEqual(results, [])

    def test_empty_guide_raises_error(self):
        with self.assertRaises(ValueError):
            gpu_alignment_async("", "ATGC", 1)

    def test_negative_mismatch_threshold_raises_error(self):
        with self.assertRaises(ValueError):
            gpu_alignment_async("ATGC", "ATGC", -1)

    def test_invalid_dna_raises_error(self):
        with self.assertRaises(ValueError):
            gpu_alignment_async("ATGX", "ATGC", 1)

    def test_guide_longer_than_genome(self):
        results = gpu_alignment_async("ATGCTT", "ATGC", 2)

        self.assertEqual(results, [])
        
    
    def test_reusable_workspace_matches_original(self):
        from src.alignment.gpu_async import GPUAsyncWorkspace

        guide = "ATGC"
        genome = "GGATGCTTATGC"

        workspace = GPUAsyncWorkspace(
            len(guide),
            len(genome)
        )

        original = gpu_alignment(guide, genome, 1)

        first = gpu_alignment_async(
            guide, genome, 1, workspace
        )

        second = gpu_alignment_async(
            guide, genome, 1, workspace
        )

        self.assertEqual(original, first)
        self.assertEqual(first, second)

    def test_workspace_rejects_wrong_guide_length(self):
        from src.alignment.gpu_async import GPUAsyncWorkspace

        workspace = GPUAsyncWorkspace(4, 12)

        with self.assertRaises(ValueError):
            workspace.align("ATG", "GGATGCTTATGC", 1)

    def test_workspace_rejects_wrong_genome_length(self):
        from src.alignment.gpu_async import GPUAsyncWorkspace

        workspace = GPUAsyncWorkspace(4, 12)

        with self.assertRaises(ValueError):
            workspace.align("ATGC", "GGATGCT", 1)

    def test_workspace_rejects_zero_guide_length(self):
        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(0, 12)

    def test_workspace_rejects_zero_genome_length(self):
        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(4, 0)

    def test_workspace_rejects_negative_lengths(self):
        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(-1, 12)

        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(4, -12)

    def test_workspace_rejects_guide_longer_than_genome(self):
        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(12, 4)

    def test_workspace_rejects_non_integer_lengths(self):
        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(4.5, 12)

        with self.assertRaises(ValueError):
            GPUAsyncWorkspace(4, 12.5)

    def test_shared_workspace_is_thread_safe(self):
        guide = "ATGC"

        genome_one = "GGATGCTTATGC"
        genome_two = "CCCCATGCAAAA"

        workspace = GPUAsyncWorkspace(
            len(guide),
            len(genome_one)
        )

        expected_one = gpu_alignment(
            guide, genome_one, 1
        )

        expected_two = gpu_alignment(
            guide, genome_two, 1
        )

        with ThreadPoolExecutor(max_workers=2) as executor:
            future_one = executor.submit(
                workspace.align, guide, genome_one, 1
            )

            future_two = executor.submit(
                workspace.align, guide, genome_two, 1
            )

            result_one = future_one.result()
            result_two = future_two.result()

        self.assertEqual(result_one, expected_one)
        self.assertEqual(result_two, expected_two)



    def test_workspace_normalizes_lowercase_results(self):
        guide = "atgc"
        genome = "ggatgcttatgc"

        workspace = GPUAsyncWorkspace(
            len(guide),
            len(genome)
        )

        expected = find_matches_with_mismatches(
            guide, genome, 0
        )

        actual = workspace.align(
            guide, genome, 0
        )

        self.assertEqual(actual, expected)
        self.assertEqual(
            [item["sequence"] for item in actual],
            ["ATGC", "ATGC"]
        )



if __name__ == "__main__":
    unittest.main()
