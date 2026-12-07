import unittest
from retrieval_eval import BM25, compute_metrics, rrf_fuse, tokenize


class RetrievalMetricTests(unittest.TestCase):
    def test_rank_one_hit(self):
        r5, mrr = compute_metrics(["A", "B", "C"], {"A"}, k_recall=5, k_mrr=10)
        self.assertEqual(r5, 1.0)
        self.assertEqual(mrr, 1.0)

    def test_rank_three_hit(self):
        r5, mrr = compute_metrics(["X", "Y", "A", "Z"], {"A"}, k_recall=5, k_mrr=10)
        self.assertEqual(r5, 1.0)
        self.assertAlmostEqual(mrr, 1.0 / 3.0)

    def test_miss_in_top_ten(self):
        ranked = [f"D{i}" for i in range(10)]
        r5, mrr = compute_metrics(ranked, {"A"}, k_recall=5, k_mrr=10)
        self.assertEqual(r5, 0.0)
        self.assertEqual(mrr, 0.0)

    def test_multiple_relevant_partial_recall_and_late_hit(self):
        ranked = ["A", "X", "Y", "Z", "W", "U", "B"]
        r5, mrr = compute_metrics(ranked, {"A", "B"}, k_recall=5, k_mrr=10)
        self.assertEqual(r5, 0.5)
        self.assertEqual(mrr, 1.0)

    def test_duplicate_retrieved_ids_do_not_inflate_recall(self):
        ranked = ["A", "A", "A", "A", "A", "B"]
        r5, mrr = compute_metrics(ranked, {"A", "B"}, k_recall=5, k_mrr=10)
        self.assertEqual(r5, 0.5)
        self.assertEqual(mrr, 1.0)

    def test_empty_relevant_set(self):
        r5, mrr = compute_metrics(["A", "B"], set(), k_recall=5, k_mrr=10)
        self.assertEqual((r5, mrr), (0.0, 0.0))

    def test_tokenizer_handles_symbols_and_slashes(self):
        self.assertEqual(
            tokenize("Experience with C++, C#, and sed/awk."),
            ["experience", "with", "c++", "c#", "and", "sed", "awk"],
        )

    def test_bm25_ranks_exact_match_first(self):
        bm = BM25(
            ["C1", "C2", "C3"],
            ["Experience with HSPICE simulator", "Cloud sales consulting", "General software testing"],
        )
        self.assertEqual(bm.search("HSPICE simulator", top_k=2)[0], "C1")

    def test_rrf_boosts_consensus_item(self):
        fused = rrf_fuse([["A", "B", "C"], ["B", "A", "D"]], k=60, top_k=3)
        self.assertEqual(set(fused[:2]), {"A", "B"})


if __name__ == "__main__":
    unittest.main()
