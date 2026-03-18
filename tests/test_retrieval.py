"""Tests for retrieval freshness weighting (Step 4)."""
import math
import time
import unittest

from meeting_copilot.retrieval import HybridRetriever


class TestRecencyScoring(unittest.TestCase):
    def test_fresh_transcript_ranks_above_old(self):
        retriever = HybridRetriever()
        now = time.time()
        # Two docs with same text but different timestamps
        retriever.add_document("fresh", "budget approval decision", {"type": "transcript", "ts": now - 10})
        retriever.add_document("old", "budget approval decision", {"type": "transcript", "ts": now - 600})
        results = retriever.query("budget approval", top_k=2, now_ts=now)
        self.assertEqual(results[0].doc_id, "fresh")

    def test_static_doc_gets_zero_recency(self):
        retriever = HybridRetriever()
        now = time.time()
        retriever.add_document("invite", "budget overview", {"type": "invite"})
        # Access internal scores via the private method
        doc = retriever._documents[0]
        score = retriever._recency_score(doc, now)
        self.assertEqual(score, 0.0)

    def test_recency_at_half_life_is_approx_half(self):
        retriever = HybridRetriever()
        now = time.time()
        retriever.add_document("doc", "text", {"type": "transcript", "ts": now - 300})
        doc = retriever._documents[0]
        score = retriever._recency_score(doc, now)
        self.assertAlmostEqual(score, 0.5, delta=0.01)

    def test_backward_compat_no_now_ts(self):
        retriever = HybridRetriever()
        retriever.add_document("doc1", "some text here", {"type": "transcript", "ts": time.time()})
        results = retriever.query("some text")
        self.assertEqual(len(results), 1)

    def test_recency_none_now_ts_returns_zero(self):
        retriever = HybridRetriever()
        retriever.add_document("doc", "text", {"type": "transcript", "ts": time.time()})
        doc = retriever._documents[0]
        score = retriever._recency_score(doc, None)
        self.assertEqual(score, 0.0)


if __name__ == "__main__":
    unittest.main()
