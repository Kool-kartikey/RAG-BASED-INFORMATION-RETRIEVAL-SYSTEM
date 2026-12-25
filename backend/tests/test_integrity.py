"""Automated index integrity, single-init, and regression tests."""

import os
import sys
import json
import unittest
import numpy as np
import faiss

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)


class TestIndexAndPipelineIntegrity(unittest.TestCase):
    def test_faiss_and_meta_synchronized(self):
        idx_path = os.path.join(BACKEND_DIR, "data", "faiss.index")
        meta_path = os.path.join(BACKEND_DIR, "data", "meta.json")
        index = faiss.read_index(idx_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(index.ntotal, len(meta))
        self.assertEqual(index.d, 384)
        sample_vecs = index.reconstruct_n(0, min(50, index.ntotal))
        self.assertFalse(np.isnan(sample_vecs).any())
        self.assertFalse(np.isinf(sample_vecs).any())

    def test_single_retriever_initialization_and_active_engines(self):
        import chatbot
        import backend.retriever as br
        import retriever as r
        self.assertIs(br, r)
        from rank_bm25 import BM25Okapi
        self.assertIsInstance(br.bm25, BM25Okapi)
        self.assertIsNotNone(br.reranker)

    def test_deterministic_guardrails_and_disambiguation(self):
        import chatbot
        self.assertIn("Namaste", chatbot.get_answer("hello"))
        self.assertIn("A+", chatbot.get_answer("What is the NAAC grade of DU?"))
        self.assertIn("Grade A", chatbot.get_answer("What is the NAAC grade of MAC?"))
        self.assertIn("Business Economics", chatbot.get_answer("What is BBE course?"))
        allowed, _ = chatbot.is_mac_related("What is the weather in Delhi today?")
        self.assertFalse(allowed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
