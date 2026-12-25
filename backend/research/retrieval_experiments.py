"""
Controlled retrieval configurations A–E for local CPU and Google Colab GPU:
  A: FAISS dense retrieval
  B: BM25 lexical retrieval
  C: Hybrid BM25 + FAISS + RRF
  D: Hybrid + Cross-Encoder reranking
  E: Query-Adaptive Selective Reranking (reranks non-listing queries; skips Cross-Encoder on listing tables)
"""

import re
import math
import numpy as np

LISTING_TRIGGERS = (
    "list ", "all ", "how many", "what are ", "which departments",
    "which courses", "faculty of", "teachers in", "professors in",
)


def bm25_tokenize(text: str) -> list:
    return [w for w in re.findall(r"\b\w+\b", text.lower()) if len(w) > 1]


def is_listing_like(query: str) -> bool:
    ql = query.lower()
    return any(t in ql for t in LISTING_TRIGGERS)


def rrf_fuse(dense_ranks: list, sparse_ranks: list, k_rrf: int = 60) -> dict:
    scores = {}
    for rank, idx in enumerate(dense_ranks):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
    for rank, idx in enumerate(sparse_ranks):
        scores[idx] = scores.get(idx, 0.0) + 1.0 / (k_rrf + rank + 1)
    return scores


class RetrievalBenchEngine:
    def __init__(self, metadata, faiss_index, dense_model, bm25, reranker=None, rerank_pool=15, top_k_candidates=60):
        self.metadata = metadata
        self.index = faiss_index
        self.model = dense_model
        self.bm25 = bm25
        self.reranker = reranker
        self.rerank_pool = rerank_pool
        self.top_k_candidates = top_k_candidates

    def retrieve(self, query: str, mode: str, k: int = 10) -> list:
        """Return top-k chunk indices for mode in {A_dense, B_bm25, C_hybrid_rrf, D_hybrid_rerank, E_query_adaptive}."""
        if mode == "A_dense":
            q_emb = self.model.encode([query], normalize_embeddings=False, show_progress_bar=False)
            _, I = self.index.search(np.array(q_emb, dtype="float32"), self.top_k_candidates)
            return [int(i) for i in I[0] if i != -1][:k]

        if mode == "B_bm25":
            toks = bm25_tokenize(query)
            if not toks:
                return []
            scores = self.bm25.get_scores(toks)
            top_idx = np.argsort(scores)[::-1][:k]
            return [int(i) for i in top_idx if scores[i] > 0]

        # Hybrid candidates for C, D, E
        q_emb = self.model.encode([query], normalize_embeddings=False, show_progress_bar=False)
        _, I = self.index.search(np.array(q_emb, dtype="float32"), self.top_k_candidates)
        dense_cands = [int(i) for i in I[0] if i != -1]

        toks = bm25_tokenize(query)
        if toks:
            b_scores = self.bm25.get_scores(toks)
            top_b = np.argsort(b_scores)[::-1][:self.top_k_candidates]
            sparse_cands = [int(i) for i in top_b if b_scores[i] > 0]
        else:
            sparse_cands = []

        fused = rrf_fuse(dense_cands, sparse_cands, k_rrf=60)
        ranked = [idx for idx, _ in sorted(fused.items(), key=lambda x: x[1], reverse=True)]

        if mode == "C_hybrid_rrf":
            return ranked[:k]

        use_rerank = (mode == "D_hybrid_rerank") or (mode == "E_query_adaptive" and not is_listing_like(query))
        if use_rerank and self.reranker is not None and ranked:
            pool = ranked[:self.rerank_pool]
            pairs = [[query, self.metadata[idx].get("text", "")[:500]] for idx in pool]
            ce_scores = self.reranker.predict(pairs, show_progress_bar=False)
            reranked_pool = [idx for idx, _ in sorted(zip(pool, ce_scores), key=lambda x: float(x[1]), reverse=True)]
            return (reranked_pool + ranked[self.rerank_pool:])[:k]

        return ranked[:k]
