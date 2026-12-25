"""
Controlled, reproducible rank-based evaluation & ablation suite (A/B/C/D)
for the Local RAG Information Retrieval System.

Isolates retrieval evaluation from LLM generation, uses independently verified
chunk-level qrels (eval_qrels_100.json), checkpoints incrementally, and records
hardware/model/dataset metadata and peak RSS memory.
"""

import os
import sys
import csv
import json
import time
import math
import hashlib
import argparse
import platform
import psutil
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)
if os.path.join(BACKEND_DIR, "backend") not in sys.path:
    sys.path.insert(0, os.path.join(BACKEND_DIR, "backend"))

import retriever
sys.modules["backend.retriever"] = retriever
import chatbot
from backend import llm as llm_module


def sha256_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def verify_and_align_components():
    """Verify no silent fallbacks are active and align FAISS index if desynchronized from meta.json."""
    from rank_bm25 import BM25Okapi
    import faiss
    assert isinstance(retriever.bm25, BM25Okapi), (
        f"SILENT FALLBACK DETECTED: bm25 is {type(retriever.bm25).__name__}, expected BM25Okapi"
    )
    assert retriever.reranker is not None, (
        "SILENT FALLBACK DETECTED: Cross-Encoder reranker is None"
    )

    audit_note = "synchronized"
    if retriever.index.ntotal != len(retriever.metadata):
        orig_n = retriever.index.ntotal
        meta_n = len(retriever.metadata)
        audit_note = f"DISCREPANCY_DETECTED: disk faiss.index={orig_n} vs meta.json={meta_n}; aligned in-memory for controlled A/B/C/D"
        print(f"[AUDIT] {audit_note}")
        aligned_path = os.path.join(BACKEND_DIR, "eval_aligned_1728.faiss")
        if os.path.exists(aligned_path):
            retriever.index = faiss.read_index(aligned_path)
        else:
            print(f"[ALIGN] Encoding {meta_n - orig_n} missing chunks ({orig_n}..{meta_n-1}) to synchronize corpus...")
            missing_texts = [m.get("text", "") for m in retriever.metadata[orig_n:]]
            missing_embs = retriever.model.encode(missing_texts, show_progress_bar=False, normalize_embeddings=False)
            existing_vecs = retriever.index.reconstruct_n(0, orig_n)
            all_vecs = np.vstack([existing_vecs, np.array(missing_embs, dtype="float32")])
            new_idx = faiss.IndexFlatL2(all_vecs.shape[1])
            new_idx.add(all_vecs)
            faiss.write_index(new_idx, aligned_path)
            retriever.index = new_idx
        assert retriever.index.ntotal == len(retriever.metadata)
    return audit_note


def run_retrieval_mode(query: str, mode: str, k: int = 5):
    """
    Execute one of four controlled retrieval modes over identical corpus/models:
      A_dense_baseline   : Original Dense FAISS (all-MiniLM-L6-v2, TOP_K=80, L2 sim + URL/intent boosts)
      B_bm25_only        : Sparse Lexical BM25Okapi (TOP_K=60 + URL/intent boosts)
      C_hybrid_rrf       : Dense + BM25 + Reciprocal Rank Fusion (k_rrf=60) + URL/intent boosts
      D_hybrid_rerank    : Hybrid + RRF + Cross-Encoder (ms-marco-MiniLM-L-6-v2)
    """
    intent, boost_terms = retriever.detect_intent(query)

    if mode == "A_dense_baseline":
        # Replicate original baseline query expansion & scoring from commit 69a7d92
        expanded = query if (intent == "general" or not boost_terms) else f"{query} {' '.join(boost_terms[:2])}"
        q_emb = retriever.model.encode([expanded], normalize_embeddings=False)
        D, I = retriever.index.search(np.array(q_emb, dtype="float32"), 80)
        scored = []
        for dist, idx in zip(D[0], I[0]):
            if idx == -1:
                continue
            idx = int(idx)
            item = retriever.metadata[idx]
            text = item.get("text", "")
            source = item.get("source", "unknown") or "unknown"
            score = retriever.l2_to_similarity(dist)
            score = retriever.apply_url_boost(source, intent, score)
            score = retriever.apply_intent_boost(text, source, intent, score, query)
            if len(text.split()) < 20:
                score -= 0.10
            scored.append({"idx": idx, "source": source, "score": round(score, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        filtered = [r for r in scored if r["score"] >= 0.10] or scored[:k]

    elif mode == "B_bm25_only":
        tokens = retriever.bm25_tokenize(query)
        if not tokens:
            return []
        bm25_scores = retriever.bm25.get_scores(tokens)
        top_idx = np.argsort(bm25_scores)[::-1][:60]
        scored = []
        max_bm = float(bm25_scores[top_idx[0]]) if len(top_idx) > 0 and bm25_scores[top_idx[0]] > 0 else 1.0
        for idx in top_idx:
            idx = int(idx)
            if bm25_scores[idx] <= 0:
                continue
            item = retriever.metadata[idx]
            text = item.get("text", "")
            source = item.get("source", "unknown") or "unknown"
            score = float(bm25_scores[idx]) / max_bm
            score = retriever.apply_url_boost(source, intent, score)
            score = retriever.apply_intent_boost(text, source, intent, score, query)
            if len(text.split()) < 20:
                score -= 0.10
            scored.append({"idx": idx, "source": source, "score": round(score, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)
        filtered = [r for r in scored if r["score"] >= retriever.MIN_SCORE] or scored[:k]

    elif mode in ("C_hybrid_rrf", "D_hybrid_rerank"):
        expanded = retriever.expand_query(query, intent, boost_terms)
        q_emb = retriever.model.encode([expanded], normalize_embeddings=False)
        D, I = retriever.index.search(np.array(q_emb, dtype="float32"), retriever.TOP_K_CANDIDATES)
        dense_candidates = [int(idx) for idx in I[0] if idx != -1]

        tokens = retriever.bm25_tokenize(query)
        if tokens:
            bm25_scores = retriever.bm25.get_scores(tokens)
            top_bm = np.argsort(bm25_scores)[::-1][:retriever.TOP_K_CANDIDATES]
            sparse_candidates = [int(idx) for idx in top_bm if bm25_scores[idx] > 0]
        else:
            sparse_candidates = []

        fused = retriever.reciprocal_rank_fusion(dense_candidates, sparse_candidates, k_rrf=60)
        if not fused:
            return []

        scored = []
        for idx, rrf_score in fused.items():
            item = retriever.metadata[idx]
            text = item.get("text", "")
            source = item.get("source", "unknown") or "unknown"
            score = float(rrf_score) * 15.0
            score = retriever.apply_url_boost(source, intent, score)
            score = retriever.apply_intent_boost(text, source, intent, score, query)
            if len(text.split()) < 20:
                score -= 0.10
            scored.append({"idx": idx, "text": text, "source": source, "score": round(score, 4)})
        scored.sort(key=lambda x: x["score"], reverse=True)

        if mode == "D_hybrid_rerank":
            top_pool = scored[:15]
            pairs = [[query, doc["text"][:500]] for doc in top_pool]
            ce_scores = retriever.reranker.predict(pairs)
            for i, doc in enumerate(top_pool):
                doc["score"] = round(doc["score"] + (float(ce_scores[i]) * 0.5), 4)
            top_pool.sort(key=lambda x: x["score"], reverse=True)
            scored = top_pool + scored[15:]

        filtered = [r for r in scored if r["score"] >= retriever.MIN_SCORE] or scored[:k]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Source deduplication matching retriever.search
    max_per_source = 1 if intent == "principal" else 2
    seen = {}
    dedup = []
    for r in filtered:
        src = r["source"]
        c = seen.get(src, 0)
        if c < max_per_source:
            dedup.append(r)
            seen[src] = c + 1
    return dedup[:k]


def compute_rank_metrics(retrieved_ids: list, relevant_set: set, k: int = 5) -> dict:
    """Compute genuine rank-based IR metrics from chunk IDs."""
    hits = [1 if cid in relevant_set else 0 for cid in retrieved_ids[:k]]
    hit_1 = 1 if any(hits[:1]) else 0
    hit_3 = 1 if any(hits[:3]) else 0
    hit_5 = 1 if any(hits[:5]) else 0

    mrr_5 = 0.0
    for rank, h in enumerate(hits, start=1):
        if h == 1:
            mrr_5 = 1.0 / rank
            break

    num_rel_ret = sum(hits)
    precision_5 = num_rel_ret / float(k)
    recall_5 = num_rel_ret / float(len(relevant_set)) if relevant_set else 0.0

    dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(hits, start=1))
    ideal_len = min(k, len(relevant_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
    ndcg_5 = (dcg / idcg) if idcg > 0 else 0.0

    return {
        "hit_1": hit_1,
        "hit_3": hit_3,
        "hit_5": hit_5,
        "mrr_5": round(mrr_5, 4),
        "precision_5": round(precision_5, 4),
        "recall_5": round(recall_5, 4),
        "ndcg_5": round(ndcg_5, 4),
    }


def evaluate_guardrails(dataset_path: str) -> dict:
    """Evaluate deterministic static/catalog/guardrail layers (no LLM required)."""
    with open(dataset_path, "r", encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    off_topic = [q for q in queries if q["category"] == "off_topic" or q.get("ground_truth") == "REJECTED"]
    off_correct = 0
    for q in off_topic:
        allowed, _ = chatbot.is_mac_related(q["query"])
        if not allowed:
            off_correct += 1

    not_offered = [q for q in queries if q["category"] == "course_specific" and q.get("ground_truth") == "No data found"]
    not_off_correct = sum(1 for q in not_offered if llm_module.is_not_offered_query(q["query"]))

    static_hits = 0
    catalog_hits = 0
    answerable = [q for q in queries if q["category"] not in ("off_topic",) and q.get("ground_truth") not in ("REJECTED", "No data found", "No data found on official website")]
    for q in answerable:
        if chatbot.check_static_response(q["query"]):
            static_hits += 1
        elif chatbot.check_course_query(q["query"]):
            catalog_hits += 1

    return {
        "off_topic_total": len(off_topic),
        "off_topic_rejected": off_correct,
        "off_topic_accuracy": round(off_correct / len(off_topic), 4) if off_topic else None,
        "not_offered_total": len(not_offered),
        "not_offered_abstained": not_off_correct,
        "not_offered_accuracy": round(not_off_correct / len(not_offered), 4) if not_offered else None,
        "answerable_total": len(answerable),
        "static_layer_handled": static_hits,
        "catalog_layer_handled": catalog_hits,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrels", default="eval_qrels_100.json")
    parser.add_argument("--dataset", default="eval_dataset_100.json")
    parser.add_argument("--limit", type=int, default=0, help="Smoke test limit (0 = all)")
    parser.add_argument("--out-prefix", default="benchmark_100")
    args = parser.parse_args()

    audit_note = verify_and_align_components()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    qrels_path = os.path.join(BACKEND_DIR, args.qrels)
    dataset_path = os.path.join(BACKEND_DIR, args.dataset)
    with open(qrels_path, "r", encoding="utf-8") as f:
        qrels_doc = json.load(f)

    qrels = qrels_doc["qrels"]
    qids = list(qrels.keys())
    if args.limit > 0:
        qids = qids[:args.limit]

    modes = ["A_dense_baseline", "B_bm25_only", "C_hybrid_rrf", "D_hybrid_rerank"]
    checkpoint_path = os.path.join(BACKEND_DIR, f"{args.out_prefix}_checkpoint.json")
    all_rows = []
    completed = set()
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            all_rows = json.load(f)
            completed = {(r["mode"], r["qid"]) for r in all_rows}
        print(f"[RESUME] Loaded {len(all_rows)} rows from {checkpoint_path}")

    summary = {}
    for mode in modes:
        mode_t0 = time.perf_counter()
        latencies = []
        mode_metrics = []
        for idx_q, qid in enumerate(qids, start=1):
            item = qrels[qid]
            if (mode, qid) in completed:
                existing = next(r for r in all_rows if r["mode"] == mode and r["qid"] == qid)
                latencies.append(existing["latency_ms"])
                mode_metrics.append(existing)
                continue

            t0 = time.perf_counter()
            results = run_retrieval_mode(item["query"], mode=mode, k=5)
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(lat_ms)

            rss_mb = proc.memory_info().rss / (1024 * 1024)
            if rss_mb > peak_rss_mb:
                peak_rss_mb = rss_mb

            ret_ids = [r["idx"] for r in results]
            m = compute_rank_metrics(ret_ids, set(item["relevant_chunk_ids"]), k=5)
            row = {
                "mode": mode,
                "qid": qid,
                "category": item["category"],
                "query": item["query"],
                "num_relevant": item["num_relevant"],
                "retrieved_ids": ret_ids,
                "top_score": results[0]["score"] if results else 0.0,
                "latency_ms": lat_ms,
                **m,
            }
            all_rows.append(row)
            mode_metrics.append(row)
            completed.add((mode, qid))

            if idx_q % 10 == 0 or idx_q == len(qids):
                with open(checkpoint_path, "w", encoding="utf-8") as f:
                    json.dump(all_rows, f, indent=2)

        total_sec = time.perf_counter() - mode_t0
        n = len(mode_metrics)
        summary[mode] = {
            "queries": n,
            "hit_at_1": round(float(np.mean([r["hit_1"] for r in mode_metrics])), 4),
            "hit_at_3": round(float(np.mean([r["hit_3"] for r in mode_metrics])), 4),
            "hit_at_5": round(float(np.mean([r["hit_5"] for r in mode_metrics])), 4),
            "mrr_at_5": round(float(np.mean([r["mrr_5"] for r in mode_metrics])), 4),
            "precision_at_5": round(float(np.mean([r["precision_5"] for r in mode_metrics])), 4),
            "recall_at_5": round(float(np.mean([r["recall_5"] for r in mode_metrics])), 4),
            "ndcg_at_5": round(float(np.mean([r["ndcg_5"] for r in mode_metrics])), 4),
            "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
            "latency_p90_ms": round(float(np.percentile(latencies, 90)), 2),
            "latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
            "latency_mean_ms": round(float(np.mean(latencies)), 2),
            "throughput_qps": round(n / max(sum(latencies) / 1000.0, 1e-6), 2),
        }
        print(f"[{mode}] n={n} | Hit@1={summary[mode]['hit_at_1']:.4f} | Hit@5={summary[mode]['hit_at_5']:.4f} | MRR@5={summary[mode]['mrr_at_5']:.4f} | nDCG@5={summary[mode]['ndcg_at_5']:.4f} | P50={summary[mode]['latency_p50_ms']}ms")

    guardrails = evaluate_guardrails(dataset_path)

    # Save CSV
    csv_path = os.path.join(BACKEND_DIR, f"{args.out_prefix}_per_query.csv")
    fieldnames = ["mode", "qid", "category", "query", "num_relevant", "retrieved_ids", "top_score", "latency_ms", "hit_1", "hit_3", "hit_5", "mrr_5", "precision_5", "recall_5", "ndcg_5"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in all_rows:
            r_copy = dict(r)
            r_copy["retrieved_ids"] = ";".join(str(x) for x in r["retrieved_ids"])
            w.writerow(r_copy)

    # Save final JSON
    final_out = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "cpu": platform.processor(),
            "corpus_chunks": len(retriever.metadata),
            "index_audit_note": audit_note,
            "dataset_sha256": sha256_short(dataset_path),
            "qrels_sha256": sha256_short(qrels_path),
            "meta_sha256": sha256_short(os.path.join(BACKEND_DIR, "data", "meta.json")),
            "faiss_sha256": sha256_short(os.path.join(BACKEND_DIR, "data", "faiss.index")),
            "excluded_no_corpus_evidence": len(qrels_doc.get("excluded_no_corpus_evidence", [])),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "llm_generation_status": "BLOCKED_OFFLINE (No local LM Studio / Ollama running on 1234/11434)",
        },
        "summary": summary,
        "guardrails": guardrails,
    }
    json_path = os.path.join(BACKEND_DIR, f"{args.out_prefix}_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_out, f, indent=2)

    print(f"\nSaved: {json_path} and {csv_path} | Peak RSS: {round(peak_rss_mb, 1)} MB")


if __name__ == "__main__":
    main()
