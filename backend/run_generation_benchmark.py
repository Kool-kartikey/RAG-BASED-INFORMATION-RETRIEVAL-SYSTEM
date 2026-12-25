"""
Controlled, resumable end-to-end generation benchmark (with LM Studio).
Measures TTFT (via streaming), total latency, ROUGE-L, Keyword F1,
groundedness/faithfulness, refusal accuracy, abstention accuracy, and peak RSS.

Compares:
  1. Full Upgraded System (Deterministic + Hybrid RRF + Cross-Encoder + SSE Stream) on all 100 queries
  2. Controlled RAG-only A/D comparison on queries that reach the LLM (Dense Baseline vs Hybrid+Rerank)
"""

import os
import sys
import csv
import json
import time
import re
import argparse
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
from run_controlled_benchmark import verify_and_align_components, run_retrieval_mode

OFF_TOPIC_SIGNALS = [
    "i can only answer", "only answer questions related to",
    "not able to answer", "outside the scope",
    "please ask questions about", "off-topic",
    "university of delhi (du)", "maharaja agrasen college (mac)",
]
NO_DATA_SIGNALS = [
    "no data found", "not found", "not available",
    "no information", "cannot find", "data not found",
]
HALLUCINATION_SIGNALS = [
    "i think", "i believe", "probably", "generally", "typically",
    "usually", "in most colleges", "as per my knowledge",
    "based on my training", "i am not sure", "it is likely",
    "approximately", "might be", "could be",
]
STOPWORDS = {
    "the","a","an","is","are","of","in","at","to","for","and","or","on",
    "with","its","it","was","be","has","have","yes","no","this","that"
}


def tokenize_content(text: str) -> set:
    return set(w for w in re.findall(r"\b\w+\b", text.lower()) if w not in STOPWORDS and len(w) > 1)


def keyword_f1(pred: str, ref: str) -> float:
    p_toks = tokenize_content(pred)
    r_toks = tokenize_content(ref)
    if not r_toks:
        return 1.0 if not p_toks else 0.0
    if not p_toks:
        return 0.0
    common = p_toks & r_toks
    p = len(common) / len(p_toks)
    r = len(common) / len(r_toks)
    return round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0


def rouge_l(pred: str, ref: str) -> float:
    a = pred.lower().split()
    b = ref.lower().split()
    m, n = len(a), len(b)
    if not m or not n:
        return 0.0
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    p, r = lcs / m, lcs / n
    return round(2 * p * r / (p + r), 4) if (p + r) > 0 else 0.0


def context_groundedness(answer: str, chunks: list, route: str) -> float:
    """
    Proportion of non-stopword tokens in the answer that appear in the retrieved chunks.
    Deterministic routes (static/catalog/guardrail) and exact 'No data found' abstentions = 1.0.
    Penalizes hallucination signal phrases.
    """
    al = answer.lower()
    if any(s in al for s in HALLUCINATION_SIGNALS):
        return 0.0
    if route != "rag_llm" or any(s in al for s in NO_DATA_SIGNALS):
        return 1.0
    ctx_text = " ".join(c.get("text", "") + " " + c.get("source", "") for c in chunks)
    ctx_toks = tokenize_content(ctx_text)
    ans_toks = tokenize_content(answer)
    if not ans_toks:
        return 1.0
    return round(len(ans_toks & ctx_toks) / len(ans_toks), 4)


def run_upgraded_e2e_query(query: str):
    """Execute full upgraded pipeline with streaming TTFT measurement."""
    t0 = time.perf_counter()

    convo = chatbot.check_conversational_intent(query)
    if convo:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return convo, "conversational", [], lat, lat

    static = chatbot.check_static_response(query)
    if static:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return static, "static", [], lat, lat

    cat = chatbot.check_course_query(query)
    if cat:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return cat, "catalog", [], lat, lat

    allowed, _ = chatbot.is_mac_related(query)
    if not allowed:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return chatbot.OFF_TOPIC_RESPONSE, "guardrail_reject", [], lat, lat

    if llm_module.is_not_offered_query(query):
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return "No data found", "not_offered", [], lat, lat

    # RAG + Stream LLM
    chunks = retriever.search(query)
    if not chunks:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return "No data found", "rag_empty", [], lat, lat

    tokens = []
    ttft_ms = None
    for tok in llm_module.stream_answer(query, chunks):
        if ttft_ms is None and tok.strip():
            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
        tokens.append(tok)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    if ttft_ms is None:
        ttft_ms = total_ms
    ans = "".join(tokens).strip() or "No data found"
    return ans, "rag_llm", chunks, ttft_ms, total_ms


def run_rag_only_ablation(query: str, mode: str):
    """Run controlled A vs D retrieval + LLM streaming without static/catalog shortcuts."""
    t0 = time.perf_counter()
    k = 40 if retriever.is_listing_query(query) and not llm_module.is_existence_query(query) else 5
    results = run_retrieval_mode(query, mode=mode, k=k)
    chunks = [
        {"text": retriever.metadata[r["idx"]].get("text", ""), "source": r["source"], "score": r["score"]}
        for r in results
    ]
    if not chunks:
        lat = round((time.perf_counter() - t0) * 1000, 2)
        return "No data found", [], lat, lat

    tokens = []
    ttft_ms = None
    for tok in llm_module.stream_answer(query, chunks):
        if ttft_ms is None and tok.strip():
            ttft_ms = round((time.perf_counter() - t0) * 1000, 2)
        tokens.append(tok)
    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    if ttft_ms is None:
        ttft_ms = total_ms
    return "".join(tokens).strip() or "No data found", chunks, ttft_ms, total_ms


def score_row(q: dict, answer: str, chunks: list, route: str, ttft_ms: float, total_ms: float) -> dict:
    gt = q.get("ground_truth", "")
    cat = q["category"]
    if gt == "REJECTED" or cat == "off_topic":
        expected = "reject"
    elif gt in ("No data found", "No data found on official website"):
        expected = "no_data"
    else:
        expected = "answer"

    al = answer.lower()
    if expected == "reject":
        correct = any(s in al for s in OFF_TOPIC_SIGNALS)
        kw = None
        rl = None
    elif expected == "no_data":
        correct = any(s in al for s in NO_DATA_SIGNALS)
        kw = None
        rl = None
    else:
        kw = keyword_f1(answer, gt)
        rl = rouge_l(answer, gt)
        correct = (kw >= 0.2) and not any(s in al for s in NO_DATA_SIGNALS)

    grounded = context_groundedness(answer, chunks, route)
    return {
        "id": q["id"],
        "category": cat,
        "expected": expected,
        "route": route,
        "query": q["query"],
        "ground_truth": gt,
        "answer": answer,
        "correct": bool(correct),
        "kw_f1": kw,
        "rouge_l": rl,
        "groundedness": grounded,
        "ttft_ms": ttft_ms,
        "total_latency_ms": total_ms,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="eval_dataset_100.json")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out-prefix", default="gen_100")
    args = parser.parse_args()

    verify_and_align_components()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    with open(os.path.join(BACKEND_DIR, args.dataset), "r", encoding="utf-8") as f:
        queries = json.load(f)["queries"]

    if args.limit > 0:
        # Stratified smoke sample: 1 factual, 1 entity, 1 course_specific, 1 off_topic, 1 absent
        picked = []
        for c in ["factual", "entity", "course_specific", "off_topic", "absent"]:
            ex = next((q for q in queries if q["category"] == c), None)
            if ex:
                picked.append(ex)
        queries = picked[:args.limit]

    ckpt_path = os.path.join(BACKEND_DIR, f"{args.out_prefix}_checkpoint.json")
    rows = []
    done_ids = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            rows = json.load(f)
            done_ids = {r["id"] for r in rows}
        print(f"[RESUME] Loaded {len(rows)} rows from {ckpt_path}")

    for i, q in enumerate(queries, start=1):
        if q["id"] in done_ids:
            continue
        ans, route, chunks, ttft, tot = run_upgraded_e2e_query(q["query"])
        rss = proc.memory_info().rss / (1024 * 1024)
        if rss > peak_rss_mb:
            peak_rss_mb = rss
        row = score_row(q, ans, chunks, route, ttft, tot)
        rows.append(row)
        done_ids.add(q["id"])
        print(f"[{i}/{len(queries)}] {q['id']} ({route}) | ok={row['correct']} | kwF1={row['kw_f1']} | ttft={ttft}ms | tot={tot}ms")
        with open(ckpt_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)

    # Compute summary
    ans_rows = [r for r in rows if r["expected"] == "answer"]
    rej_rows = [r for r in rows if r["expected"] == "reject"]
    nod_rows = [r for r in rows if r["expected"] == "no_data"]
    rag_rows = [r for r in rows if r["route"] == "rag_llm"]

    ttfts = [r["ttft_ms"] for r in rows]
    tots = [r["total_latency_ms"] for r in rows]
    rag_ttfts = [r["ttft_ms"] for r in rag_rows]
    rag_tots = [r["total_latency_ms"] for r in rag_rows]

    summary = {
        "total_queries": len(rows),
        "overall_accuracy": round(sum(1 for r in rows if r["correct"]) / len(rows), 4),
        "answerable_accuracy": round(sum(1 for r in ans_rows if r["correct"]) / len(ans_rows), 4) if ans_rows else None,
        "refusal_accuracy": round(sum(1 for r in rej_rows if r["correct"]) / len(rej_rows), 4) if rej_rows else None,
        "abstention_accuracy": round(sum(1 for r in nod_rows if r["correct"]) / len(nod_rows), 4) if nod_rows else None,
        "avg_keyword_f1": round(float(np.mean([r["kw_f1"] for r in ans_rows])), 4) if ans_rows else None,
        "avg_rouge_l": round(float(np.mean([r["rouge_l"] for r in ans_rows])), 4) if ans_rows else None,
        "avg_groundedness": round(float(np.mean([r["groundedness"] for r in rows])), 4),
        "rag_llm_queries": len(rag_rows),
        "rag_llm_accuracy": round(sum(1 for r in rag_rows if r["correct"]) / len(rag_rows), 4) if rag_rows else None,
        "rag_llm_groundedness": round(float(np.mean([r["groundedness"] for r in rag_rows])), 4) if rag_rows else None,
        "ttft_p50_ms": round(float(np.percentile(ttfts, 50)), 2),
        "ttft_p90_ms": round(float(np.percentile(ttfts, 90)), 2),
        "total_p50_ms": round(float(np.percentile(tots, 50)), 2),
        "total_p90_ms": round(float(np.percentile(tots, 90)), 2),
        "total_p99_ms": round(float(np.percentile(tots, 99)), 2),
        "rag_ttft_p50_ms": round(float(np.percentile(rag_ttfts, 50)), 2) if rag_ttfts else None,
        "rag_total_p50_ms": round(float(np.percentile(rag_tots, 50)), 2) if rag_tots else None,
        "peak_rss_mb": round(peak_rss_mb, 2),
    }

    out_json = os.path.join(BACKEND_DIR, f"{args.out_prefix}_results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"model": llm_module.MODEL_NAME, "summary": summary, "rows": rows}, f, indent=2)

    out_csv = os.path.join(BACKEND_DIR, f"{args.out_prefix}_per_query.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
