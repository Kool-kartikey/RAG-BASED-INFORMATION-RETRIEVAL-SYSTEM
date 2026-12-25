# What the retrieval experiment showed

**BM25 was the strongest individual method on this collection.** It returned at least one labelled passage in the first five results for 925 of 1,092 questions. It missed 167. I would start with BM25 for this corpus and investigate which questions justify the cost of another retrieval step.

[Study design](RESEARCH_PROTOCOL.md) · [Summary CSV](research/colab-v1/summary.csv) · [Scored rows](research/colab-v1/scores.csv.gz) · [Verification script](research/colab-v1/verify.py)

## One corpus, five rankings

The Google Colab T4 run covered 1,092 queries from 112 families. Each method ran once per query, giving 5,460 score rows. The remaining records in the 2,000-question collection belong to development, validation or other tasks such as clarification.

| Method | Top-five hits | Hit@5 | Query MRR@5 | Family MRR@5 | Family nDCG@5 | Mean ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · Dense | 356 | 32.60% | 0.2293 | 0.2312 | 0.1924 | 7.305 |
| B · BM25 | 925 | 84.71% | 0.7063 | 0.6966 | 0.6237 | 5.455 |
| C · Fusion | 711 | 65.11% | 0.4955 | 0.4878 | 0.4151 | 13.951 |
| D · Full reranking | 757 | 69.32% | 0.6107 | 0.6014 | 0.5379 | 45.713 |
| E · Selective reranking | 763 | 69.87% | 0.6140 | 0.6052 | 0.5391 | 44.597 |

A query average counts every wording equally. A family average gives a topic with three wordings as much weight as one with twenty. BM25 leads under both approaches. The timings cover retrieval only. They do not measure laptop performance or the time a student waits for a generated answer.

## Where the methods differed

- **Names.** Entity lookups account for 574 questions. BM25 found a passage for 547 of them. That mix favours a close look at exact terms. Even outside the entity category BM25 led on Hit@5, with 378 hits in 518 queries.
- **Academic questions.** Fusion found a passage for 51 of 56 questions, compared with 39 for BM25. There were only five families in this category.
- **Lists.** Selective reranking found a passage for 20 of 38 queries, compared with 16 for full reranking. Mean time fell from 40.36 to 14.05 ms in this group. Fusion alone also found 20 and averaged 11.37 ms. These 38 questions came from five families.
- **Hindi.** On the 125 queries tagged with the Hindi language code, BM25 found 84 hits, fusion 71, full reranking 25 and selective reranking 29. A useful follow-up would compare the same intent across languages.

## How much changed across families?

These are differences in family means. Positive values favour the first method in each pair. Intervals are paired 95% bootstrap intervals. The p-values use Holm adjustment within each metric.

| Comparison | MRR@5 change [interval] | Adjusted p | nDCG@5 change [interval] | Adjusted p |
| --- | ---: | ---: | ---: | ---: |
| B − A | +0.4654 [0.3923, 0.5361] | < 0.001 | +0.4313 [0.3642, 0.4953] | < 0.001 |
| C − A | +0.2566 [0.2176, 0.2987] | < 0.001 | +0.2227 [0.1922, 0.2540] | < 0.001 |
| D − A | +0.3703 [0.3141, 0.4246] | < 0.001 | +0.3455 [0.2932, 0.3943] | < 0.001 |
| E − A | +0.3740 [0.3174, 0.4279] | < 0.001 | +0.3467 [0.2947, 0.3953] | < 0.001 |
| E − D | +0.0037 [−0.0012, 0.0107] | 0.4375 | +0.0011 [−0.0011, 0.0040] | 0.3125 |

Fusion improved on dense retrieval in this experiment. Adding terms to a dense search helped, but BM25 alone still led the table. The paired comparisons above use dense retrieval as the main baseline. They do not test BM25 directly against each alternative.

Switching from full to selective reranking gained nine top-five hits and lost three. Family MRR changed in only six families. The interval includes zero, so the evidence for an overall improvement is inconclusive. The 65% reduction in mean time on list questions shrinks to 2.4% across all queries.

## What needs another look

1. All scored questions came from corpus templates or paraphrases. The 112 families share 84 distinct reference answer strings. Some families use the same answer, so the number of families alone does not guarantee independent information needs.
2. No family ID crosses a split. Two pairs of questions match across validation and test after removing punctuation and whitespace and ignoring case. The corpus is shared by design. Nine test questions have exactly the same set of relevant passage IDs as a development or validation question.
3. In 21 of 37 numerical questions the prompt gives the reference amount. Another prompt gives a different amount. These cases may reward term matching. Keep the original scores intact and write fresh, independently reviewed questions for a new test.
4. The earlier local work recorded 1,470 vectors for 1,728 passages. Check the index, passage IDs and corpus hashes together before another run. These score files cannot confirm index alignment or independent human judgements.

The earlier 100-question evaluation used a different task and scoring method. I have retired the previous headline percentages because the available files do not substantiate them as comparable rank-based results. A retrieval hit does not establish that the final answer was correct.

## Check the results locally

From the repository root, run the following in a separate Python environment with NumPy, pandas and SciPy. The check was tested with Python 3.12, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0.

```sh
python research/colab-v1/verify.py
```

The script checks that every query has one row per method and that the exported scores are consistent with a possible binary relevance pattern in the first ten ranks. It recomputes all 40 summary cells, family means, paired tests, subgroup counts and latency percentiles. Very small p-values are printed in scientific notation. The original export rounded some to zero.

The compressed CSV uses numerical identifiers in place of query and family names. It retains the scores, language, category and count of relevant passages. The original records contain contact details, so I have omitted the text and evidence excerpts. Recreating the rankings would also require the exact corpus, model versions, runner and ranked passage IDs. This release lets readers check the arithmetic from the exported scores.

![Colab Locked Test Ablation](docs/benchmarks/colab_test_locked_ablation.png)

---

## Local Laptop Retrieval Benchmarks (CPU-Only, 8 GB RAM)

*Hardware separation note:* Executed locally on Windows 11 (`12th Gen Intel Core i5-1235U`, `8 GB RAM`, CPU-only, Python `3.14.3`) over the 1,728-chunk corpus using independent chunk-level ground-truth mappings (`eval_qrels_100.json`, `eval_qrels_500.json`). Kept strictly separate from the Google Colab Tesla T4 timings above.

- **Reproducible runner:** `backend/run_controlled_benchmark.py`
- **Public summary artifacts:** `backend/benchmark_100_results.json`, `backend/benchmark_500_results.json`, `backend/benchmark_100_per_query.csv`, `backend/benchmark_500_per_query.csv` (0 email/phone matches)
- **Raw qrels:** Kept locally and `.gitignore`'d (contain institutional contact strings).

### 100-Query CPU Ablation (`n = 60` Corpus-Verified Queries, Peak RSS = `870.2 MB`)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Prec@5 | Rec@5 | nDCG@5 | P50 (ms) | P90 (ms) | P99 (ms) | QPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Dense Baseline (FAISS)** | 0.3833 | 0.4500 | 0.5833 | 0.4431 | 0.2967 | 0.0595 | 0.3153 | 15.12 | 17.17 | 20.79 | 67.12 |
| **B. BM25 Only (`BM25Okapi`)** | 0.3333 | **0.5500** | **0.6833** | 0.4631 | 0.3567 | 0.0765 | 0.3567 | **5.94** | **8.44** | **9.81** | **160.74** |
| **C. Dense + BM25 + RRF** | 0.3833 | 0.4833 | 0.6500 | 0.4619 | 0.3467 | 0.0696 | 0.3522 | 21.36 | 24.17 | 25.63 | 47.09 |
| **D. Hybrid + RRF + Cross-Encoder** | **0.4167** | 0.5333 | 0.6000 | **0.4744** | **0.3633** | **0.0776** | **0.3758** | 389.38 | 593.51 | 858.20 | 2.38 |

*D vs. A (`n = 60`):* Hit@1 `+0.0334`, Hit@5 `+0.0167`, MRR@5 `+0.0313`, nDCG@5 `+0.0605`, P50 latency `+374.26 ms` (`25.8×` slower).

| Category | n | A Hit@5 / MRR@5 | B Hit@5 / MRR@5 | C Hit@5 / MRR@5 | D Hit@5 / MRR@5 | Key Pattern |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `factual` | 15 | 0.400 / 0.210 | 0.467 / 0.183 | 0.333 / 0.132 | **0.667 / 0.396** | Reranking boosts MRR@5 by `+88.6%` relative. |
| `entity` | 13 | 0.846 / 0.756 | **1.000 / 0.904** | 0.923 / 0.808 | **1.000** / 0.897 | D reaches 100% Hit@5; Hit@1 `0.692 → 0.846`. |
| `course_specific` | 11 | **1.000** / 0.859 | **1.000** / 0.795 | **1.000 / 0.927** | 0.909 / 0.836 | RRF without reranker peaks at `0.927`. |
| `listing` | 20 | 0.300 / 0.198 | 0.500 / 0.227 | **0.550 / 0.252** | 0.150 / 0.083 | Cross-encoder penalizes 500-char truncated list chunks. |
| `absent` (`A01`) | 1 | **1.000 / 0.200** | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | Paraphrase mismatch ("hostel fee" vs "mess fees"). |

![Controlled Retrieval Ablation 100-Query](docs/benchmarks/ablation_100_metrics.png)
![Latency Ablation 100-Query](docs/benchmarks/latency_ablation_100.png)
![Category MRR Breakdown 100-Query](docs/benchmarks/category_mrr_100.png)

### 500-Query CPU Ablation (`n = 181` Corpus-Verified Queries, Peak RSS = `862.6 MB`)

| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Prec@5 | Rec@5 | nDCG@5 | P50 (ms) | P90 (ms) | P99 (ms) | QPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A. Dense Baseline (FAISS)** | 0.4530 | 0.5414 | 0.6409 | 0.5138 | 0.4365 | 0.0303 | 0.4401 | 15.56 | 18.56 | 22.67 | 63.89 |
| **B. BM25 Only (`BM25Okapi`)** | 0.4696 | 0.6354 | 0.7624 | 0.5656 | 0.4729 | 0.0379 | 0.4727 | **5.10** | **6.90** | **8.19** | **194.94** |
| **C. Dense + BM25 + RRF** | 0.4641 | 0.5801 | 0.6685 | 0.5341 | 0.4597 | 0.0334 | 0.4609 | 20.48 | 24.43 | 41.88 | 46.88 |
| **D. Hybrid + RRF + Cross-Encoder** | **0.5414** | **0.6906** | **0.7680** | **0.6199** | **0.4829** | **0.0383** | **0.4969** | 431.65 | 688.74 | 1001.83 | 2.05 |

*D vs. A (`n = 181`):* Hit@1 `+0.0884` (`+19.5%` rel), Hit@5 `+0.1271` (`+19.8%` rel), MRR@5 `+0.1061` (`+20.7%` rel), nDCG@5 `+0.0568` (`+12.9%` rel).

![Controlled Retrieval Ablation 500-Query](docs/benchmarks/ablation_500_metrics.png)

### Deterministic Guardrail & Static Layer Audit (LLM-Isolated)

| Dataset | Off-Topic Refusal (`is_mac_related`) | Not-Offered Abstention (`is_not_offered_query`) | Static Layer | Course Catalog | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **100-Query** | `20 / 20` (**100.0%**) | `4 / 4` (**100.0%**) | `30 / 65` | `16 / 65` | `0.024 ms` |
| **500-Query** | `36 / 80` (**45.0%**) | `11 / 58` (**19.0%**) | `88 / 197` | `37 / 197` | `0.019 ms` |

On the 500-query stress test, keyword-blocklist refusal drops to `45.0%`; the remaining `44/80` fall through to RAG retrieval and depend on the LLM prompt's refusal rule.

---

## Local Live End-to-End Generation Evaluation (`LM Studio`, `llama-3.2-3b-instruct`, `n = 100`)

Executed via `backend/run_generation_benchmark.py` against local LM Studio (`http://localhost:1234`, CPU-only, Peak Python RSS = `542.1 MB`). Aggregate PII-free metrics are saved in [backend/gen_100_summary.json](backend/gen_100_summary.json); raw per-query outputs (`gen_100_results.json`, `gen_100_per_query.csv`) remain `.gitignore`'d because they contain contact addresses.

**Routing counts (`n = 100`):** `static`: 32 · `rag_llm`: 29 · `catalog`: 16 · `guardrail_reject`: 19 · `not_offered`: 4.

| Metric | Historical Baseline (`eval_report.txt`, `2026-04-03`) | Live Local LM Studio (`llama-3.2-3b-instruct`) | Delta |
| :--- | :---: | :---: | :---: |
| **Overall Accuracy** (`n = 100`) | 85.0% (`85/100`) | **94.0%** (`94/100`) | `+9.0 pp` |
| **Answerable Accuracy** (`n = 65`) | — | **92.31%** (`60/65`) | — |
| **Off-Topic Refusal** (`n = 20`) | 100.0% (`20/20`) | **100.0%** (`20/20`) | `0.0 pp` |
| **Abstention Accuracy** (`n = 15`) | 90.0% (`9/10` absent) | **93.33%** (`14/15`) | `+3.33 pp` |
| **Avg Keyword F1** | 0.4747 | **0.6502** | `+0.1755` |
| **Avg ROUGE-L F1** | **0.4386** | 0.4169 | `-0.0217` |
| **Groundedness (All / RAG-only)** | — | **0.9943** / **0.9805** | — |
| **RAG-LLM Subset Accuracy** (`n = 29`) | — | **86.21%** (`25/29`) | — |
| **TTFT P50 / P90 (All `n = 100`)** | N/A (buffered) | **0.49 ms** / **12,643.2 ms** | SSE streaming |
| **RAG-LLM TTFT P50 / Total P50** (`n = 29`) | — | **11,461.6 ms** / **13,800.9 ms** | ~2.3 s post-prefill |
| **Total Latency P50 / P90 / P99** | 2,315.5 / 18,083.8 / 63,571.7 ms | **0.49 / 15,712.1 / 40,468.0 ms** | P99 `-36.3%` faster |

![End-to-End Generation Comparison](docs/benchmarks/e2e_generation_comparison.png)

**6 non-passing cases (`n = 100`):** `F15` (pin code present inside `STATIC_CONTACT`, `kw_f1 = 0.125 < 0.2`), `E10` (returned principal name vs stale GT `"No data found"`), `F08` & `A01` (abstained with `"No data found."`), `E04` & `E09` (grounded descriptions scoring `kw_f1 < 0.2` against short synthetic references).

---

## Index Synchronization & Privacy Hygiene Status

- **FAISS–metadata sync (resolved locally):** `backend/data/faiss.index` is now synchronized to **1,728 vectors** (`2,654,253` bytes, SHA-256 prefix `7926bb69fff350ec`), matching `backend/data/meta.json` (`1,728` chunks, `98e5dc8f75371367`). The original 1,470-vector backup (`2,257,965` bytes, `c85603173c0d8f28`) is preserved locally under `.gitignore`'d `backend/data/backups/pre_phase1_1470/`. During the earlier CPU benchmark runs above, the 258 missing chunks were aligned in-memory; the earlier Colab `scores.csv.gz` alone still cannot prove which index snapshot ran on T4.
- **Public-repo privacy scan (DPDP hygiene):** Files containing personal/institutional emails or phone numbers are excluded via `.gitignore`: `backend/research/sewa_eval_v1_2000.jsonl` (788 hits), `backend/gen_100_results.json` & `gen_100_per_query.csv` (34 hits), `backend/gen_smoke_results.json` & `gen_smoke_per_query.csv` (3 hits), `backend/eval_qrels_100.json` (6 hits), and `backend/eval_qrels_500.json` (20 hits), alongside staging bundles (`*.zip`, `colab_staging/`), backups, and checkpoints (`*_checkpoint.json`, `*_ckpt.jsonl`).

## Complementary Documentation

- [RESEARCH_PROTOCOL.md](RESEARCH_PROTOCOL.md) — Colab T4 & local CPU experimental protocols
- [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md) — 0/1/2 relevance rubric & Cohen's κ adjudication workflow
- [DATASET_CARD.md](DATASET_CARD.md) — `sewa_eval_v1_2000.jsonl` composition, split isolation, and provenance
- [REPRODUCIBILITY.md](REPRODUCIBILITY.md) — hardware separation, checksums, and local validation commands
- `backend/tests/test_integrity.py` — automated FAISS/meta sync, single-init, and guardrail regression checks
