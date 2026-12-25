# How I tested retrieval at Maharaja Agrasen College

This is the study design for the first 2,000-query collection. I have included the decisions needed to interpret the saved scores. The [results and checks](BENCHMARKS.md) distinguish the original comparisons from the follow-up analysis.

## Questions

1. Does combining lexical and dense search improve the rank of the first relevant passage and the chance of finding one in the first five results, compared with dense search alone? I was particularly interested in names and acronyms.
2. Can we save time on requests for lists by skipping the cross-encoder while keeping the benefits of reranking for other questions?

The broader project targets an 8 GB CPU laptop. This retrieval comparison ran separately on a Google Colab Tesla T4. A matched CPU run would be needed to estimate the savings on that laptop.

## What was compared

The protocol specifies 1,728 passages from the college corpus. The dataset records snapshot prefix `98e5dc8f75371367`. The score files alone cannot establish which index was loaded.

| ID | Retrieval method |
| --- | --- |
| A | Dense search with all-MiniLM-L6-v2 and FAISS IndexFlatL2 |
| B | Lexical search with BM25Okapi |
| C | A and B combined by reciprocal rank fusion with k = 60 |
| D | C followed by cross-encoder/ms-marco-MiniLM-L-6-v2 over the top 15 candidates, using a 500-character window |
| E | Selective reranking. Use C for list-like requests and D otherwise |

E describes a routing rule. The exported scores do not include individual routing decisions. The annotated listing category is a way to examine performance on those requests.

## Splits and labels

A semantic family groups several ways of asking about the same subject. All variants in a family belong to one split. The design reserves development and validation for tuning and a 250-query feasibility pilot before the locked test. The files reviewed here do not establish the order of those steps.

| Split | Queries | Families | Eligible for passage retrieval |
| --- | ---: | ---: | ---: |
| Development | 398 | 42 | 365 |
| Validation | 401 | 42 | 375 |
| Locked test | 1,201 | 130 | 1,092 |

Only locked records with expected behaviour `rag_answer` were scored here. The 109 other cases cover clarification (12), conversation (12), off-topic rejection (40) and abstention (45). Twelve clarification cases are labelled answerable, which explains why filtering on answerability alone yields 1,104.

The scored questions comprise 459 templates and 633 paraphrases. All have corpus-derived relevance labels marked `silver_corpus_verified`. Their accuracy still needs human review. Language and category are separate fields. For example, some Hindi questions are categorised as entity lookups.

## Outcomes

The primary measures give equal weight to each of the 112 scored families.

- MRR@5 gives a query 1 if the first relevant passage is first, 1/2 if it is second, and so on. A miss in the first five scores zero.
- nDCG@5 rewards placing several relevant passages near the top, relative to the best possible ordering for that query.

Secondary measures include Hit@1/3/5/10, precision and recall at 5 and 10, MAP@10 and retrieval latency percentiles. Time to first token, answer grounding, throughput and peak memory require separate measurements. The Colab score table does not establish those outcomes.

## Paired analysis

For each comparison, average each method's scores within each family and subtract the two means for that family. Resample these 112 differences with replacement 2,000 times using NumPy's default generator with seed 42. Report the 2.5th and 97.5th percentiles of the bootstrap means.

The score check uses a two-sided Wilcoxon signed-rank test on nonzero paired differences. It reports the paired effect size as mean difference divided by its sample standard deviation. The five contrasts are B−A, C−A, D−A, E−A and E−D. Apply Holm's correction across those five within each metric. The original statistical export covered MRR@5. The nDCG@5 analysis was added when reviewing the scores.

The listing, language and other subgroup comparisons are descriptive. No equivalence margin was specified for E and D. Small observed differences cannot establish that the two methods are equivalent.

## Complementary local CPU and end-to-end protocols

Alongside the 2,000-query Colab T4 retrieval study above, local consumer-laptop evaluations (`12th Gen Intel Core i5-1235U`, `8 GB RAM`, CPU-only, Windows 11) run separately so hardware timings are never mixed:

- **Controlled CPU retrieval ablation (`backend/run_controlled_benchmark.py`):** Evaluates configurations A (dense FAISS), B (`BM25Okapi`), C (RRF `k = 60`), and D (hybrid + `ms-marco-MiniLM-L-6-v2` top-15 rerank) on independent chunk-level qrels over the 1,728-chunk corpus (`n = 60` from the 100-query set; `n = 181` from the 500-query set), isolating retrieval from generation and recording deterministic guardrail latency (`is_mac_related`, `is_not_offered_query`).
- **Live end-to-end generation (`backend/run_generation_benchmark.py`):** Evaluates `llama-3.2-3b-instruct` (`Q4_K_M`) via local LM Studio with SSE streaming on `eval_dataset_100.json` (`n = 100`), measuring route breakdown, answer accuracy, refusal/abstention, keyword F1, ROUGE-L, context groundedness, TTFT, total latency percentiles, and peak RSS.
- **Supporting governance records:** [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md) defines the 0/1/2 human adjudication rubric and Cohen's κ target ($\ge 0.75$); [DATASET_CARD.md](DATASET_CARD.md) documents `sewa_eval_v1_2000.jsonl` split isolation and provenance; [REPRODUCIBILITY.md](REPRODUCIBILITY.md) records hardware boundaries, commands, and SHA-256 prefixes.
