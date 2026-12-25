# Human Annotation & Adjudication Guidelines

## 1. Relevance Judgment Rubric (0 / 1 / 2 Scale)
Annotators judge `(query, chunk_text, source_url)` pairs **independently of system rank**:
- **2 (Highly Relevant):** The chunk directly contains the complete answer or authoritative policy/entity fact required by the query.
- **1 (Partially Relevant):** The chunk provides supporting context or partial list items, requiring synthesis with other chunks.
- **0 (Not Relevant):** Off-topic, wrong entity/department, or unrelated notice.

## 2. Annotation Record Template (JSONL)
```json
{
  "query_id": "SEWA_00001",
  "annotator_id": "ANN_01",
  "chunk_id": 412,
  "relevance_grade": 2,
  "answerability_verified": true,
  "notes": "Confirmed exact faculty designation in source text."
}
```

## 3. Disagreement Resolution & Inter-Annotator Agreement
1. At least **2 independent annotators** review a stratified `10%` overlap (`>= 200` queries) plus all `pending_human_review` items (`168` records).
2. Disagreements (`|grade_1 - grade_2| >= 1`) are adjudicated by a third domain reviewer referencing the raw source PDF/webpage.
3. Compute inter-annotator agreement before publishing gold labels using `cohens_kappa(y1, y2)` in `backend/research/metrics_and_stats.py` (target threshold: $\kappa \ge 0.75$).
4. Update `annotation_status` from `silver_corpus_verified` / `pending_human_review` to `human_verified_gold` only after adjudication.
