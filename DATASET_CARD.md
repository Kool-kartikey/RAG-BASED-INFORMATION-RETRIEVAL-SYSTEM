# Dataset Card — `sewa_eval_v1_2000.jsonl`

## 1. Overview
- **Version:** `1.0` (`backend/research/sewa_eval_v1_2000.jsonl`, SHA-256 prefix: `339b8ceb0b6867b8`)
- **Corpus Snapshot:** `backend/data/meta.json` (`1,728` chunks, `326` unique URLs from `mac.du.ac.in`, SHA-256 prefix: `98e5dc8f75371367`)
- **Total Queries:** `2,000` across `214` unique `semantic_family_id` groups (extensible to `5,000` via `build_research_dataset.py --target 5000`).
- **Historical Datasets Preserved:** `backend/eval_dataset_100.json` and `backend/eval_dataset_500.json` remain untouched for longitudinal comparison.

## 2. Split Isolation (Zero Semantic-Family Leakage)
| Split | Queries | Purpose |
| :--- | :---: | :--- |
| `dev` | 398 | Prompt, routing, and hyperparameter tuning |
| `val` | 401 | Smoke test (`25`) and pilot (`250`) power/feasibility checks |
| `test_locked` | 1,201 | Frozen final evaluation |

## 3. Composition
- **Languages:** English (`1,263`), Hinglish (`527`), Hindi (`210`)
- **Categories:** `entity` (`861`), `temporal` (`294`), `academic` (`163`), `hinglish` (`137`), `noisy` (`98`), `hindi` (`92`), `numerical` (`87`), `unanswerable` (`72`), `listing` (`61`), `multi_document` (`60`), `off_topic` (`43`), `ambiguous` (`17`), `conversational` (`15`)
- **Provenance & Annotation Status:**
  - `silver_corpus_verified`: `1,832` (`corpus_derived_template`: `770`, `corpus_derived_paraphrase`: `1,158` total across templates/paraphrases) — relevant chunk IDs verified directly against `meta.json` text without retrieval-model inference.
  - `pending_human_review`: `168` (`independently_authored_pattern`: `72` unanswerable/off-topic/ambiguous/conversational + remaining unverified items). **No human annotations have been fabricated.**
