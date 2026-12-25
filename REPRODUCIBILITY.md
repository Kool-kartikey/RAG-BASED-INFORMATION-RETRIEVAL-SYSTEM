# Reproducibility & Hardware Separation Guide

## 1. Environment Separation (Do Not Mix Hardware Claims)
| Environment | Hardware | Runtime & Quantization | Scope |
| :--- | :--- | :--- | :--- |
| **Local Deployment** | Intel Core i5-1235U, 8 GB RAM, CPU-only, Windows 11 | LM Studio (`llama-3.2-3b-instruct` GGUF `Q4_K_M`) + `faiss-cpu` | Integrity tests, 100/500-query benchmarks, local latency/TTFT |
| **Google Colab Free** | Tesla T4 (14.56 GiB VRAM), 12.67 GiB RAM, 2 CPU cores | PyTorch CUDA + `transformers` 4-bit NF4 / `sentence-transformers` on GPU | 250-query pilot & 1,201-query `test_locked` ablation |

*Note:* Colab NF4 (`bitsandbytes`) and Windows LM Studio GGUF (`Q4_K_M`) differ in quantization kernels and memory hierarchy; generation latency and perplexity are reported in separate tables.

## 2. Local CPU Validation Procedure
```powershell
cd backend
$env:HF_HUB_OFFLINE="1"; $env:TRANSFORMERS_OFFLINE="1"
python -m unittest tests/test_integrity.py -v
```

## 3. Preparing the Sanitized Package for Google Colab
Run from `SEWA Chatbot\`:
```powershell
Compress-Archive -Path `
  "backend\data\meta.json", `
  "backend\data\faiss.index", `
  "backend\research", `
  "backend\requirements_colab.txt" `
  -DestinationPath "sewa_colab_bundle.zip" -Force
```
*(Ensure directory structure inside the zip preserves `data/`, `research/`, and `requirements_colab.txt`, or upload `backend/data` + `backend/research` into `/content/sewa_eval/` before running `SEWA_Research_Benchmark.ipynb`.)*

## 4. Artifact Checksums (`SHA-256` 16-char prefixes)
- `backend/data/meta.json`: `98e5dc8f75371367`
- `backend/data/faiss.index` (synchronized `1,728` vectors): `7926bb69fff350ec` (verified via `tests/test_integrity.py`)
- `backend/data/backups/pre_phase1_1470/faiss.index`: `c85603173c0d8f28` (preserved original 1,470-vector backup)
- `backend/research/sewa_eval_v1_2000.jsonl`: `339b8ceb0b6867b8`
