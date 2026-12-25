# SEWA Chatbot — Local RAG Information Retrieval System for Educational Institutions
Part of [Project S.E.W.A.](https://kartikey-sewa.web.app/) · [Portfolio](https://kartikey-sewa.web.app/sewa) · [RAG Demo](https://kartikey-sewa.web.app/demos?lab=rag)

I started this project at Maharaja Agrasen College, University of Delhi. A question about a course might lead to a department page, a faculty directory or a PDF circular. I wanted to see how much of that search a college could handle on an ordinary office computer.

The system indexes college pages and documents, retrieves relevant passages and can generate an answer locally. I tested the application on a laptop with 8 GB of RAM. I used a separate Google Colab session for the larger retrieval comparison below.

## What I learned from the retrieval test

I compared five ways to search the college collection. **BM25 alone found a relevant passage in the first five results for 925 of 1,092 queries (84.71%).** It also had the lowest mean retrieval time in this run.

| Method | Top-five hits | Hit@5 | Mean retrieval time |
| --- | ---: | ---: | ---: |
| Dense search | 356 | 32.60% | 7.305 ms |
| BM25 | 925 | 84.71% | 5.455 ms |
| Reciprocal rank fusion | 711 | 65.11% | 13.951 ms |
| Fusion with full reranking | 757 | 69.32% | 45.713 ms |
| Fusion with selective reranking | 763 | 69.87% | 44.597 ms |

The result changed with the question. On 56 academic queries, fusion found a relevant passage 51 times and BM25 did so 39 times. For requests for lists, selective reranking recovered four extra hits over full reranking. Those 38 requests cover only five question families, so I want to check that finding on fresh questions.

These figures measure passage retrieval on one college corpus. The test used templates and paraphrases. It does not tell us how often the chatbot gave a correct answer to a student.

[Read the benchmark and limitations](BENCHMARKS.md) · [Research protocol](RESEARCH_PROTOCOL.md) · [Check the scores](research/colab-v1/verify.py)

### Local laptop evaluation (CPU-only, 8 GB RAM)

Separate from the Colab T4 retrieval-only comparison above, I ran controlled CPU retrieval ablations (`12th Gen Intel Core i5-1235U`, `8 GB RAM`, Windows 11) and a live end-to-end generation test via LM Studio (`llama-3.2-3b-instruct` `Q4_K_M`, SSE streaming). Full category breakdowns, failure cases, and charts are in [BENCHMARKS.md](BENCHMARKS.md).

| Benchmark (Windows CPU, 8 GB RAM) | Key Result | P50 Latency / Peak RSS |
| :--- | :--- | :--- |
| **100-query retrieval** (`n = 60` verified) | **BM25** Hit@5 `0.6833`; **Hybrid+CE** MRR@5 `0.4744` / nDCG@5 `0.3758` | `5.94 ms` (BM25) / `389.4 ms` (CE) · `870.2 MB` |
| **500-query retrieval** (`n = 181` verified) | **Hybrid+CE** Hit@5 `0.7680` / MRR@5 `0.6199` / nDCG@5 `0.4969` | `5.10 ms` (BM25) / `431.7 ms` (CE) · `862.6 MB` |
| **End-to-end generation** (`n = 100`, LM Studio) | `94.0%` overall · `100%` refusal · `93.3%` abstention · `0.9805` RAG groundedness | `0.49 ms` overall (`11.46 s` RAG TTFT) · `542.1 MB` |

---

## System Architecture

The pipeline is split into three interconnected stages: Ingestion, Hybrid Retrieval with Reranking, and Local Inference.

```mermaid
flowchart TD
    subgraph INGESTION ["1. Document Ingestion & Preparation"]
        C1["Institutional Web Pages & Circular PDFs"] --> C2["Hybrid Scraper (BS4 + Playwright + PyMuPDF)"]
        C2 --> C3["Text Normalizer & Noise Filter"]
        C3 --> C4["Semantic Chunking (512 tokens, 64-token stride)"]
        C4 --> C5["Vector Indexing (all-MiniLM-L6-v2 in FAISS)"]
        C4 --> C6["Lexical Indexing (BM25Okapi Corpus)"]
    end

    subgraph RETRIEVAL ["2. Two-Stage Hybrid Retrieval & Reranking"]
        Q["User Query"] --> G1{"Conversational & Administrative Guardrail"}
        G1 -- "Greeting / Institutional Fact" --> R1["Direct response"]
        G1 -- "Academic Query" --> S1["Stage 1: Dual Retrieval (FAISS Dense + BM25 Sparse)"]
        S1 --> S2["Reciprocal Rank Fusion (RRF k=60)"]
        S2 --> S3["Stage 2: Neural Cross-Encoder Reranking (ms-marco-MiniLM-L-6-v2)"]
        S3 --> CTX["Top-3 Grounded Context Passages"]
    end

    subgraph GENERATION ["3. Local Edge Inference & Streaming"]
        CTX --> L1["Local Quantized LLM (Llama 3.2 3B Instruct Q4_K_M)"]
        L1 --> L2["FastAPI SSE Token Streaming (/ask-stream)"]
        L2 --> UI["Web Concierge UI & Admin Dashboard"]
        L2 --> DB[("Non-blocking MongoDB Chat Log")]
    end
```

### How a question moves through the system

1. The router handles greetings and a small set of institutional facts directly.
2. For questions that need evidence, BM25 looks for matching terms and FAISS searches by embedding similarity. Reciprocal rank fusion combines the two lists.
3. A cross-encoder can reorder the candidates. The selective variant in the benchmark tested whether skipping this step on list-like questions would help.
4. The local language model receives the selected passages. The `/ask-stream` endpoint sends tokens as the model produces them.

The diagram shows the application path. The Colab experiment stopped at retrieval. Its timing excludes answer generation.

---

## Technical Stack

| Component | Technology | Role in System |
| :--- | :--- | :--- |
| **Web Scraping & Extraction** | `BeautifulSoup4`, `Playwright`, `PyMuPDF` | Crawling HTML portals and extracting text from digital/scanned PDF circulars. |
| **Dense Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Generating 384-dimensional dense vectors for semantic similarity. |
| **Vector Index** | `FAISS (IndexFlatL2)` | In-memory search over passage embeddings. |
| **Lexical Search** | `rank-bm25 (BM25Okapi)` | Exact-keyword and term-frequency scoring for acronyms and institutional codes. |
| **Neural Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-attention sequence classification for candidate re-scoring. |
| **Local LLM** | `Llama 3.2 3B Instruct (Q4_K_M)` | Local 4-bit quantized generation via Ollama or LM Studio on pure CPU. |
| **Backend API** | `FastAPI (Python 3.11/3.14)` | Asynchronous REST endpoints, SSE token streaming, and crawler management. |
| **Administration UI** | `React 18`, `Vite`, `TailwindCSS` | Admin dashboard for crawler execution, index rebuilding, and query audit logs. |
| **Database** | `MongoDB` | Asynchronous query logging, session telemetry, and evaluation storage. |
| **Orchestration** | `Docker Compose` | Multi-container deployment for backend, frontend, database, and local LLM. |

---

## Adapting the system to another college

Start with an approved set of pages. Review the institution-specific rules, course names and contact records in the router. Build a separate index and check it against questions from the new institution before using it with students.

1. **Configure Target Domain:**
   Open the Admin Dashboard at `http://localhost:8080/crawl` or update `backend/scraper/hybrid_crawler.py` with your institution's URL:
   ```python
   # Example: Crawling an engineering college or university portal
   python -c "from scraper.hybrid_crawler import run_crawl; run_crawl('https://your-institution.ac.in', max_pages=150)"
   ```

2. **Rebuild the Hybrid Index:**
   ```bash
   python backend/indexer.py
   ```
   This generates both the updated `faiss.index` and builds the `BM25Okapi` lexical matrix over your institution's text.

3. **Start the Assistant:**
   Launch the backend. Check a sample of answers against the original documents and test questions the corpus cannot answer.

---

## Quick Start & Installation

### Option 1: Docker Compose (Recommended)

Make sure Docker and Docker Compose are installed on your machine.

```bash
# Clone the repository
git clone https://github.com/Kool-kartikey/RAG-BASED-INFORMATION-RETRIEVAL-SYSTEM.git
cd RAG-BASED-INFORMATION-RETRIEVAL-SYSTEM

# Launch the entire stack (FastAPI backend, React admin panel, MongoDB, and Ollama)
docker-compose up -d
```

Once started:
* **University Web Portal & Chat Concierge:** `http://localhost:8000/du`
* **College Pilot Portal:** `http://localhost:8000/`
* **Admin Dashboard & Crawler Manager:** `http://localhost:8080/`
* **FastAPI Interactive Docs:** `http://localhost:8000/docs`

---

### Option 2: Local Bare-Metal Setup

#### 1. Backend Environment
```bash
cd backend

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install required dependencies
pip install -r requirements.txt
```

#### 2. Start the Local LLM Engine
Install and start [Ollama](https://ollama.ai/) or [LM Studio]:
```bash
# Pull and serve Llama 3.2 3B
ollama run llama3.2:3b
```

#### 3. Run Backend & Frontend
In Terminal 1 (FastAPI Backend):
```bash
cd backend
python api.py
```

In Terminal 2 (React Admin Panel):
```bash
cd admin-panel/mac-crawl-buddy-main
npm install
npm run dev
```

---

## Where to look in the code

- `backend/api.py` serves the API and streaming responses.
- `backend/chatbot.py` handles routing, institutional rules, and single-init retriever aliasing.
- `backend/backend/retriever.py` contains the retrieval pipeline.
- `backend/indexer.py` builds the vector index.
- `backend/run_controlled_benchmark.py` and `backend/run_generation_benchmark.py` run the local CPU retrieval and LM Studio E2E evaluations.
- `backend/tests/test_integrity.py` verifies FAISS/metadata synchronization, single initialization, and guardrails.
- `research/colab-v1/` contains the anonymized Colab T4 scores and `verify.py` checker.
- `docs/benchmarks/` contains the generated ablation, latency, category, and E2E charts.
- [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md), [DATASET_CARD.md](DATASET_CARD.md), and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) document the dataset, annotation rubric, and reproducibility setup.

---

## Research Credits & Supervision

This project was carried out as a final-year undergraduate research dissertation at the **Department of Electronics, Maharaja Agrasen College, University of Delhi**, and was presented at the **9th National Student Academic Congress 2026**.

I am grateful to my supervisor and co-supervisor in the Department of Electronics at Maharaja Agrasen College, and to my research mentor at the Institute of Informatics and Communication, University of Delhi, South Campus.

---

## License

This software is released under the **Apache License 2.0**. See the [`LICENSE`](LICENSE) file for complete terms and attribution.
