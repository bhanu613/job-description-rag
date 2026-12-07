# Job Description RAG

**Live Demo:** [bhanu613-job-description-rag-app-5zz25i.streamlit.app](https://bhanu613-job-description-rag-app-5zz25i.streamlit.app/)

A plain-Python RAG application for fact-seeking questions over job descriptions, built without LangChain or LlamaIndex to isolate and measure retrieval vs. generation failures.

## Problem and Key Decisions

Small local models frequently misquote passages, borrow facts from similar roles, or invent answers when details are missing. To control those failure modes:
- Retrieval uses Reciprocal Rank Fusion (`k=60`) over ChromaDB dense embeddings and Okapi BM25 (`top_k=3`).
- Instead of asking the LLM to copy quotes character-for-character, Python splits chunks into numbered spans (`E001..En`) with exact character offsets (`evidence.py`); the LLM returns only `status`, `answer`, and `evidence_ids`, and Python renders exact yellow highlights.
- Hosted cloud deployment uses CPU ONNX `all-MiniLM-L6-v2` (`160`-word chunks in a separate index) plus Groq (`openai/gpt-oss-20b`), while preserving local Ollama execution (`nomic-embed-text` + `llama3.2:3b`, `220`-word chunks).
- Custom pasted and `.txt` descriptions live in isolated collections (`custom_jobs` locally; per-visitor `custom_sess_<id>` in Hosted mode) and never alter the 40-posting demo corpus.

## Evaluation Summary (`40` postings, `36` queries, `97` tests)

| Stage | Measured Result | Details |
| --- | --- | --- |
| Retrieval (`retrieval_v2`, `nomic 220/40`) | Dev MRR@10: Dense `0.950` / BM25 `0.938` / Hybrid `0.950`<br>Held-out MRR@10: Dense `0.833` / BM25 `0.950` / Hybrid `0.900` (`1.00` R@3) | [docs/EVALUATION.md](docs/EVALUATION.md) |
| End-to-End Answers (`36` queries) | Local `3B`: `23/30` answerable, `6/6` abstentions<br>Hosted `20B`: `25/30` answerable (`25/27` given context), `6/6` post-fix abstentions, `0` hallucinations | [docs/EVALUATION.md](docs/EVALUATION.md) |

Because the demo corpus contains 40 historical Google postings with `Job title:` chunk prefixes, coarse retrieval recall is high (`0.95?1.00`) while real trade-offs show up in ranking order (`MRR@10`), chunk-boundary splits (`Q09`), scraped UI header noise (`Q08`), and 3B vs. 20B completeness (`Q03`, `Q07`). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DATA.md](docs/DATA.md).

## Screenshots (earlier baseline UI)

The current `app.py` extends this layout with yellow span highlights, a Local/Hosted mode switch, and sidebar custom ingestion.

[Answer and references](docs/screenshots/answer.png) | [Inspecting retrieved evidence](docs/screenshots/source-evidence.png) | [Missing information handling](docs/screenshots/missing-information.png)

## Run Locally (Windows PowerShell)

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    ollama pull nomic-embed-text
    ollama pull llama3.2:3b
    python prepare_data.py
    python build_index.py
    python -m unittest discover -s tests -v
    # Optional for Hosted mode locally: $env:GROQ_API_KEY = "your_key"
    python -m streamlit run app.py --server.address localhost --browser.gatherUsageStats false

## Deploy on Streamlit Community Cloud

1. Deploy `app.py` from GitHub (`requirements.txt` uses CPU-only dependencies).
2. Add `GROQ_API_KEY = "your_key"` under **App Settings -> Secrets**.
3. On first startup, `app.py` fetches the pinned 40-posting Parquet slice (`vmal/jobs_dataset`) and builds the CPU ONNX `all-MiniLM-L6-v2` index automatically.

## Files

- `app.py`: Streamlit interface (Hosted Groq + Local Ollama + Custom ingestion).
- `providers.py`: Groq API adapter, ONNX MiniLM embedder, Hybrid RRF retrieval, and cold-start data prep.
- `custom_ingestion.py`: custom text/`.txt` validation, chunking, and session isolation.
- `rag_evidence.py`, `evidence.py`: `evidence-status-v2` validation, span splitting, and highlight rendering.
- `rag.py`, `prepare_data.py`, `build_index.py`: baseline indexing and dense retrieval.
- `retrieval_eval.py`: BM25, `Recall@3`/`Recall@5`/`MRR@10`, and RRF evaluation CLI.
- `tests/`: `97` offline unit tests (`test_simple_generation.py`, `test_evidence.py`, `test_evidence_status.py`, `test_retrieval_metrics.py`, `test_custom_ingestion_and_providers.py`).
