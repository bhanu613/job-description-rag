# Architecture

## Indexing (Local vs Hosted)

    vmal/jobs_dataset (pinned revision, 40 unique postings >= 100 words)
      -> Local index:  220-word chunks, 40-word overlap -> nomic-embed-text (Ollama) -> jobs_m03_220_40 (89 chunks, 768-d)
      -> Hosted index: 160-word chunks, 30-word overlap -> all-MiniLM-L6-v2 (CPU ONNX) -> jobs_hosted_minilm_160_30 (384-d)

Every chunk prepends `Job title: <title>`. Hosted mode uses 160-word chunks (~210 tokens) to fit within `all-MiniLM-L6-v2`'s 256-token limit and stores vectors in a separate Chroma collection. When deployed on Streamlit Community Cloud where `data/jobs.jsonl` is absent, `providers.ensure_demo_jsonl()` downloads the pinned Parquet slice once on cold start.

## Retrieval and Evidence Grounding

    app.py (Hosted Groq or Local Ollama; Demo or Custom corpus)
      -> Hybrid RRF retrieval (k=60): Dense vector search + Okapi BM25 -> top 3 chunks
      -> evidence.py: split passages into numbered spans (E001..En, <=40 words, character offsets)
      -> single LLM call -> JSON {"status", "answer", "evidence_ids"}
      -> rag_evidence.py: validate schema, span IDs, and abstention consistency
      -> render sanitized answer + exact yellow offset highlights

Empty retrieval results return a missing-information response without calling the model. When `status == "insufficient_evidence"` and `evidence_ids == []`, Python replaces the answer with a canonical message. Network timeouts, HTTP 429 rate limits, and malformed JSON return explicit `service_error` or `validation_failed` statuses.

## Custom Ingestion and Session Isolation

`custom_ingestion.py` decodes HTML entities, normalizes whitespace, enforces length bounds (5?5,000 words), deduplicates via SHA-256 content hash, and stores optional URLs strictly as metadata without fetching them. Local custom jobs persist in `custom_jobs`; hosted mode creates a per-visitor collection `custom_sess_<session_id>`, keeping demo collections untouched and preventing cross-visitor leakage.

## Boundaries

Validation verifies span-ID membership and exact character offsets rather than semantic entailment. Retrieved passages are treated as data, source HTML is escaped before rendering, and clickable Markdown links/images are stripped from answers. Hosted session collections are ephemeral across container restarts.
