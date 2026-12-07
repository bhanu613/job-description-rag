import json
import os
import re
from pathlib import Path

import chromadb
import httpx

from custom_ingestion import chunk_text
from retrieval_eval import BM25, rrf_fuse

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "chroma_data"
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
HOSTED_DEMO_COLLECTION = "jobs_hosted_minilm_160_30"
HOSTED_CHUNK_WORDS = 160
HOSTED_OVERLAP_WORDS = 30


def sanitize_schema_for_groq(schema: dict) -> dict:
    """Adapt JSON schema for Groq strict mode (remove unsupported minLength)."""
    cleaned = {}
    for key, val in schema.items():
        if key == "minLength":
            continue
        if isinstance(val, dict):
            cleaned[key] = sanitize_schema_for_groq(val)
        else:
            cleaned[key] = val
    return cleaned


def sanitize_answer_markdown(text: str) -> str:
    """Strip clickable Markdown links/images and escape currency $ for Streamlit."""
    if not isinstance(text, str):
        return ""
    no_images = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    no_links = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", no_images)
    return no_links.replace("$", "\\$")


def make_groq_chat_fn(
    api_key: str,
    model_name: str = GROQ_DEFAULT_MODEL,
    *,
    timeout: float = 30.0,
    post_fn=None,
):
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("GROQ_API_KEY is missing.")
    headers = {
        "Authorization": f"Bearer {api_key.strip()}",
        "Content-Type": "application/json",
    }

    def _groq_chat(*, model=None, format=None, options=None, messages=None, **kwargs):
        opts = options or {}
        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": opts.get("temperature", 0),
            "max_completion_tokens": max(int(opts.get("num_predict", 512)), 1024),
            "reasoning_effort": "low",
        }
        if isinstance(format, dict):
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "evidence_answer",
                    "strict": True,
                    "schema": sanitize_schema_for_groq(format),
                },
            }
        try:
            resp = (post_fn or httpx.post)(GROQ_API_URL, headers=headers, json=payload, timeout=timeout)
        except httpx.TimeoutException as exc:
            raise RuntimeError("Hosted Groq request timed out.") from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Hosted Groq network error: {exc}") from exc

        if resp.status_code == 429:
            raise RuntimeError("Groq free-tier rate limit reached (HTTP 429). Please wait and try again.")
        if resp.status_code == 401:
            raise RuntimeError("Invalid Groq API key (HTTP 401).")
        if resp.status_code >= 400:
            raise RuntimeError(f"Groq API error (HTTP {resp.status_code}).")

        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"]["content"]
        if isinstance(content, str) and content.strip():
            try:
                parsed = json.loads(content)
                if (
                    isinstance(parsed, dict)
                    and parsed.get("status") == "insufficient_evidence"
                    and isinstance(parsed.get("answer"), str)
                    and not parsed["answer"].strip()
                    and parsed.get("evidence_ids") == []
                ):
                    parsed["answer"] = "The supplied passages do not provide that information."
                    content = json.dumps(parsed, ensure_ascii=False)
            except ValueError:
                pass
        usage = data.get("usage") or {}
        return {
            "message": {"content": content},
            "prompt_eval_count": usage.get("prompt_tokens"),
            "eval_count": usage.get("completion_tokens"),
            "done_reason": choice.get("finish_reason"),
        }

    return _groq_chat


def get_onnx_minilm_embed_fn():
    """Return CPU ONNX all-MiniLM-L6-v2 embedder (redirects cache to HF_HOME if set)."""
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction, ONNXMiniLM_L6_V2

    hf_home = os.environ.get("HF_HOME", "").strip()
    cur_path = getattr(ONNXMiniLM_L6_V2, "DOWNLOAD_PATH", None)
    if hf_home and cur_path is not None:
        target_dir = Path(hf_home) / "chroma_onnx" / "all-MiniLM-L6-v2"
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = str(target_dir) if isinstance(cur_path, str) else target_dir

    ef = DefaultEmbeddingFunction()

    def _embed(texts: list[str]) -> list[list[float]]:
        clean = [
            t.removeprefix("search_document: ").removeprefix("search_query: ")
            for t in texts
        ]
        vecs = ef(clean)
        return [v.tolist() if hasattr(v, "tolist") else list(v) for v in vecs]

    return _embed


def get_ollama_embed_fn(embed_model: str = "nomic-embed-text"):
    import ollama

    def _embed(texts: list[str]) -> list[list[float]]:
        return ollama.embed(model=embed_model, input=texts)["embeddings"]

    return _embed


def resolve_groq_key(secrets_dict=None) -> str:
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if key:
        return key
    if secrets_dict is not None:
        try:
            return str(secrets_dict.get("GROQ_API_KEY", "")).strip()
        except Exception:
            return ""
    return ""


DATASET = "vmal/jobs_dataset"
DATASET_REVISION = "b40383db90f0bb8ecadc3f33794d9dfe65c085a6"
PARQUET_URL = (
    f"https://huggingface.co/datasets/{DATASET}/resolve/"
    f"{DATASET_REVISION}/data/train-00000-of-00001.parquet"
)


def ensure_demo_jsonl(data_dir: Path = ROOT / "data", *, download_fn=None) -> Path:
    """Ensure data/jobs.jsonl exists (downloads pinned Parquet on cloud cold start)."""
    import html as html_lib
    import urllib.request
    import pandas as pd

    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "jobs.jsonl"
    if jsonl_path.is_file() and jsonl_path.stat().st_size > 0:
        return jsonl_path

    raw_path = data_dir / "jobs.parquet"
    if not raw_path.is_file():
        (download_fn or urllib.request.urlretrieve)(PARQUET_URL, raw_path)

    frame = pd.read_parquet(raw_path, columns=["source_text"])
    jobs, seen = [], set()
    for row_index, raw_text in enumerate(frame["source_text"]):
        if not isinstance(raw_text, str):
            continue
        text = re.sub(r"\s+", " ", html_lib.unescape(raw_text)).strip()
        if len(text.split()) < 100 or text in seen:
            continue
        seen.add(text)
        title = re.split(r"\s+share link\b", text, maxsplit=1, flags=re.IGNORECASE)[0][:180]
        jobs.append({
            "source_id": f"JOB-{row_index:05d}",
            "title": title,
            "text": text,
            "dataset_row": row_index,
            "source_url": f"https://huggingface.co/datasets/{DATASET}",
            "revision": DATASET_REVISION,
        })
        if len(jobs) == 40:
            break
    if len(jobs) != 40:
        raise RuntimeError(f"Expected 40 usable descriptions, found {len(jobs)}")
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for job in jobs:
            handle.write(json.dumps(job, ensure_ascii=False) + "\n")
    return jsonl_path


def ensure_hosted_demo_index(
    *,
    db_path: Path = DB_PATH,
    jobs_path: Path = ROOT / "data" / "jobs.jsonl",
    collection_name: str = HOSTED_DEMO_COLLECTION,
    embed_fn=None,
) -> int:
    """Build or verify the separate hosted MiniLM demo collection without touching local data."""
    if not jobs_path.is_file():
        raise FileNotFoundError(f"Missing prepared dataset: {jobs_path}")
    jobs = [json.loads(line) for line in jobs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for job in jobs:
        for ch in chunk_text(
            job["text"],
            job["title"],
            chunk_words=HOSTED_CHUNK_WORDS,
            overlap_words=HOSTED_OVERLAP_WORDS,
        ):
            records.append({
                "id": f"{job['source_id']}-C{ch['chunk_index']:03d}",
                "text": ch["text"],
                "metadata": {
                    "source_id": job["source_id"],
                    "title": job["title"],
                    "chunk_index": ch["chunk_index"],
                    "origin": "demo",
                },
            })

    client = chromadb.PersistentClient(path=str(db_path))
    collection = client.get_or_create_collection(name=collection_name, embedding_function=None)
    desired = {r["id"] for r in records}
    existing = set(collection.get(include=[])["ids"])
    if existing == desired:
        return len(jobs)

    embed = embed_fn or get_onnx_minilm_embed_fn()
    for start in range(0, len(records), 16):
        batch = records[start:start + 16]
        vectors = embed([r["text"] for r in batch])
        collection.upsert(
            ids=[r["id"] for r in batch],
            documents=[r["text"] for r in batch],
            metadatas=[r["metadata"] for r in batch],
            embeddings=vectors,
        )
    stale = sorted(existing - desired)
    if stale:
        collection.delete(ids=stale)
    return len(jobs)


def count_collection_jobs(*, db_path: Path = DB_PATH, collection_name: str) -> int:
    try:
        client = chromadb.PersistentClient(path=str(db_path))
        col = client.get_collection(name=collection_name, embedding_function=None)
        metas = col.get(include=["metadatas"]).get("metadatas") or []
        return len({m["source_id"] for m in metas if m and "source_id" in m})
    except Exception:
        return 0


def retrieve_from_collection(
    question: str,
    *,
    db_path: Path = DB_PATH,
    collection_name: str,
    embed_fn,
    top_k: int = 3,
    hybrid: bool = True,
    query_prefix: str = "",
) -> list[dict]:
    """Retrieve top_k passages using Dense or Hybrid RRF (Dense + BM25)."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a nonempty question.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    try:
        client = chromadb.PersistentClient(path=str(db_path))
        col = client.get_collection(name=collection_name, embedding_function=None)
    except Exception:
        return []
    count = col.count()
    if count == 0:
        return []

    n_cand = min(max(top_k, 10), count)
    q_vec = embed_fn([query_prefix + question.strip()])
    dense_res = col.query(
        query_embeddings=q_vec,
        n_results=n_cand,
        include=["documents", "metadatas", "distances"],
    )
    dense_rows = [
        {"chunk_id": cid, "text": doc, "metadata": meta, "distance": dist}
        for cid, doc, meta, dist in zip(
            dense_res["ids"][0],
            dense_res["documents"][0],
            dense_res["metadatas"][0],
            dense_res["distances"][0],
        )
    ]
    if not hybrid or count == 1:
        return dense_rows[:top_k]

    all_data = col.get(include=["documents", "metadatas"])
    by_id = {
        cid: {"chunk_id": cid, "text": doc, "metadata": meta, "distance": None}
        for cid, doc, meta in zip(all_data["ids"], all_data["documents"], all_data["metadatas"])
    }
    for row in dense_rows:
        by_id[row["chunk_id"]] = row

    sorted_pairs = sorted(zip(all_data["ids"], all_data["documents"]), key=lambda x: x[0])
    bm25 = BM25([p[0] for p in sorted_pairs], [p[1] for p in sorted_pairs])
    bm25_ids = bm25.search(question.strip(), top_k=n_cand)
    dense_ids = [r["chunk_id"] for r in dense_rows]
    fused_ids = rrf_fuse([dense_ids, bm25_ids], k=60, top_k=min(top_k, count))
    return [by_id[cid] for cid in fused_ids]
