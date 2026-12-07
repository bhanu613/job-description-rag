import hashlib
import html
import re
import uuid
from pathlib import Path

import chromadb

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "chroma_data"
EMBED_MODEL = "nomic-embed-text"
CUSTOM_COLLECTION = "custom_jobs"
CHUNK_WORDS = 220
OVERLAP_WORDS = 40
MAX_TITLE_CHARS = 200
MIN_TEXT_WORDS = 5
MAX_TEXT_WORDS = 5000


def clean_title(title: str) -> str:
    if not isinstance(title, str):
        raise ValueError("Title must be text.")
    cleaned = " ".join(html.unescape(title).split())
    if not cleaned:
        raise ValueError("Job title cannot be empty.")
    if len(cleaned) > MAX_TITLE_CHARS:
        raise ValueError(f"Job title exceeds {MAX_TITLE_CHARS} characters.")
    return cleaned


def clean_description(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("Description must be text.")
    unescaped = html.unescape(text)
    lines = [" ".join(line.split()) for line in unescaped.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    word_count = len(cleaned.split())
    if word_count < MIN_TEXT_WORDS:
        raise ValueError(f"Description must contain at least {MIN_TEXT_WORDS} words.")
    if word_count > MAX_TEXT_WORDS:
        raise ValueError(f"Description exceeds {MAX_TEXT_WORDS} words.")
    return cleaned


def chunk_text(
    text: str,
    title: str,
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> list[dict]:
    """Chunk text using the exact sliding-window logic from build_index.py."""
    if chunk_words < 1 or overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("Invalid chunk_words / overlap_words configuration.")
    words = text.split()
    if not words:
        raise ValueError("Cannot chunk empty text.")
    step = chunk_words - overlap_words
    chunks = []
    for index, start in enumerate(range(0, len(words), step)):
        chunk_body = " ".join(words[start:start + chunk_words])
        chunks.append({
            "text": f"Job title: {title}\n{chunk_body}",
            "chunk_index": index,
        })
        if start + chunk_words >= len(words):
            break
    return chunks


def session_collection_name(session_id: str) -> str:
    """Return a valid, isolated Chroma collection name for a visitor session."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a nonempty string.")
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", session_id.strip())[:32]
    if not safe:
        raise ValueError("session_id must contain alphanumeric characters.")
    return f"custom_sess_{safe}"


def _default_ollama_embed(texts: list[str]) -> list[list[float]]:
    import ollama
    return ollama.embed(model=EMBED_MODEL, input=texts)["embeddings"]


def _get_collection(db_path: Path | None, collection_name: str, create: bool = False):
    if db_path is None:
        raise ValueError("db_path cannot be None.")
    client = chromadb.PersistentClient(path=str(db_path))
    if create:
        return client.get_or_create_collection(name=collection_name, embedding_function=None)
    return client.get_collection(name=collection_name, embedding_function=None)


def add_custom_job(
    title: str,
    text: str,
    source_url: str = "",
    *,
    db_path: Path = DB_PATH,
    collection_name: str = CUSTOM_COLLECTION,
    embed_fn=None,
    chunk_words: int = CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
) -> str:
    """Validate, chunk, embed, and store a custom job in an isolated collection."""
    norm_title = clean_title(title)
    norm_text = clean_description(text)
    safe_url = " ".join((source_url or "").split())[:500]
    content_hash = hashlib.sha256(f"{norm_title}\n{norm_text}".encode("utf-8")).hexdigest()[:16]

    collection = _get_collection(db_path, collection_name, create=True)
    existing = collection.get(include=["metadatas"])
    for meta in existing.get("metadatas") or []:
        if meta and meta.get("content_hash") == content_hash:
            return meta["source_id"]

    job_id = f"CUSTOM-{uuid.uuid4().hex[:8]}"
    chunks = chunk_text(norm_text, norm_title, chunk_words=chunk_words, overlap_words=overlap_words)
    documents = [c["text"] for c in chunks]
    ids = [f"{job_id}-C{c['chunk_index']:03d}" for c in chunks]
    metadatas = [
        {
            "source_id": job_id,
            "title": norm_title,
            "origin": "custom",
            "source_url": safe_url,
            "chunk_index": c["chunk_index"],
            "content_hash": content_hash,
        }
        for c in chunks
    ]
    vectors = (embed_fn or _default_ollama_embed)(["search_document: " + doc for doc in documents])
    if len(vectors) != len(documents):
        raise ValueError("Embedding count does not match chunk count.")
    collection.add(ids=ids, documents=documents, metadatas=metadatas, embeddings=vectors)
    return job_id


def list_custom_jobs(
    *,
    db_path: Path = DB_PATH,
    collection_name: str = CUSTOM_COLLECTION,
) -> list[dict]:
    try:
        collection = _get_collection(db_path, collection_name, create=False)
    except Exception:
        return []
    data = collection.get(include=["metadatas"])
    unique_jobs = {}
    for meta in data.get("metadatas") or []:
        if not meta:
            continue
        jid = meta["source_id"]
        if jid not in unique_jobs:
            unique_jobs[jid] = {
                "id": jid,
                "title": meta["title"],
                "url": meta.get("source_url", ""),
            }
    return list(unique_jobs.values())


def delete_custom_job(
    job_id: str,
    *,
    db_path: Path = DB_PATH,
    collection_name: str = CUSTOM_COLLECTION,
) -> None:
    if not isinstance(job_id, str) or not job_id.strip():
        return
    try:
        collection = _get_collection(db_path, collection_name, create=False)
        collection.delete(where={"source_id": job_id})
    except Exception:
        return


def clear_custom_jobs(
    *,
    db_path: Path = DB_PATH,
    collection_name: str = CUSTOM_COLLECTION,
) -> int:
    try:
        collection = _get_collection(db_path, collection_name, create=False)
        ids = collection.get(include=[])["ids"]
        if ids:
            collection.delete(ids=ids)
        return len(ids)
    except Exception:
        return 0


def retrieve_custom(
    question: str,
    top_k: int = 3,
    *,
    db_path: Path = DB_PATH,
    collection_name: str = CUSTOM_COLLECTION,
    embed_fn=None,
) -> list[dict]:
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Enter a nonempty question.")
    if type(top_k) is not int or top_k < 1:
        raise ValueError("top_k must be a positive integer.")
    try:
        collection = _get_collection(db_path, collection_name, create=False)
    except Exception:
        return []
    count = collection.count()
    if count == 0:
        return []
    vectors = (embed_fn or _default_ollama_embed)(["search_query: " + question.strip()])
    results = collection.query(
        query_embeddings=vectors,
        n_results=min(top_k, count),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {"chunk_id": cid, "text": text, "metadata": meta, "distance": dist}
        for cid, text, meta, dist in zip(
            results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]
