import argparse
import csv
import json
import math
import re
from pathlib import Path

import chromadb
import rag

ROOT = Path(__file__).resolve().parent
DEFAULT_DIR = ROOT / "evaluation" / "retrieval_v2"


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens preserving trailing +/# (e.g. c++, c#)."""
    return re.findall(r"[a-z0-9]+(?:[+#]+)?", text.lower())


class BM25:
    """Okapi BM25 over the exact prepared chunk texts."""

    def __init__(self, corpus_ids: list[str], corpus_texts: list[str], k1: float = 1.5, b: float = 0.75):
        if len(corpus_ids) != len(corpus_texts):
            raise ValueError("corpus_ids and corpus_texts must have the same length.")
        self.ids = list(corpus_ids)
        self.docs = [tokenize(t) for t in corpus_texts]
        self.doc_len = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_len) / len(self.docs) if self.docs else 0.0
        self.df: dict[str, int] = {}
        for doc in self.docs:
            for word in set(doc):
                self.df[word] = self.df.get(word, 0) + 1
        self.N = len(self.docs)
        self.k1 = k1
        self.b = b

    def score(self, query: str, idx: int) -> float:
        if not self.docs or self.doc_len[idx] == 0:
            return 0.0
        q_tokens = tokenize(query)
        score = 0.0
        doc = self.docs[idx]
        denom_base = self.k1 * (1.0 - self.b + self.b * (self.doc_len[idx] / self.avgdl)) if self.avgdl > 0 else self.k1
        for token in q_tokens:
            if token not in self.df:
                continue
            idf = math.log((self.N - self.df[token] + 0.5) / (self.df[token] + 0.5) + 1.0)
            tf = doc.count(token)
            if tf == 0:
                continue
            score += idf * (tf * (self.k1 + 1.0)) / (tf + denom_base)
        return score

    def search(self, query: str, top_k: int = 10) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        scores = [(self.score(query, i), -i, self.ids[i]) for i in range(self.N)]
        scores.sort(reverse=True)
        return [doc_id for _, _, doc_id in scores[:top_k]]


def compute_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k_recall: int = 5,
    k_mrr: int = 10,
) -> tuple[float, float]:
    """Return (Recall@k_recall, MRR@k_mrr) for one query."""
    if not relevant_ids:
        return 0.0, 0.0
    top_recall = set(retrieved_ids[:k_recall])
    recall = len(top_recall & relevant_ids) / len(relevant_ids)
    mrr = 0.0
    for rank, doc_id in enumerate(retrieved_ids[:k_mrr], start=1):
        if doc_id in relevant_ids:
            mrr = 1.0 / rank
            break
    return recall, mrr


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60, top_k: int = 10) -> list[str]:
    """Reciprocal Rank Fusion over multiple ranked ID lists."""
    scores: dict[str, float] = {}
    for ranking in ranked_lists:
        for rank, doc_id in enumerate(list(dict.fromkeys(ranking)), start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]]


def load_corpus() -> tuple[list[str], list[str], dict[str, str]]:
    client = chromadb.PersistentClient(path=str(rag.DB_PATH))
    collection = client.get_collection(name=rag.COLLECTION_NAME, embedding_function=None)
    data = collection.get(include=["documents"])
    rows = sorted(zip(data["ids"], data["documents"]), key=lambda x: x[0])
    ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]
    by_id = dict(rows)
    return ids, texts, by_id


def load_queries(queries_path: Path) -> list[dict]:
    with queries_path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_qrels(qrels_path: Path) -> dict[str, set[str]]:
    qrels: dict[str, set[str]] = {}
    with qrels_path.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid = row["query_id"]
            qrels.setdefault(qid, set())
            if int(row["relevance"]) == 1:
                qrels[qid].add(row["chunk_id"])
    return qrels


def evaluate(eval_dir: Path, split_filter: str = "all", include_hybrid: bool = False) -> dict:
    queries = load_queries(eval_dir / "queries.csv")
    qrels = load_qrels(eval_dir / "qrels.tsv")
    ids, texts, _ = load_corpus()
    bm25 = BM25(ids, texts)

    per_query = []
    for q in queries:
        if split_filter != "all" and q["split"] != split_filter:
            continue
        if q["type"] != "answerable":
            continue
        qid = q["query_id"]
        rel = qrels.get(qid, set())
        if not rel:
            raise ValueError(f"Missing positive qrels for answerable query {qid}")
        dense_top10 = [c["chunk_id"] for c in rag.retrieve(q["question"], top_k=10)]
        bm25_top10 = bm25.search(q["question"], top_k=10)
        d_r3, d_mrr = compute_metrics(dense_top10, rel, 3, 10)
        d_r5, _ = compute_metrics(dense_top10, rel, 5, 10)
        b_r3, b_mrr = compute_metrics(bm25_top10, rel, 3, 10)
        b_r5, _ = compute_metrics(bm25_top10, rel, 5, 10)
        row = {
            "query_id": qid,
            "split": q["split"],
            "category": q["category"],
            "question": q["question"],
            "relevant": sorted(rel),
            "dense_top5": dense_top10[:5],
            "bm25_top5": bm25_top10[:5],
            "dense_r3": d_r3,
            "dense_r5": d_r5,
            "dense_mrr10": d_mrr,
            "bm25_r3": b_r3,
            "bm25_r5": b_r5,
            "bm25_mrr10": b_mrr,
        }
        if include_hybrid:
            hyb_top10 = rrf_fuse([dense_top10, bm25_top10], k=60, top_k=10)
            h_r3, h_mrr = compute_metrics(hyb_top10, rel, 3, 10)
            h_r5, _ = compute_metrics(hyb_top10, rel, 5, 10)
            row["hybrid_top5"] = hyb_top10[:5]
            row["hybrid_r3"] = h_r3
            row["hybrid_r5"] = h_r5
            row["hybrid_mrr10"] = h_mrr
        per_query.append(row)

    summary = {}
    for s in sorted({r["split"] for r in per_query}):
        sub = [r for r in per_query if r["split"] == s]
        entry = {
            "n": len(sub),
            "dense_recall@3": round(sum(r["dense_r3"] for r in sub) / len(sub), 4),
            "dense_recall@5": round(sum(r["dense_r5"] for r in sub) / len(sub), 4),
            "dense_mrr@10": round(sum(r["dense_mrr10"] for r in sub) / len(sub), 4),
            "bm25_recall@3": round(sum(r["bm25_r3"] for r in sub) / len(sub), 4),
            "bm25_recall@5": round(sum(r["bm25_r5"] for r in sub) / len(sub), 4),
            "bm25_mrr@10": round(sum(r["bm25_mrr10"] for r in sub) / len(sub), 4),
        }
        if include_hybrid:
            entry["hybrid_recall@3"] = round(sum(r["hybrid_r3"] for r in sub) / len(sub), 4)
            entry["hybrid_recall@5"] = round(sum(r["hybrid_r5"] for r in sub) / len(sub), 4)
            entry["hybrid_mrr@10"] = round(sum(r["hybrid_mrr10"] for r in sub) / len(sub), 4)
        summary[s] = entry
    return {"summary": summary, "per_query": per_query}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    p_eval.add_argument("--split", choices=["development", "held-out", "all"], default="development")
    p_eval.add_argument("--hybrid", action="store_true")
    args = parser.parse_args()
    report = evaluate(args.dir, split_filter=args.split, include_hybrid=args.hybrid)
    print(json.dumps(report["summary"], indent=2))
    print("\nNon-perfect queries:")
    for r in report["per_query"]:
        perfect = (r["dense_r3"] == 1.0 and r["dense_mrr10"] == 1.0 and r["bm25_r3"] == 1.0 and r["bm25_mrr10"] == 1.0)
        if not perfect:
            msg = (f"  {r['query_id']} [{r['split']}] rel={r['relevant']} | "
                   f"Dense(R@3={r['dense_r3']:.2f}, R@5={r['dense_r5']:.2f}, MRR={r['dense_mrr10']:.2f}) | "
                   f"BM25(R@3={r['bm25_r3']:.2f}, R@5={r['bm25_r5']:.2f}, MRR={r['bm25_mrr10']:.2f})")
            if args.hybrid:
                msg += f" | Hybrid(R@3={r['hybrid_r3']:.2f}, R@5={r['hybrid_r5']:.2f}, MRR={r['hybrid_mrr10']:.2f})"
            print(msg)
    out_json = args.dir / f"results_{args.split}{'_hybrid' if args.hybrid else ''}.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved detailed results to {out_json}")


if __name__ == "__main__":
    main()
