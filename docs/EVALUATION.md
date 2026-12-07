# Evaluation

All evaluations use 40 historical Google job postings (`89` chunks in `jobs_m03_220_40`).

## 1. Retrieval (`retrieval_v2`, 36 fact-seeking queries)

Queries are split across non-overlapping jobs: `20` development answerable (`14` jobs: `9` title-scoped, `6` paraphrase, `3` acronym, `1` disambiguation, `1` partial-hint), `10` held-out answerable (`9` disjoint jobs: `2` title-scoped, `3` paraphrase, `2` acronym, `3` disambiguation covering duplicate-title `JOB-00028` US vs `JOB-00030` Dublin), and `6` missing-information checks (`3` dev, `3` held-out).

`qrels.tsv` holds `90` manually verified `(query, chunk)` judgments (`33` positive, `57` negative including cross-job collision checks). A chunk is marked `1` only when it independently establishes the answer; unrelated postings are non-relevant by role scope. Missing-information queries are excluded from Recall/MRR (`6/6` retrieved the target job in Dense top-3).

| Split | Method | Recall@3 | Recall@5 | MRR@10 | Notes |
| --- | --- | --- | --- | --- | --- |
| Development (`n = 20`) | Dense (`nomic`) | `1.0000` | `1.0000` | `0.9500` | `Q02`, `Q08` at rank 2 |
| Development (`n = 20`) | BM25 (lexical) | `0.9500` | `1.0000` | `0.9375` | `Q11` paraphrase at rank 4 |
| Development (`n = 20`) | Hybrid RRF (`k=60`) | `1.0000` | `1.0000` | `0.9500` | Keeps `Q11` at rank 1 |
| Held-out (`n = 10`) | Dense (`nomic`) | `1.0000` | `1.0000` | `0.8333` | `Q33` at rank 3; `Q25`, `Q28` at rank 2 |
| Held-out (`n = 10`) | BM25 (lexical) | `1.0000` | `1.0000` | `0.9500` | `Q25` (`non-US`) at rank 2 |
| Held-out (`n = 10`) | Hybrid RRF (`k=60`) | `1.0000` | `1.0000` | `0.9000` | Rescues `Q33` (`#3 -> #1`); ties `C000<C001` on `Q28` |

## 2. End-to-End Answers and Evidence (`36` queries)

Both runtimes were tested over Hybrid RRF (`top_k=3`) with `evidence-status-v2`. Because Hosted mode swaps both embeddings (`MiniLM 160/30`) and generator (`openai/gpt-oss-20b`), metrics are reported end-to-end and conditioned on valid retrieved context.

| Pipeline | Job hit@3 (`36`) | Answerable pass | Dev (`20`) | Held-out (`10`) | False abstentions | Missing fact / wrong cat / wrong cite | Missing-info (`6`) | Hallucinations |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Local (`nomic 220/40` + `llama3.2:3b`) | `36/36` | `23/30` (`76.7%`) | `15/20` | `8/10` | `4` (`Q08, Q11, Q15, Q29`) | `3` (`Q03, Q07, Q33`) | `6/6` | `0` |
| Hosted (`MiniLM 160/30` + `gpt-oss-20b`) | `34/36` | `25/30` (`83.3%`) | `16/20` | `9/10` | `1` valid ctx (`Q08`) + `3` retrieval misses | `1` (`Q04` dropped Haifa) | `5/6` raw -> `6/6` fixed | `0` |

Given valid retrieved context, `gpt-oss-20b` answered `25/27` (`92.6%`) vs `llama3.2:3b`'s `23/30` (`76.7%`), fixing `Q03` (dropped stakeholder), `Q07` (minimum vs preferred qualification), `Q33` (extra wrong-job citation), and `Q15`/`Q29` (paraphrase false abstentions). Using CPU `all-MiniLM-L6-v2` (`160/30`) for cloud deployment traded `2` retrieval misses (`Q11`, `Q33`) and `1` chunk-boundary cut (`Q09`). Both models falsely abstained on `Q08` where `Taipei, Taiwan` sits inside scraped UI header text (`share link... corporate_fare Google place...`). On `Q21` (and retrieval-miss abstentions `Q09, Q11, Q33`), Groq initially returned `answer: ""` because strict JSON Schema mode forbids `minLength`; normalizing blank `answer` on `insufficient_evidence` in `providers.py` resolved `Q21` (`6/6` verified live).

## 3. Earlier Published Baseline (`rag.py`, commit `c65568c`)

Before adding span-level evidence and Hybrid RRF: `10/12` answerable (`3/3` missing-info) on the 15-question saved-context set (`docs/evaluation/development_review.csv`), and `3/4` answerable (`2/2` missing-info) on the 6-question fresh check (`docs/evaluation/fresh_review.csv`).

## 4. Automated Tests (`97` unit tests)

`python -m unittest discover -s tests -v` runs `97` offline tests across `test_simple_generation.py` (`24`), `test_evidence.py` (`38`), `test_evidence_status.py` (`12`), `test_retrieval_metrics.py` (`9`), and `test_custom_ingestion_and_providers.py` (`14`).
