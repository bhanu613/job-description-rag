import time
import uuid
import streamlit as st

from custom_ingestion import (
    CUSTOM_COLLECTION,
    add_custom_job,
    clear_custom_jobs,
    delete_custom_job,
    list_custom_jobs,
    session_collection_name,
)
from evidence import render_highlights
from providers import (
    GROQ_DEFAULT_MODEL,
    HOSTED_CHUNK_WORDS,
    HOSTED_DEMO_COLLECTION,
    HOSTED_OVERLAP_WORDS,
    count_collection_jobs,
    ensure_demo_jsonl,
    ensure_hosted_demo_index,
    get_ollama_embed_fn,
    get_onnx_minilm_embed_fn,
    make_groq_chat_fn,
    resolve_groq_key,
    retrieve_from_collection,
    sanitize_answer_markdown,
)
from rag import CHAT_MODEL, COLLECTION_NAME, DB_PATH, ROOT
from rag_evidence import EvidenceAnswer, generate_answer

st.set_page_config(page_title="Job Description RAG", layout="centered")


@st.cache_resource(show_spinner=False)
def _get_hosted_embed_fn():
    return get_onnx_minilm_embed_fn()


@st.cache_resource(show_spinner=False)
def _init_hosted_demo() -> int:
    jobs_path = ensure_demo_jsonl(ROOT / "data")
    embed = _get_hosted_embed_fn()
    return ensure_hosted_demo_index(db_path=DB_PATH, jobs_path=jobs_path, embed_fn=embed)


if "visitor_session_id" not in st.session_state:
    st.session_state["visitor_session_id"] = uuid.uuid4().hex[:12]

groq_key = resolve_groq_key(getattr(st, "secrets", None))

with st.sidebar:
    st.header("Settings")
    mode_options = ["Hosted (Groq API)", "Local (Ollama)"]
    default_mode_idx = 0 if groq_key else 1
    mode = st.radio("Inference & Embedding Mode", mode_options, index=default_mode_idx)
    is_hosted = mode == "Hosted (Groq API)"

    corpus_choice = st.radio("Active Corpus", ["Demo job descriptions", "My custom descriptions"])
    use_custom = corpus_choice == "My custom descriptions"

    if is_hosted:
        st.caption(f"Model: `{GROQ_DEFAULT_MODEL}` | Embeddings: `all-MiniLM-L6-v2` (CPU)")
        st.info(
            "Privacy notice: Hosted mode sends your question and top retrieved passages to Groq's API. "
            "Custom uploads stay isolated to this browser session and may not persist across restarts."
        )
        active_custom_col = session_collection_name(st.session_state["visitor_session_id"])
        active_demo_col = HOSTED_DEMO_COLLECTION
        embed_fn = _get_hosted_embed_fn()
        query_prefix = ""
        chunk_words, overlap_words = HOSTED_CHUNK_WORDS, HOSTED_OVERLAP_WORDS
    else:
        st.caption(f"Model: `{CHAT_MODEL}` | Embeddings: `nomic-embed-text` (Local)")
        active_custom_col = CUSTOM_COLLECTION
        active_demo_col = COLLECTION_NAME
        embed_fn = get_ollama_embed_fn()
        query_prefix = "search_query: "
        chunk_words, overlap_words = 220, 40

    st.divider()
    st.subheader("Add Custom Job Description")
    with st.form("custom_job_form", clear_on_submit=True):
        c_title = st.text_input("Job title", max_chars=200, placeholder="e.g. Working Student - NLP")
        c_url = st.text_input("Source URL (optional, metadata only)", max_chars=500)
        c_file = st.file_uploader("Upload .txt file (optional)", type=["txt"])
        c_text = st.text_area("Or paste job description", height=140)
        add_btn = st.form_submit_button("Add to my descriptions")

    if add_btn:
        raw_text = c_text
        if c_file is not None:
            if c_file.size > 200_000:
                st.error("Uploaded .txt file exceeds 200 KB limit.")
                raw_text = ""
            else:
                raw_text = c_file.getvalue().decode("utf-8", errors="replace")
        if raw_text.strip():
            try:
                jid = add_custom_job(
                    c_title,
                    raw_text,
                    c_url,
                    db_path=DB_PATH,
                    collection_name=active_custom_col,
                    embed_fn=embed_fn,
                    chunk_words=chunk_words,
                    overlap_words=overlap_words,
                )
                st.success(f"Saved custom job ({jid}).")
            except Exception as err:
                st.error(f"Could not add job: {err}")
        elif c_file is not None:
            st.warning("Uploaded .txt file is empty.")
        else:
            st.warning("Paste a description or upload a .txt file.")

    custom_jobs = list_custom_jobs(db_path=DB_PATH, collection_name=active_custom_col)
    if custom_jobs:
        st.caption(f"Saved in this workspace: {len(custom_jobs)}")
        for job in custom_jobs:
            col1, col2 = st.columns([4, 1])
            col1.write(f"- {job['title']}")
            if col2.button("Del", key=f"del_{job['id']}"):
                delete_custom_job(job["id"], db_path=DB_PATH, collection_name=active_custom_col)
                st.rerun()
        if st.button("Clear all custom descriptions"):
            clear_custom_jobs(db_path=DB_PATH, collection_name=active_custom_col)
            st.rerun()

if is_hosted and not use_custom:
    try:
        with st.spinner("Preparing hosted demo index..."):
            _init_hosted_demo()
    except Exception as init_err:
        st.warning(f"Could not initialize hosted demo index: {init_err}")

active_col = active_custom_col if use_custom else active_demo_col
active_count = count_collection_jobs(db_path=DB_PATH, collection_name=active_col)

st.title("Job Description RAG")
corpus_label = "my custom descriptions" if use_custom else "saved demo job descriptions"
st.caption(f"Ask questions about {active_count} {corpus_label} | Retrieval: Hybrid (Dense + BM25 RRF)")

with st.form("question_form"):
    question = st.text_input("Your question", placeholder="Include the role title when asking about a job.")
    submitted = st.form_submit_button("Ask")

if submitted:
    st.session_state.pop("last_evidence_result", None)
    if not question.strip():
        st.warning("Enter a question first.")
    elif is_hosted and not groq_key:
        st.error("GROQ_API_KEY is not configured. Set it in environment or Streamlit secrets, or switch to Local (Ollama).")
    elif use_custom and active_count == 0:
        st.warning("Your custom descriptions workspace is empty. Add a job in the sidebar first.")
    else:
        start, passages = time.perf_counter(), []
        try:
            with st.spinner("Searching (Hybrid RRF) and selecting evidence..."):
                passages = retrieve_from_collection(
                    question.strip(),
                    db_path=DB_PATH,
                    collection_name=active_col,
                    embed_fn=embed_fn,
                    top_k=3,
                    hybrid=True,
                    query_prefix=query_prefix,
                )
                chat_fn = make_groq_chat_fn(groq_key) if is_hosted else None
                response = generate_answer(question.strip(), passages, chat_fn=chat_fn)
        except Exception as error:
            response = EvidenceAnswer(
                "service_error",
                "The model request could not be completed.",
                diagnostics=[{"reason": f"{type(error).__name__}: {error}"}],
            )
        st.session_state["last_evidence_result"] = {
            "question": question.strip(),
            "response": response.to_dict(),
            "passages": passages,
            "seconds": time.perf_counter() - start,
            "mode": mode,
        }

result = st.session_state.get("last_evidence_result")
if result:
    response = result["response"]
    st.subheader("Answer")
    st.caption(f"{result['question']} ({result['mode']})")
    if response["status"] == "answered":
        st.markdown(sanitize_answer_markdown(response["answer"]))
        st.caption("References: " + ", ".join(response["source_ids"]))
    elif response["status"] in {"insufficient_evidence", "no_context"}:
        st.write(response["answer"])
    elif response["status"] == "service_error":
        reason = (response.get("diagnostics") or [{}])[0].get("reason", "")
        if "429" in reason or "timed out" in reason.lower() or "401" in reason:
            st.error(reason)
        else:
            st.error(response["answer"] + " Check your active model service (Ollama or Groq) and index.")
    else:
        st.warning(response["answer"])

    st.subheader("Sources")
    if response["evidence"]:
        st.caption("Yellow marks the supporting text selected by the model.")
    for passage in result["passages"]:
        selected = [span for span in response["evidence"] if span["chunk_id"] == passage["chunk_id"]]
        with st.expander(f"{passage['chunk_id']} | {passage['metadata']['title']}", expanded=bool(selected)):
            st.html(render_highlights(passage["text"], selected))
    if not result["passages"]:
        st.write("No passages are available.")
    with st.expander("Run details"):
        st.write(f"Time: {result['seconds']:.1f} seconds")
        st.write(f"Status: {response['status']}")
        st.write(f"Selected spans: {len(response['evidence'])}")
        if response["status"] in {"validation_failed", "service_error"}:
            st.json(response["diagnostics"])
