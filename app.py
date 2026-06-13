"""
Streamlit UI — RAG Hallucination Detection System
Run with: streamlit run app.py
"""

import os
import sys
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from dotenv import load_dotenv
load_dotenv()

from ingestion import ingest_files
from embeddings import build_vectorstore, save_vectorstore, load_vectorstore
from pipeline import run_pipeline

# --- Page Config ---
st.set_page_config(
    page_title="RAG Hallucination Detector",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 RAG Framework — Hallucination Detection & Trust Verification")
st.caption("Upload documents, ask questions, and get trust-scored answers.")

# --- Sidebar: Document Upload ---
with st.sidebar:
    st.header("📂 Document Ingestion")
    uploaded_files = st.file_uploader(
        "Upload PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True
    )

    chunk_size = st.slider("Chunk size", 200, 1000, 500, step=50)
    chunk_overlap = st.slider("Chunk overlap", 0, 200, 50, step=10)
    top_k = st.slider("Top-K retrieval", 1, 10, 5)
    trust_threshold = st.slider("Trust threshold", 0.1, 1.0, 0.55, step=0.05)

    if st.button("⚙️ Build Knowledge Base", use_container_width=True):
        if not uploaded_files:
            st.warning("Please upload at least one file.")
        else:
            # Save files temporarily
            tmp_paths = []
            os.makedirs("tmp_uploads", exist_ok=True)
            for f in uploaded_files:
                path = f"tmp_uploads/{f.name}"
                with open(path, "wb") as out:
                    out.write(f.read())
                tmp_paths.append(path)

            with st.spinner("Ingesting and embedding documents..."):
                chunks = ingest_files(tmp_paths, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                db = build_vectorstore(chunks)
                save_vectorstore(db)
                st.session_state["vectorstore"] = db
                st.session_state["num_chunks"] = len(chunks)

            st.success(f"✅ Knowledge base built! {len(chunks)} chunks indexed.")

    # Load existing vectorstore
    if st.button("📥 Load Existing Knowledge Base", use_container_width=True):
        try:
            db = load_vectorstore()
            st.session_state["vectorstore"] = db
            st.success("✅ Vectorstore loaded.")
        except Exception as e:
            st.error(f"Could not load vectorstore: {e}")

# --- Main: Query Interface ---
st.divider()
col1, col2 = st.columns([2, 1])

with col1:
    question = st.text_area("💬 Ask a question:", placeholder="What is the main topic of the document?", height=100)
    run_btn = st.button("🚀 Get Answer", use_container_width=True, type="primary")

with col2:
    st.info("**How it works:**\n\n1. Your question is embedded\n2. Relevant chunks are retrieved\n3. LLM generates an answer\n4. NLI + Similarity verify the answer\n5. Low-confidence answers are corrected")

if run_btn:
    if "vectorstore" not in st.session_state:
        st.error("Please build or load a knowledge base first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    elif not os.getenv("OPENAI_API_KEY"):
        st.error("OPENAI_API_KEY not found. Add it to your .env file.")
    else:
        with st.spinner("Thinking..."):
            result = run_pipeline(
                question=question,
                vectorstore=st.session_state["vectorstore"],
                k=top_k,
                trust_threshold=trust_threshold
            )

        # --- Response ---
        st.subheader("📝 Answer")
        if result["corrected"]:
            st.warning("⚠️ Initial response had low trust — this is the auto-corrected answer.")
        st.write(result["response"])

        # --- Trust Metrics ---
        st.subheader("📊 Trust Metrics")
        metrics = result["trust_metrics"]
        score = metrics["trust_score"]
        verdict = metrics["verdict"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trust Score", f"{score:.3f}", delta=f"threshold: {metrics['threshold']}")
        m2.metric("Entailment Score", f"{metrics['entailment_score']:.3f}")
        m3.metric("Similarity Score", f"{metrics['similarity_score']:.3f}")
        m4.metric("Verdict", "✅ Trusted" if verdict == "trusted" else "❌ Hallucinated")

        # Trust bar
        bar_color = "green" if score >= metrics["threshold"] else "red"
        st.markdown(f"**Trust level:** :{bar_color}[{'█' * int(score * 20)}{'░' * (20 - int(score * 20))}] {score:.1%}")

        # --- Sources ---
        with st.expander("📄 Retrieved Source Chunks"):
            for i, src in enumerate(result["sources"], 1):
                st.markdown(f"**Chunk {i}:**")
                st.text(src[:500] + ("..." if len(src) > 500 else ""))
                st.divider()
