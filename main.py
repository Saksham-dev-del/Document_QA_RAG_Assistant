import os
import time
import shutil
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from app.config import UPLOAD_DIR, VECTOR_DIR, OPENAI_API_KEY
from app.document_loader import load_documents
from app.rag_engine import create_vectorstore, save_vectorstore, load_vectorstore, answer_question, summarize_documents

load_dotenv()

st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800;900&display=swap');

:root {
  --bg: #060816;
  --card: rgba(15, 23, 42, 0.74);
  --muted: #94a3b8;
  --text: #f8fafc;
  --cyan: #67e8f9;
  --violet: #a78bfa;
  --pink: #fb7185;
  --green: #86efac;
}

html, body, [class*="css"] {
  font-family: 'Inter', sans-serif;
}

.stApp {
  color: var(--text);
  background:
    radial-gradient(circle at 12% 8%, rgba(103, 232, 249, 0.20), transparent 30%),
    radial-gradient(circle at 84% 4%, rgba(167, 139, 250, 0.20), transparent 28%),
    radial-gradient(circle at 50% 90%, rgba(251, 113, 133, 0.12), transparent 30%),
    linear-gradient(135deg, #050816 0%, #0f172a 48%, #12091f 100%);
}

.main .block-container {
  padding-top: 2rem;
  max-width: 1280px;
}

.hero {
  position: relative;
  overflow: hidden;
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: linear-gradient(135deg, rgba(15, 23, 42, 0.72), rgba(30, 41, 59, 0.44));
  backdrop-filter: blur(24px);
  border-radius: 34px;
  padding: 34px;
  box-shadow: 0 28px 90px rgba(2, 6, 23, 0.35);
}

.hero:before {
  content: "";
  position: absolute;
  width: 300px;
  height: 300px;
  right: -80px;
  top: -100px;
  border-radius: 999px;
  background: linear-gradient(135deg, rgba(103,232,249,.38), rgba(167,139,250,.28));
  filter: blur(26px);
  animation: floatBlob 8s ease-in-out infinite;
}

.hero:after {
  content: "";
  position: absolute;
  inset: 0;
  background: linear-gradient(110deg, transparent 0%, rgba(255,255,255,.06) 42%, transparent 64%);
  transform: translateX(-100%);
  animation: shimmer 5s ease-in-out infinite;
}

@keyframes shimmer { 0%, 30% { transform: translateX(-100%); } 70%, 100% { transform: translateX(120%); } }
@keyframes floatBlob { 0%, 100% { transform: translate(0,0) scale(1); } 50% { transform: translate(-35px, 28px) scale(1.08); } }

.badge {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  color: #bae6fd;
  background: rgba(8, 47, 73, 0.58);
  border: 1px solid rgba(103, 232, 249, 0.24);
  border-radius: 999px;
  padding: 9px 14px;
  font-weight: 800;
  font-size: 13px;
}

.hero h1 {
  position: relative;
  z-index: 1;
  font-size: clamp(2.4rem, 5vw, 5rem);
  line-height: .95;
  letter-spacing: -0.07em;
  margin: 22px 0 16px;
  font-weight: 900;
}

.gradient-text {
  color: transparent;
  background: linear-gradient(90deg, var(--cyan), var(--violet), var(--pink));
  -webkit-background-clip: text;
  background-clip: text;
}

.hero p {
  position: relative;
  z-index: 1;
  color: #cbd5e1;
  font-size: 1.05rem;
  line-height: 1.7;
  max-width: 820px;
}

.metric-card, .glass-card, .source-card {
  border: 1px solid rgba(148, 163, 184, 0.18);
  background: linear-gradient(180deg, rgba(15, 23, 42, 0.76), rgba(15, 23, 42, 0.42));
  border-radius: 24px;
  padding: 20px;
  box-shadow: 0 22px 70px rgba(2, 6, 23, 0.28);
  transition: transform .22s ease, border-color .22s ease, box-shadow .22s ease;
}

.metric-card:hover, .source-card:hover {
  transform: translateY(-4px);
  border-color: rgba(103, 232, 249, 0.34);
  box-shadow: 0 25px 80px rgba(14, 165, 233, 0.12);
}

.metric-card span {
  color: var(--muted);
  font-size: 13px;
}

.metric-card b {
  display: block;
  font-size: 32px;
  margin-top: 8px;
}

.step-title {
  font-size: 22px;
  font-weight: 900;
  letter-spacing: -0.03em;
  margin: 18px 0 8px;
}

.answer-box {
  border: 1px solid rgba(134, 239, 172, 0.22);
  background: linear-gradient(180deg, rgba(20, 83, 45, .28), rgba(15, 23, 42, .62));
  border-radius: 26px;
  padding: 24px;
  line-height: 1.75;
  box-shadow: 0 24px 80px rgba(22, 163, 74, 0.10);
  animation: riseIn .45s ease both;
}

@keyframes riseIn { from { opacity: 0; transform: translateY(16px) scale(.98); } to { opacity: 1; transform: translateY(0) scale(1); } }

.source-card {
  margin-bottom: 12px;
  color: #dbeafe;
}

.source-card b {
  color: var(--cyan);
}

.source-card p {
  color: #cbd5e1;
  line-height: 1.55;
}

.stButton>button {
  border: 0 !important;
  border-radius: 16px !important;
  padding: .72rem 1.1rem !important;
  color: #020617 !important;
  font-weight: 900 !important;
  background: linear-gradient(135deg, #67e8f9, #a78bfa, #fda4af) !important;
  box-shadow: 0 20px 50px rgba(167, 139, 250, 0.22) !important;
  transition: transform .18s ease, filter .18s ease !important;
}

.stButton>button:hover {
  transform: translateY(-2px);
  filter: brightness(1.06);
}

[data-testid="stSidebar"] {
  background: rgba(2, 6, 23, 0.75);
  border-right: 1px solid rgba(148, 163, 184, .16);
}

.stTextInput input, .stTextArea textarea {
  border-radius: 16px !important;
  border: 1px solid rgba(148, 163, 184, 0.22) !important;
  background: rgba(2, 6, 23, 0.52) !important;
  color: #f8fafc !important;
}

.uploadedFile {
  border-radius: 16px !important;
}

.footer-note {
  color: #94a3b8;
  text-align: center;
  margin-top: 30px;
  font-size: 13px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

if "indexed" not in st.session_state:
    st.session_state.indexed = False
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vectorstore_name" not in st.session_state:
    st.session_state.vectorstore_name = "default"


def reset_project():
    if UPLOAD_DIR.exists():
        shutil.rmtree(UPLOAD_DIR)
    if VECTOR_DIR.exists():
        shutil.rmtree(VECTOR_DIR)
    st.session_state.indexed = False
    st.session_state.chat_history = []
    st.success("Project reset successfully.")


with st.sidebar:
    st.markdown("## ⚙️ RAG Control Panel")
    st.caption("Upload PDFs/TXT, build FAISS index, then ask grounded questions.")

    api_status = "✅ Connected" if os.getenv("OPENAI_API_KEY") else "⚠️ Missing"
    st.markdown(f"**OpenAI API Key:** {api_status}")

    top_k = st.slider("Retrieved chunks", 2, 10, 5)
    st.divider()

    if st.button("🧹 Reset documents & vector DB"):
        reset_project()

    st.divider()
    st.markdown("### Demo Questions")
    st.markdown("""
- What is the main purpose of this document?
- Summarize the document in 5 bullet points.
- What technologies or methods are mentioned?
- What are the key limitations?
""")

st.markdown("""
<div class="hero">
  <div class="badge">📚 RAG System · LangChain · FAISS · OpenAI · Streamlit</div>
  <h1>Document Q&A Assistant <br><span class="gradient-text">Grounded Answers Only</span></h1>
  <p>
    Upload PDFs or text files, convert them into semantic chunks, index them with FAISS,
    and ask natural language questions. The assistant answers strictly from uploaded
    document context with source previews.
  </p>
</div>
""", unsafe_allow_html=True)

st.write("")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown('<div class="metric-card"><span>Pipeline</span><b>PDF → Chunks → FAISS</b></div>', unsafe_allow_html=True)
with col2:
    st.markdown('<div class="metric-card"><span>Answer Mode</span><b>Strict Context</b></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><span>UI</span><b>Smooth Streamlit</b></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([0.92, 1.08], gap="large")

with left:
    st.markdown('<div class="step-title">1. Upload Documents</div>', unsafe_allow_html=True)
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or MD files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        saved_paths = []
        for file in uploaded_files:
            safe_name = file.name.replace("/", "_").replace("\\", "_")
            target = UPLOAD_DIR / safe_name
            target.write_bytes(file.getbuffer())
            saved_paths.append(target)

        st.success(f"{len(saved_paths)} file(s) uploaded successfully.")

        if st.button("🚀 Build FAISS Vector Index", use_container_width=True):
            try:
                with st.spinner("Reading documents, creating chunks, and building FAISS index..."):
                    docs = load_documents(saved_paths)
                    if not docs:
                        st.error("No readable text found in uploaded documents.")
                    else:
                        vectorstore = create_vectorstore(docs)
                        save_vectorstore(vectorstore, st.session_state.vectorstore_name)
                        st.session_state.indexed = True
                        st.success(f"Indexed {len(docs)} document page(s)/file(s).")
            except Exception as exc:
                st.error(str(exc))

    st.markdown('<div class="step-title">2. Document Summary</div>', unsafe_allow_html=True)
    if st.button("✨ Generate Summary", use_container_width=True):
        try:
            with st.spinner("Generating grounded summary..."):
                vs = load_vectorstore(st.session_state.vectorstore_name)
                summary = summarize_documents(vs)
                st.markdown(f'<div class="answer-box">{summary}</div>', unsafe_allow_html=True)
        except Exception as exc:
            st.error(str(exc))

with right:
    st.markdown('<div class="step-title">3. Ask a Question</div>', unsafe_allow_html=True)
    question = st.text_area(
        "Question",
        placeholder="Ask anything from the uploaded documents...",
        height=120,
        label_visibility="collapsed",
    )

    ask = st.button("💬 Ask Document Assistant", use_container_width=True)

    if ask:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            try:
                with st.spinner("Retrieving relevant chunks and generating grounded answer..."):
                    vectorstore = load_vectorstore(st.session_state.vectorstore_name)
                    answer, sources = answer_question(vectorstore, question.strip(), k=top_k)
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources,
                    })
            except Exception as exc:
                st.error(str(exc))

    if st.session_state.chat_history:
        latest = st.session_state.chat_history[-1]
        st.markdown("#### Answer")
        st.markdown(f'<div class="answer-box">{latest["answer"]}</div>', unsafe_allow_html=True)

        st.markdown("#### Retrieved Sources")
        for source in latest["sources"]:
            st.markdown(
                f"""
                <div class="source-card">
                  <b>{source['source']}</b> · Page {source['page']}
                  <p>{source['preview']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

st.write("")
with st.expander("🕘 Chat History", expanded=False):
    if not st.session_state.chat_history:
        st.caption("No questions asked yet.")
    for item in reversed(st.session_state.chat_history):
        st.markdown(f"**Q:** {item['question']}")
        st.markdown(f"**A:** {item['answer']}")
        st.divider()

st.markdown('<div class="footer-note">Built as a portfolio-ready RAG project: LangChain + FAISS + OpenAI API + Streamlit.</div>', unsafe_allow_html=True)
