"""GetHired.ai web prototype (stage 1: embedding retrieval).

Paste a resume or upload a PDF, get ranked job postings with similarity, matched skills
and skills to add. Run from the project folder:

    .venv/bin/streamlit run app.py

Needs data/job_embeddings_<tag>.npy (src/embed_jobs.py) and data/jobs_labeled.parquet.
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from recommend import skills_in  # noqa: E402

MODELS = {
    "Base MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
    "Our first model (resume-tuned)": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
}

st.set_page_config(page_title="GetHired.ai", page_icon="💼", layout="wide")


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_id: str):
    m = SentenceTransformer(model_id)
    m.max_seq_length = 256
    return m


@st.cache_data(show_spinner="Loading job postings...")
def load_jobs():
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    tech_ids = set(pd.read_parquet(ROOT / "data" / "jobs_tech.parquet", columns=["job_id"])["job_id"])
    return jobs, jobs["job_id"].isin(tech_ids).to_numpy()


@st.cache_resource(show_spinner="Loading job vectors...")
def load_embeddings(tag: str):
    return np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")


def pdf_to_text(file) -> str:
    reader = PdfReader(io.BytesIO(file.read()))
    return "\n".join((p.extract_text() or "") for p in reader.pages).strip()


def fmt(v, default="Not listed"):
    return default if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


st.title("GetHired.ai")
st.caption("Find the jobs that fit your resume. Prototype: stage 1 retrieval over 100,000+ postings.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODELS))
    tech_only = st.checkbox("Tech roles only", value=True)
    k = st.slider("Number of jobs", 5, 20, 10)
    st.markdown("**Similarity** is cosine similarity between your resume and the posting. "
                "It ranks jobs but is not yet a fit score.")

tab_paste, tab_pdf = st.tabs(["Paste resume", "Upload PDF"])
resume = ""
with tab_paste:
    pasted = st.text_area("Resume text", height=260,
                          placeholder="Paste your resume here...")
with tab_pdf:
    pdf = st.file_uploader("Resume PDF", type=["pdf"])

if st.button("Find jobs", type="primary"):
    resume = pasted.strip()
    if not resume and pdf is not None:
        resume = pdf_to_text(pdf)
        if not resume:
            st.warning("Could not read text from this PDF (it may be a scanned image). Paste the text instead.")
    if not resume:
        st.warning("Add your resume first.")
    else:
        model_id, tag = MODELS[model_name]
        jobs, is_tech = load_jobs()
        emb = load_embeddings(tag)
        model = load_model(model_id)

        t0 = time.perf_counter()
        q = model.encode(resume, normalize_embeddings=True)
        scores = emb @ q
        if tech_only:
            scores = np.where(is_tech, scores, -1.0)
        top = np.argsort(-scores)[:k]
        ms = (time.perf_counter() - t0) * 1000

        st.success(f"Top {k} of {int(is_tech.sum() if tech_only else len(jobs)):,} jobs in {ms:.0f} ms")
        have = skills_in(resume)
        for rank, i in enumerate(top, 1):
            r = jobs.iloc[i]
            need = skills_in(str(r["description"]))
            with st.container(border=True):
                c1, c2 = st.columns([5, 1])
                c1.subheader(f"{rank}. {r['title']}")
                c1.caption(f"{fmt(r['company_name'], 'Company not listed')} · {fmt(r['location'])} · "
                           f"{fmt(r['formatted_experience_level'], 'Level not listed')}")
                c2.metric("Similarity", f"{scores[i]:.2f}")
                m1, m2 = st.columns(2)
                m1.markdown("**Skills you match:** " + (", ".join(sorted(have & need)) or "none found"))
                m2.markdown("**Skills to add:** " + (", ".join(sorted(need - have)) or "none found"))
                if isinstance(r["job_posting_url"], str):
                    st.link_button("View posting", r["job_posting_url"])
