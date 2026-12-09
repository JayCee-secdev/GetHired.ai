"""GetHired.ai web prototype: stage 1 embedding retrieval + stage 2 cross-encoder re-ranking.

Paste a resume or upload a PDF, get ranked job postings with a fit score, similarity, matched
skills and skills to add. Run from the project folder:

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
from recommend import load_cross_encoder, rerank, skills_in  # noqa: E402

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


@st.cache_resource(show_spinner="Loading fit-score model...")
def load_reranker():
    return load_cross_encoder()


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
st.caption("Find the jobs that fit your resume. Stage 1 searches 100,000+ postings; "
           "stage 2 reads your resume with each top job and re-ranks them by fit.")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Model", list(MODELS))
    tech_only = st.checkbox("Tech roles only", value=True)
    k = st.slider("Number of jobs", 5, 20, 10)
    use_rerank = st.checkbox("Re-rank by fit score (stage 2)", value=True)
    st.markdown("**Fit score** (0 to 100%): how well the job fits you, from a model that reads your "
                "resume and the posting together. **Similarity** (0 to 100%): how close the overall "
                "topic of the two texts is; it is used to find candidates fast.")

# ?demo=1 fills in a sample resume and runs once (for screenshots and live demos)
DEMO_RESUME = ("Software engineer with 4 years of Python, FastAPI and Django. Built REST microservices on "
               "AWS with Docker and Kubernetes, PostgreSQL and Redis. Set up CI/CD pipelines with GitHub "
               "Actions. B.S. Computer Science.")
demo = st.query_params.get("demo") == "1"

tab_paste, tab_pdf = st.tabs(["Paste resume", "Upload PDF"])
resume = ""
with tab_paste:
    pasted = st.text_area("Resume text", value=DEMO_RESUME if demo else "", height=260,
                          placeholder="Paste your resume here...")
with tab_pdf:
    pdf = st.file_uploader("Resume PDF", type=["pdf"])

if st.button("Find jobs", type="primary") or demo:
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
        fit, ce_ms = None, 0.0
        if use_rerank:
            ce, ce_name = load_reranker()
            t1 = time.perf_counter()
            top, fit = rerank(ce, resume, jobs, top)
            ce_ms = (time.perf_counter() - t1) * 1000

        n_pool = int(is_tech.sum() if tech_only else len(jobs))
        if use_rerank:
            st.success(f"Top {k} of {n_pool:,} jobs: search {ms:.0f} ms + fit re-ranking {ce_ms:.0f} ms "
                       f"({ce_name} cross-encoder)")
        else:
            st.success(f"Top {k} of {n_pool:,} jobs in {ms:.0f} ms")
        have = skills_in(resume)
        for rank, i in enumerate(top, 1):
            fit_i = None if fit is None else fit[rank - 1]
            r = jobs.iloc[i]
            need = skills_in(str(r["description"]))
            with st.container(border=True):
                c1, c2, c3 = st.columns([3, 1, 1])
                c1.subheader(f"{rank}. {r['title']}")
                c1.caption(f"{fmt(r['company_name'], 'Company not listed')} · {fmt(r['location'])} · "
                           f"{fmt(r['formatted_experience_level'], 'Level not listed')}")
                if fit_i is not None:
                    c2.metric("Fit score", f"{round(fit_i * 100)}%")
                c3.metric("Similarity", f"{round(max(scores[i], 0) * 100)}%")
                m1, m2 = st.columns(2)
                m1.markdown("**Skills you match:** " + (", ".join(sorted(have & need)) or "none found"))
                m2.markdown("**Skills to add:** " + (", ".join(sorted(need - have)) or "none found"))
                if isinstance(r["job_posting_url"], str):
                    st.link_button("View posting", r["job_posting_url"])
