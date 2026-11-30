"""Compare the base MiniLM vs Joseph's resume bi-encoder on job postings.

Label-free tests on a random sample of postings (same 256-token limit for both):
  1. title -> description recall@k: does the job title retrieve its own description?
  2. kNN experience-level agreement: do nearest-neighbour postings share a level?
  3. Qualitative: top job titles for a sample resume snippet.

    .venv/bin/python src/compare_models.py [--n 2000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "base MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "Joseph resume-v1": "JosephGabrie/resume-bi-encoder-minilm-v1",
}
RESUME = (
    "Software Engineer with 3+ years of experience designing backend APIs and cloud "
    "infrastructure. Skills: Python, FastAPI, SQL, PostgreSQL, React, Docker, Kubernetes, AWS."
)


def evaluate(name, path, jobs):
    model = SentenceTransformer(path)
    model.max_seq_length = 256
    kw = dict(convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False, batch_size=32)
    desc = model.encode(jobs["description"].tolist(), **kw)
    title = model.encode(jobs["title"].tolist(), **kw)

    # 1. title -> own description (rank of the true description among all sampled ones)
    sims = util.cos_sim(title, desc)
    ranks = (sims > sims.diag().unsqueeze(1)).sum(1).cpu().numpy()  # 0 = top
    out = {f"title->desc R@{k}": float((ranks < k).mean()) for k in (1, 5, 10)}

    # 2. description kNN agreement on experience level (labeled rows only)
    dd = util.cos_sim(desc, desc).cpu().numpy()
    np.fill_diagonal(dd, -1)
    nn = dd.argmax(1)
    lvl = jobs["formatted_experience_level"].to_numpy()
    ok = pd.notna(lvl) & pd.notna(lvl[nn])
    out["kNN same experience level"] = float((lvl[ok] == lvl[nn][ok]).mean())

    # 3. qualitative
    q = model.encode(RESUME, **kw)
    top = util.semantic_search(q, desc, top_k=5)[0]
    out["_resume_top5"] = [(jobs.iloc[h["corpus_id"]]["title"], round(h["score"], 3)) for h in top]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    n = ap.parse_args().n
    jobs = pd.read_parquet(ROOT / "data" / "jobs_clean.parquet")
    jobs = jobs.sample(n, random_state=42).reset_index(drop=True)
    for name, path in MODELS.items():
        res = evaluate(name, path, jobs)
        print(f"\n=== {name} ===")
        for k, v in res.items():
            if k.startswith("_"):
                print("Top-5 jobs for sample SWE resume:")
                for t, s in v:
                    print(f"   {s:.3f}  {t}")
            else:
                print(f"{k:<28} {v:.3f}")
