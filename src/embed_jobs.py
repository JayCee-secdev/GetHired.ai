"""Embed every job posting (title + description) and save the vectors.

    .venv/bin/python src/embed_jobs.py                       # base MiniLM
    .venv/bin/python src/embed_jobs.py --model JosephGabrie/resume-bi-encoder-minilm-v1 --tag joseph

Writes data/job_embeddings_<tag>.npy (rows align with data/jobs_labeled.parquet).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()

    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    texts = (jobs["title"] + ". " + jobs["description"]).tolist()
    model = SentenceTransformer(args.model)
    model.max_seq_length = 256
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=True, convert_to_numpy=True)
    out = ROOT / "data" / f"job_embeddings_{args.tag}.npy"
    np.save(out, emb.astype("float32"))
    print(f"Saved {emb.shape} to {out}")
