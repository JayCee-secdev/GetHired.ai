"""Speed and cost benchmark for stage 1 (embedding + vector search).

    .venv/bin/python src/benchmark_speed.py

Measures, on THIS machine: model load time, posting embedding throughput, single-resume encode latency,
brute-force search time over all postings, end-to-end latency and index size. State the hardware when you
report these; numbers on a Colab GPU or a server will differ.
"""
import platform
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "Base MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
    "Our first model": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
}


def chip():
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor() or platform.machine()


def timed(fn, reps):
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return statistics.median(out), float(np.percentile(out, 95))


if __name__ == "__main__":
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    tech_ids = set(pd.read_parquet(ROOT / "data" / "jobs_tech.parquet", columns=["job_id"])["job_id"])
    tech_mask = jobs["job_id"].isin(tech_ids).to_numpy()
    texts = (jobs["title"] + ". " + jobs["description"]).sample(2000, random_state=0).tolist()
    resume = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                         usecols=["Resume_str"])["Resume_str"].dropna().iloc[300]

    print(f"Machine: {chip()}, {platform.system()} {platform.release()}, torch {torch.__version__}")
    print(f"Postings: {len(jobs):,} (tech {int(tech_mask.sum()):,})\n")

    rows = []
    for name, (mid, tag) in MODELS.items():
        t = time.perf_counter()
        model = SentenceTransformer(mid)
        model.max_seq_length = 256
        load_s = time.perf_counter() - t

        model.encode(texts[:64], batch_size=64, show_progress_bar=False)  # warm-up
        t = time.perf_counter()
        model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        per_s = len(texts) / (time.perf_counter() - t)

        enc_med, enc_p95 = timed(lambda: model.encode(resume, normalize_embeddings=True), 50)

        t = time.perf_counter()
        emb = np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")
        idx_load_s = time.perf_counter() - t
        q = model.encode(resume, normalize_embeddings=True)

        def search(mask=None):
            s = emb @ q
            if mask is not None:
                s = np.where(mask, s, -1.0)
            top = np.argpartition(-s, 10)[:10]
            return top[np.argsort(-s[top])]

        s_all, _ = timed(search, 200)
        s_tech, _ = timed(lambda: search(tech_mask), 200)
        e2e, e2e_p95 = timed(lambda: search(tech_mask) if model.encode(resume, normalize_embeddings=True) is not None else None, 50)

        rows.append({
            "model": name, "device": str(model.device),
            "model load (s)": round(load_s, 2), "index load (s)": round(idx_load_s, 2),
            "index size (MB)": round(emb.nbytes / 1e6),
            "embed postings (per s)": round(per_s),
            "embed all postings (min)": round(len(jobs) / per_s / 60, 1),
            "resume encode (ms)": round(enc_med), "search all (ms)": round(s_all, 1),
            "search tech-only (ms)": round(s_tech, 1),
            "end-to-end (ms, median)": round(e2e), "end-to-end (ms, p95)": round(e2e_p95),
        })
    print(pd.DataFrame(rows).set_index("model").T.to_string())
    print("\nSearch is exact brute force (matrix product), no approximate index.")
