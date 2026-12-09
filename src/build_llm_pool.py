"""Build the blind judging pool for the Claude (LLM-as-judge) evaluation.

Uses the same 40 held-out resumes as the human pages (data/eval/key.csv), takes each model's top-10
jobs over ALL postings, merges and shuffles them, and writes:
  * data/eval/key_llm.csv            which model ranked each pair where (never shown to the judge)
  * data/eval/llm/batch_<n>.json     blind batches for the judges: resume text + job title/description,
                                     with pair ids only (no model names, no ranks)

    .venv/bin/python src/build_llm_pool.py [--per-batch 10]
Score afterwards with: src/score_judgments.py --key data/eval/key_llm.csv --ratings data/eval/llm_ratings
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"base": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
          "first": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
          "v2": (str(ROOT / "models" / "v2"), "v2")}
K = 10


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-batch", type=int, default=10)
    args = ap.parse_args()

    old = pd.read_csv(ROOT / "data" / "eval" / "key.csv")
    meta = old.groupby("resume_id").agg(is_tech=("is_tech_resume", "first"),
                                        cat=("resume_category", "first"))
    res = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                      usecols=["ID", "Resume_str"]).set_index("ID")
    ids = list(meta.index)
    texts = [clean(res.loc[i, "Resume_str"]) for i in ids]
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")

    ranks = {}
    for name, (mid, tag) in MODELS.items():
        emb = np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")
        m = SentenceTransformer(mid)
        m.max_seq_length = 256
        q = m.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        ranks[name] = np.argsort(-(q @ emb.T), axis=1)[:, :K]

    rng = np.random.default_rng(11)
    key_rows, items = [], []
    for i, rid in enumerate(ids):
        pool = sorted({int(j) for m in ranks for j in ranks[m][i]})
        rng.shuffle(pool)
        job_list = []
        for j in pool:
            pid = f"{rid}_{jobs.iloc[j]['job_id']}"
            kr = {"pair_id": pid, "resume_id": rid, "job_id": jobs.iloc[j]["job_id"],
                  "is_tech_resume": bool(meta.loc[rid, "is_tech"]), "resume_category": meta.loc[rid, "cat"]}
            for m in ranks:
                hit = np.where(ranks[m][i] == j)[0]
                kr[f"{m}_rank"] = int(hit[0]) + 1 if len(hit) else ""
            key_rows.append(kr)
            job_list.append({"pair_id": pid, "title": clean(jobs.iloc[j]["title"]),
                             "description": clean(jobs.iloc[j]["description"])[:1000]})
        items.append({"resume": texts[i][:4000], "jobs": job_list})
    pd.DataFrame(key_rows).to_csv(ROOT / "data" / "eval" / "key_llm.csv", index=False)

    out = ROOT / "data" / "eval" / "llm"
    out.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(items))
    for b in range(0, len(items), args.per_batch):
        batch = [items[k] for k in order[b:b + args.per_batch]]
        (out / f"batch_{b // args.per_batch + 1}.json").write_text(json.dumps(batch, indent=1))
    print(f"{len(ids)} resumes, {len(key_rows)} pairs, "
          f"{(len(items) + args.per_batch - 1) // args.per_batch} batches in {out}")
