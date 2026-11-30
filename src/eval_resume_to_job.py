"""Resume -> job retrieval test using weak category labels, with bootstrap confidence intervals.

For each held-out Kaggle resume (the 20% Joseph's model never trained on), retrieve the top-k labeled job
postings and measure how often the job's (weak, title-rule) category equals the resume's Kaggle category.
Both label sets are noisy, so read this as a rough guide. Human ratings (src/score_judgments.py) are the
more trustworthy test.

    .venv/bin/python src/eval_resume_to_job.py [--boot 10000]

Needs data/job_embeddings_<tag>.npy for each model (src/embed_jobs.py).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
MODELS = {  # name: (model id, embedding tag)
    "Base MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
    "Our first model": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
}
K = 10


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def boot_ci(x, idx):
    """95% bootstrap interval of the mean of x, resampling resumes with the index matrix idx."""
    m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])


def fmt(x, ci):
    return f"{x * 100:.0f}% ({ci[0] * 100:.0f}-{ci[1] * 100:.0f})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=10000, help="bootstrap resamples")
    args = ap.parse_args()

    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    keep = jobs["category"].notna().to_numpy()
    job_cat = jobs.loc[keep, "category"].to_numpy()

    res = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                      usecols=["Resume_str", "Category"]).dropna(subset=["Resume_str", "Category"])
    # Joseph trained on 80% of these resumes. Score only the unseen 20%, using his exact split.
    _, res = train_test_split(res, test_size=0.2, random_state=42, stratify=res["Category"])
    texts = res["Resume_str"].map(clean).tolist()
    res_cat = res["Category"].to_numpy()
    n = len(res)

    prior = pd.Series(job_cat).value_counts(normalize=True)
    chance = float(np.mean([prior.get(c, 0.0) for c in res_cat]))
    print(f"{n} held-out resumes, {keep.sum():,} labeled jobs. Chance precision ~ {chance:.1%}\n")

    # Per-resume metrics for each model
    per = {}
    for name, (mid, tag) in MODELS.items():
        emb = np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")[keep]
        model = SentenceTransformer(mid)
        model.max_seq_length = 256
        q = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        top = np.argsort(-(q @ emb.T), axis=1)[:, :K]
        match = job_cat[top] == res_cat[:, None]
        per[name] = {"P@1": match[:, 0].astype(float), "P@5": match[:, :5].mean(1),
                     "P@10": match.mean(1), "Hit@10": match.any(1).astype(float)}

    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(args.boot, n))
    names = list(MODELS)
    base, ours = names[0], names[1]

    print(f"Overall, mean with 95% bootstrap interval ({args.boot:,} resamples of resumes):")
    rows = {}
    for m in names:
        rows[m] = {k: fmt(v.mean(), boot_ci(v, idx)) for k, v in per[m].items()}
    print(pd.DataFrame(rows).T.to_string(), "\n")

    print(f"Difference, {ours} minus {base} (paired, same resamples):")
    for k in per[base]:
        d = per[ours][k] - per[base][k]
        lo, hi = boot_ci(d, idx)
        sig = "clear gain" if lo > 0 else ("clear loss" if hi < 0 else "not clearly different")
        print(f"  {k:<7} {d.mean() * 100:+.1f} points  (95% interval {lo * 100:+.1f} to {hi * 100:+.1f})  {sig}")

    is_it = res_cat == "INFORMATION-TECHNOLOGY"
    idx_it = rng.integers(0, int(is_it.sum()), size=(args.boot, int(is_it.sum())))
    print(f"\nIT resumes only (n={int(is_it.sum())}), P@10:")
    for m in names:
        v = per[m]["P@10"][is_it]
        print(f"  {m:<16} {fmt(v.mean(), boot_ci(v, idx_it))}")

    print("\nPer resume category, P@10 (small n means wide uncertainty):")
    cat_rows = []
    for c in sorted(set(res_cat)):
        sel = res_cat == c
        cat_rows.append({"category": c, "n": int(sel.sum()),
                         "base": per[base]["P@10"][sel].mean(), "ours": per[ours]["P@10"][sel].mean()})
    cdf = pd.DataFrame(cat_rows)
    cdf["change"] = cdf["ours"] - cdf["base"]
    cdf = cdf.sort_values("change")
    for col in ("base", "ours", "change"):
        cdf[col] = (cdf[col] * 100).round(0).astype(int).astype(str) + "%"
    print(cdf.to_string(index=False))
