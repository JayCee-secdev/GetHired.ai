"""Score the models from the human ratings.

    .venv/bin/python src/score_judgments.py [--ratings data/eval/ratings] [--key data/eval/key.csv]

Reads every ratings_<judge>.csv (columns judge,pair_id,score with score 0/1/2), averages the judges
per pair, and reports per model: P@5, P@10 (relevant = average score >= 1), MRR, nDCG@10 (graded
gain = average score), plus judge agreement. Pairs a model did not retrieve in its top-k are not part
of its ranking.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parent.parent


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def metrics_for(model, key, avg):
    rows = []
    for rid, grp in key.groupby("resume_id"):
        g = grp[pd.to_numeric(grp[f"{model}_rank"], errors="coerce").notna()].copy()
        g["rank"] = g[f"{model}_rank"].astype(int)
        g = g.sort_values("rank")
        scores = [avg.get(p) for p in g["pair_id"]]
        if any(s is None for s in scores):
            continue  # skip resumes that are not fully judged
        pool_scores = sorted((avg[p] for p in grp["pair_id"]), reverse=True)
        rel = [s >= 1 for s in scores]
        first = next((i + 1 for i, r in enumerate(rel) if r), None)
        ideal = dcg(pool_scores[:10])
        rows.append({
            "resume_id": rid, "is_tech": bool(grp["is_tech_resume"].iloc[0]),
            "P@5": np.mean(rel[:5]), "P@10": np.mean(rel[:10]),
            "MRR": 1 / first if first else 0.0,
            "nDCG@10": dcg(scores[:10]) / ideal if ideal > 0 else np.nan,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", default=str(ROOT / "data" / "eval" / "ratings"))
    ap.add_argument("--key", default=str(ROOT / "data" / "eval" / "key.csv"))
    args = ap.parse_args()

    key = pd.read_csv(args.key)
    frames = [pd.read_csv(f) for f in sorted(Path(args.ratings).glob("*.csv"))]
    if not frames:
        raise SystemExit(f"No ratings CSVs found in {args.ratings}")
    ratings = pd.concat(frames, ignore_index=True)
    ratings = ratings[ratings["pair_id"].isin(key["pair_id"])]
    print(f"{ratings['judge'].nunique()} judges, {len(ratings):,} ratings, "
          f"{ratings['pair_id'].nunique():,} of {len(key):,} pairs rated\n")

    avg = ratings.groupby("pair_id")["score"].mean().to_dict()

    # Agreement between the first two judges on each pair
    two = ratings.groupby("pair_id").filter(lambda d: d["judge"].nunique() >= 2)
    if len(two):
        a = two.groupby("pair_id").apply(lambda d: d.sort_values("judge")["score"].iloc[:2].tolist(),
                                         include_groups=False)
        a1, a2 = zip(*a)
        print(f"Judge agreement on {len(a)} pairs: exact {np.mean(np.array(a1) == np.array(a2)):.0%}, "
              f"weighted kappa {cohen_kappa_score(a1, a2, weights='linear'):.2f}\n")

    models = [c[:-5] for c in key.columns if c.endswith("_rank")]
    out = {}
    for m in models:
        df = metrics_for(m, key, avg)
        out[m] = df
    n_res = len(next(iter(out.values())))
    print(f"Fully judged resumes: {n_res}\n")
    for label, sel in [("All resumes", None), ("Tech resumes", True), ("Other resumes", False)]:
        rows = {}
        for m, df in out.items():
            d = df if sel is None else df[df["is_tech"] == sel]
            if len(d):
                rows[m] = {"resumes": len(d), **d[["P@5", "P@10", "MRR", "nDCG@10"]].mean().round(3).to_dict()}
        if rows:
            print(label)
            print(pd.DataFrame(rows).T.to_string(), "\n")
