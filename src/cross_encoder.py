"""Stage 2: re-rank the bi-encoder's candidates with a cross-encoder fit score.

A cross-encoder reads the resume and the job posting together (one transformer pass over both texts)
and outputs one fit score, instead of comparing two separate embeddings like the bi-encoder.

    .venv/bin/python src/cross_encoder.py [--folds 5] [--epochs 2]

Uses the Claude-judged pool (data/eval/key_llm.csv + data/eval/llm_ratings, the same blind texts the
judges saw in data/eval/llm/batch_*.json). For each of the 40 resumes the candidates are the pooled
top-10 jobs of the bi-encoders (~26 jobs, every one judged), so any re-ordering can be scored.

Rankers compared (P@5, P@10, MRR, nDCG@10, same definitions as score_judgments.py):
  * base bi-encoder              : base MiniLM's own top-10 (stage 1 only)
  * CE zero-shot, base top-10    : pretrained MS MARCO cross-encoder re-orders base's top-10
  * CE zero-shot, pool           : same cross-encoder picks the top-10 out of the whole pool
  * CE fine-tuned, pool          : cross-encoder fine-tuned on the judge scores, 5-fold by resume,
                                   so every resume is scored by a model that never saw it
Writes data/eval/cross_encoder_results.csv and data/eval/cross_encoder_scores.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import GroupKFold

from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                 CrossEncoderTrainingArguments)
from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "data" / "eval"
CE_START = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SEED = 42


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def rank_metrics(ranked_scores, pool_scores):
    """ranked_scores: judge averages (0-2) in the ranker's order; pool_scores: all candidates."""
    rel = [s >= 1 for s in ranked_scores]
    first = next((i + 1 for i, r in enumerate(rel) if r), None)
    ideal = dcg(sorted(pool_scores, reverse=True)[:10])
    return {"P@5": np.mean(rel[:5]), "P@10": np.mean(rel[:10]),
            "MRR": 1 / first if first else 0.0,
            "nDCG@10": dcg(ranked_scores[:10]) / ideal if ideal > 0 else np.nan}


def load_pairs():
    key = pd.read_csv(EVAL / "key_llm.csv")
    ratings = pd.concat([pd.read_csv(f) for f in sorted((EVAL / "llm_ratings").glob("*.csv"))])
    avg = ratings.groupby("pair_id")["score"].mean()
    text = {}
    for f in sorted((EVAL / "llm").glob("batch_*.json")):
        for item in json.loads(f.read_text()):
            for j in item["jobs"]:
                text[j["pair_id"]] = (item["resume"], f"{j['title']}. {j['description']}")
    key["judge"] = key["pair_id"].map(avg)
    key["resume_text"] = key["pair_id"].map(lambda p: text[p][0])
    key["job_text"] = key["pair_id"].map(lambda p: text[p][1])
    assert key["judge"].notna().all(), "some pooled pairs are not judged"
    return key


def evaluate(key, score_col, restrict_to_base=False):
    rows = []
    for rid, g in key.groupby("resume_id"):
        pool = g["judge"].tolist()
        c = g[g["base_rank"].notna()] if restrict_to_base else g
        ranked = c.sort_values(score_col, ascending=False)["judge"].tolist()
        rows.append({"resume_id": rid, "is_tech": bool(g["is_tech_resume"].iloc[0]),
                     **rank_metrics(ranked, pool)})
    return pd.DataFrame(rows)


def bootstrap_diff(a, b, col="P@10", n=10000):
    rng = np.random.default_rng(SEED)
    d = (a[col].to_numpy() - b[col].to_numpy())
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def finetune_fold(train_df, epochs, out_dir):
    model = CrossEncoder(CE_START, num_labels=1, max_length=512)
    ds = Dataset.from_dict({"resume": train_df["resume_text"].tolist(),
                            "job": train_df["job_text"].tolist(),
                            "label": (train_df["judge"] / 2.0).astype(float).tolist()})
    args = CrossEncoderTrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, per_device_train_batch_size=16,
        learning_rate=2e-5, warmup_ratio=0.1, seed=SEED, save_strategy="no",
        logging_steps=20, report_to="none")
    CrossEncoderTrainer(model=model, args=args, train_dataset=ds,
                        loss=BinaryCrossEntropyLoss(model)).train()
    return model


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--save-final", action="store_true",
                    help="skip the evaluation; fine-tune on ALL judged pairs and save to models/cross_encoder "
                         "for the app (its scores are then no longer a fair test on these 40 resumes)")
    args = ap.parse_args()

    key = load_pairs()
    if args.save_final:
        out = ROOT / "models" / "cross_encoder"
        finetune_fold(key, args.epochs, ROOT / "models" / "ce_tmp").save(str(out))
        print(f"Saved fine-tuned cross-encoder ({len(key):,} pairs) to {out}")
        raise SystemExit
    print(f"{key['resume_id'].nunique()} resumes, {len(key):,} judged pairs "
          f"(~{len(key) / key['resume_id'].nunique():.0f} candidates per resume)\n")
    pairs = list(zip(key["resume_text"], key["job_text"]))

    # Stage 1 alone: base bi-encoder rank (lower rank = better, so negate)
    key["s_base"] = -pd.to_numeric(key["base_rank"], errors="coerce").fillna(99)

    # Zero-shot pretrained cross-encoder (trained on MS MARCO web search, never on resumes)
    ce = CrossEncoder(CE_START, max_length=512)
    key["s_ce_zero"] = ce.predict(pairs, batch_size=32, show_progress_bar=True)

    # Fine-tuned on the judge scores, cross-validated by resume
    key["s_ce_ft"] = np.nan
    gkf = GroupKFold(n_splits=args.folds)
    for k, (tr, te) in enumerate(gkf.split(key, groups=key["resume_id"])):
        print(f"\nFold {k + 1}/{args.folds}: train {len(tr)} pairs, test {len(te)} pairs")
        m = finetune_fold(key.iloc[tr], args.epochs, ROOT / "models" / "ce_tmp")
        key.loc[key.index[te], "s_ce_ft"] = m.predict([pairs[i] for i in te], batch_size=32)

    results = {
        "Base bi-encoder (stage 1)": evaluate(key, "s_base", restrict_to_base=True),
        "CE zero-shot, re-rank base top-10": evaluate(key, "s_ce_zero", restrict_to_base=True),
        "CE zero-shot, pick from pool": evaluate(key, "s_ce_zero"),
        "CE fine-tuned, re-rank base top-10": evaluate(key, "s_ce_ft", restrict_to_base=True),
        "CE fine-tuned, pick from pool": evaluate(key, "s_ce_ft"),
    }
    cols = ["P@5", "P@10", "MRR", "nDCG@10"]
    rows = []
    for name, df in results.items():
        for subset, d in [("all", df), ("tech", df[df["is_tech"]])]:
            rows.append({"ranker": name, "subset": subset, "resumes": len(d),
                         **d[cols].mean().round(3).to_dict()})
    table = pd.DataFrame(rows)
    print("\n", table[table.subset == "all"].drop(columns="subset").to_string(index=False))
    print("\nTech resumes\n", table[table.subset == "tech"].drop(columns="subset").to_string(index=False))

    base = results["Base bi-encoder (stage 1)"]
    print("\nPaired bootstrap vs base (difference, 95% CI):")
    for name, df in results.items():
        if name.startswith("CE"):
            for col in ["P@5", "P@10", "nDCG@10"]:
                m, lo, hi = bootstrap_diff(df, base, col)
                print(f"  {name:38s} {col:8s} {m:+.3f} ({lo:+.3f} to {hi:+.3f})")

    table.to_csv(EVAL / "cross_encoder_results.csv", index=False)
    key.drop(columns=["resume_text", "job_text"]).to_csv(EVAL / "cross_encoder_scores.csv", index=False)
    print(f"\nWrote {EVAL / 'cross_encoder_results.csv'}")
