"""Retrain the encoder (v2): teach our first model to match resumes to job postings.

Starts from our first model (JosephGabrie/resume-bi-encoder-minilm-v1) and trains on pairs of
(train resume, job posting with the same category), plus a few (resume, resume) pairs of the same
category so it keeps what it learned on resumes. Loss: MultipleNegativesRankingLoss (the other
postings in a batch act as negatives), which is gentler than the original margin-5 triplet loss.

Leakage control:
  * resumes: same 80/20 split as the first model (random_state=42, stratified); only the 80% is used.
  * jobs:    labeled postings split 80/20 (random_state=42, stratified); only the 80% is used here.
    The 20% job ids are saved to data/v2_heldout_jobs.npy so evaluation can use unseen postings.

    .venv/bin/python src/train_v2.py [--epochs 1] [--per-resume 4]
Saves the model to models/v2.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                   SentenceTransformerTrainingArguments)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
START = "JosephGabrie/resume-bi-encoder-minilm-v1"


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--per-resume", type=int, default=4, help="job postings paired with each resume")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    rng = np.random.default_rng(42)

    # Resumes: the 80% our first model already trained on (test 20% stays untouched)
    res = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                      usecols=["Resume_str", "Category"]).dropna()
    train_res, _ = train_test_split(res, test_size=0.2, random_state=42, stratify=res["Category"])
    train_res = train_res.assign(text=train_res["Resume_str"].map(clean))

    # Jobs: 80/20 split of labeled postings; train on the 80%
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    lab = jobs[jobs["category"].notna()]
    tr_jobs, te_jobs = train_test_split(lab, test_size=0.2, random_state=42, stratify=lab["category"])
    np.save(ROOT / "data" / "v2_heldout_jobs.npy", te_jobs["job_id"].to_numpy())
    tr_jobs = tr_jobs.assign(text=(tr_jobs["title"] + ". " + tr_jobs["description"]).map(clean).str[:2000])
    by_cat = {c: g["text"].to_numpy() for c, g in tr_jobs.groupby("category")}
    res_by_cat = {c: g["text"].to_numpy() for c, g in train_res.groupby("Category")}

    anchors, positives = [], []
    for text, cat in zip(train_res["text"], train_res["Category"]):
        pool = by_cat.get(cat)
        if pool is not None:
            for j in rng.choice(len(pool), size=min(args.per_resume, len(pool)), replace=False):
                anchors.append(text); positives.append(pool[j])
        others = res_by_cat[cat]
        if len(others) > 1:  # one resume-resume pair to avoid forgetting
            anchors.append(text); positives.append(others[rng.integers(len(others))])
    order = rng.permutation(len(anchors))
    ds = Dataset.from_dict({"anchor": [anchors[i] for i in order], "positive": [positives[i] for i in order]})
    print(f"{len(train_res)} train resumes, {len(tr_jobs):,} train jobs, {len(ds):,} pairs "
          f"({len(te_jobs):,} jobs held out)")

    model = SentenceTransformer(START)
    model.max_seq_length = 256
    out = ROOT / "models" / "v2"
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(ROOT / "models" / "v2_ckpt"), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch, learning_rate=2e-5, warmup_ratio=0.1,
        batch_sampler=BatchSamplers.NO_DUPLICATES, logging_steps=25, save_strategy="no",
        report_to="none", seed=42)
    trainer = SentenceTransformerTrainer(model=model, args=targs, train_dataset=ds,
                                         loss=MultipleNegativesRankingLoss(model))
    trainer.train()
    model.save(str(out))
    print(f"Saved {out}")
