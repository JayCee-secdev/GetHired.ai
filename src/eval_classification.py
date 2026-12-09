"""Class-style metrics for resume -> job matching (same metrics as the HW2 classification tasks).

Treat each held-out resume as a classification problem: the 10 most similar labeled job postings vote
(weighted by cosine similarity, like kNN in L04) for the resume's occupation category. We then report:
accuracy, precision / recall / F1 (macro and weighted), per-class table, confusion matrix, ROC-AUC and
PR-AUC (one-vs-rest), and mean +- std over stratified 5 folds (random_state=42), as in HW2.
No model is trained here: the job postings are only the reference set. Labels are noisy (title rules).

    .venv/bin/python src/eval_classification.py
Writes data/eval/classification_<tag>.csv, confusion_<tag>.png and scores_<tag>.npz.
"""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parent.parent
MODELS = {"Base MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
          "Our first model": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
          "v2 (retrained)": (str(ROOT / "models" / "v2"), "v2")}
K = 10


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def prf(y, p, avg):
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average=avg, zero_division=0)
    return pr, rc, f1


import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--heldout-jobs", action="store_true",
                help="vote only with the 20%% of postings v2 never trained on (fair to all models)")
args = ap.parse_args()
if not (ROOT / "models" / "v2").exists():
    MODELS.pop("v2 (retrained)")  # not trained yet
jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
keep = jobs["category"].notna().to_numpy().copy()
if args.heldout_jobs:
    keep &= jobs["job_id"].isin(np.load(ROOT / "data" / "v2_heldout_jobs.npy", allow_pickle=True)).to_numpy()
SUFFIX = "_heldout" if args.heldout_jobs else ""
job_cat = jobs.loc[keep, "category"].to_numpy()
res = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                  usecols=["Resume_str", "Category"]).dropna()
_, res = train_test_split(res, test_size=0.2, random_state=42, stratify=res["Category"])
texts = res["Resume_str"].map(clean).tolist()
y = res["Category"].to_numpy()
classes = sorted(set(y))
ci = {c: i for i, c in enumerate(classes)}
job_idx = np.array([ci.get(c, -1) for c in job_cat])  # job categories not in the resume set -> -1
print(f"{len(y)} held-out resumes, {len(classes)} classes, {keep.sum():,} labeled jobs\n")

summary = []
for name, (mid, tag) in MODELS.items():
    emb = np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")[keep]
    m = SentenceTransformer(mid)
    m.max_seq_length = 256
    q = m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    sim = q @ emb.T
    top = np.argsort(-sim, axis=1)[:, :K]
    score = np.zeros((len(y), len(classes)))  # similarity-weighted votes
    for r in range(len(y)):
        for j in top[r]:
            if job_idx[j] >= 0:
                score[r, job_idx[j]] += sim[r, j]
    pred = np.array(classes)[score.argmax(1)]
    prob = score / np.clip(score.sum(1, keepdims=True), 1e-9, None)
    yb = label_binarize(y, classes=classes)

    acc = accuracy_score(y, pred)
    row = {"Model": name, "Accuracy": acc}
    for avg in ("macro", "weighted"):
        row[f"Precision ({avg})"], row[f"Recall ({avg})"], row[f"F1 ({avg})"] = prf(y, pred, avg)
    row["ROC-AUC (macro OvR)"] = roc_auc_score(yb, prob, average="macro")
    row["PR-AUC (macro)"] = average_precision_score(yb, prob, average="macro")
    # mean +- std over stratified 5 folds of the held-out resumes (like HW2)
    f = [(accuracy_score(y[t], pred[t]), prf(y[t], pred[t], "macro")[2])
         for _, t in StratifiedKFold(5, shuffle=True, random_state=42).split(texts, y)]
    row["Acc 5-fold"] = f"{np.mean([a for a, _ in f]):.3f} +- {np.std([a for a, _ in f]):.3f}"
    row["F1 macro 5-fold"] = f"{np.mean([b for _, b in f]):.3f} +- {np.std([b for _, b in f]):.3f}"
    summary.append(row)

    p, r, f1, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    pd.DataFrame({"Class": classes, "Precision": p, "Recall": r, "F1": f1, "Support": s}).to_csv(
        ROOT / "data" / "eval" / f"classification_{tag}{SUFFIX}.csv", index=False)
    # per-resume class scores, for ROC curves and figures (src/make_figures.py)
    np.savez(ROOT / "data" / "eval" / f"scores_{tag}{SUFFIX}.npz", y=y, pred=pred, prob=prob,
             classes=np.array(classes))
    cm = confusion_matrix(y, pred, labels=classes)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set(xlabel="Predicted category (from top-10 jobs)", ylabel="True resume category",
           title=f"Confusion matrix: {name} (accuracy {acc:.2f})")
    fig.tight_layout()
    fig.savefig(ROOT / "data" / "eval" / f"confusion_{tag}{SUFFIX}.png", dpi=150)
    plt.close(fig)

out = pd.DataFrame(summary).set_index("Model")
pd.set_option("display.width", 200)
print(out.T.to_string(float_format=lambda v: f"{v:.3f}"))
