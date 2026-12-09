"""Slide figures for the final presentation (written to figures/).

    .venv/bin/python src/make_figures.py

Needs: data/eval/scores_<tag>.npz (src/eval_classification.py), data/eval/key_llm.csv +
data/eval/llm_ratings (Claude judge), data/eval/cross_encoder_scores.csv (src/cross_encoder.py).
  * confusion_matrix.png : base vs our first model, rows normalized (share of each true category)
  * roc_curves.png       : macro-average one-vs-rest ROC curves, like the class assignments
  * judged_fit.png       : Claude-judged ranking metrics per model
  * reranker.png         : precision at k (k = 1..10) before and after cross-encoder re-ranking
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from score_judgments import metrics_for  # noqa: E402

EVAL = ROOT / "data" / "eval"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

# Deck colors (light slides) + validated categorical palette (blue, orange, aqua)
PAPER, INK, MUTE, GRID = "#F6F4EF", "#0F1B2D", "#566172", "#D9D5CA"
COLORS = {"base": "#257de0", "first": "#f47230", "v2": "#00a888"}
NAMES = {"base": "Base MiniLM", "first": "Our first model", "v2": "Retrained v2"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.edgecolor": GRID, "axes.facecolor": PAPER,
    "figure.facecolor": PAPER, "savefig.facecolor": PAPER, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 18,
})


def short(c):
    return c.replace("INFORMATION-TECHNOLOGY", "INFO-TECH").replace("BUSINESS-DEVELOPMENT", "BUSINESS-DEV") \
            .replace("-", " ").title().replace("Bpo", "BPO").replace("Hr", "HR")


def load_scores(tag):
    d = np.load(EVAL / f"scores_{tag}.npz", allow_pickle=True)
    return d["y"], d["pred"], d["prob"], list(d["classes"])


# 1. Confusion matrices, base vs our first model --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(17, 8.6))
for ax, tag in zip(axes, ["base", "first"]):
    y, pred, _, classes = load_scores(tag)
    cm = confusion_matrix(y, pred, labels=classes).astype(float)
    cm = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    labels = [short(c) for c in classes]
    ax.set_xticks(range(len(classes)), labels, rotation=90, fontsize=10)
    ax.set_yticks(range(len(classes)), labels, fontsize=10)
    ax.set_title(f"{NAMES[tag]}  (accuracy {np.mean(y == pred):.0%})", pad=12)
    ax.set_xlabel("Predicted category (top-10 jobs vote)", fontsize=13)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel("True resume category", fontsize=13)
cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
cb.set_label("Share of resumes in the true category", fontsize=12)
cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
fig.savefig(OUT / "confusion_matrix.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 2. Macro-average ROC curves (one-vs-rest) ----------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 8))
grid = np.linspace(0, 1, 501)
for tag in ["base", "first", "v2"]:
    if not (EVAL / f"scores_{tag}.npz").exists():
        continue
    y, _, prob, classes = load_scores(tag)
    yb = label_binarize(y, classes=classes)
    tprs, aucs = [], []
    for k in range(len(classes)):
        fpr, tpr, _ = roc_curve(yb[:, k], prob[:, k])
        tprs.append(np.interp(grid, fpr, tpr))
        aucs.append(auc(fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0
    ax.plot(grid, mean_tpr, color=COLORS[tag], lw=3,
            label=f"{NAMES[tag]}  (AUC {np.mean(aucs):.2f})")
ax.plot([0, 1], [0, 1], ls="--", color=MUTE, lw=1.5, label="Random guess (AUC 0.50)")
ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate")
ax.set_title("ROC curves, macro average over 24 categories", pad=12)
ax.grid(color=GRID, lw=1)
ax.legend(loc="lower right", frameon=False, fontsize=15)
fig.savefig(OUT / "roc_curves.png", dpi=120, bbox_inches="tight")
plt.close(fig)


def bars(ax, groups, series, values, err=None, ylim=(0, 1.05), fmt="{:.2f}"):
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        xs = x - 0.4 + w * (i + 0.5)
        v = [values[s][g] for g in groups]
        e = None if err is None else np.array([[v[j] - err[s][g][0], err[s][g][1] - v[j]]
                                               for j, g in enumerate(groups)]).T
        ax.bar(xs, v, w - 0.03, color=COLORS.get(s, s), label=NAMES.get(s, s), yerr=e,
               error_kw={"ecolor": INK, "elinewidth": 1.5, "capsize": 5})
        for xi, vi in zip(xs, v):
            ax.text(xi, vi + 0.015 + (0 if e is None else 0.04), fmt.format(round(vi + 1e-9, 2)), ha="center",
                    va="bottom", fontsize=14, color=INK)
    ax.set_xticks(x, groups)
    ax.set_ylim(*ylim)
    ax.yaxis.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)


# 3. Claude-judged ranking metrics --------------------------------------------------------------------
key = pd.read_csv(EVAL / "key_llm.csv")
ratings = pd.concat([pd.read_csv(f) for f in sorted((EVAL / "llm_ratings").glob("*.csv"))])
avg = ratings.groupby("pair_id")["score"].mean().to_dict()
metric_cols = ["P@5", "P@10", "MRR", "nDCG@10"]
labels = {"P@5": "Precision at 5", "P@10": "Precision at 10", "MRR": "MRR", "nDCG@10": "nDCG at 10"}
vals = {}
for tag in ["base", "first", "v2"]:
    df = metrics_for(tag, key, avg)
    vals[tag] = {labels[c]: df[c].mean() for c in metric_cols}
fig, ax = plt.subplots(figsize=(14, 7))
bars(ax, [labels[c] for c in metric_cols], ["base", "first", "v2"], vals, ylim=(0, 1.12))
ax.set_ylabel("Score (higher is better)")
ax.set_title("Blind judging of real fit: 40 unseen resumes, judged by Claude Sonnet 5.5", pad=12)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=15)
fig.savefig(OUT / "judged_fit.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# 4. Re-ranker: precision at k over the same base top 10, before vs after re-ranking -----------------
sc = pd.read_csv(EVAL / "cross_encoder_scores.csv")


def p_at_k(score_col):
    rows = []
    for _, g in sc.groupby("resume_id"):
        c = g[g["base_rank"].notna()].sort_values(score_col, ascending=False)
        rel = c["judge"].to_numpy() >= 1
        rows.append(np.cumsum(rel) / np.arange(1, len(rel) + 1))
    return np.mean(rows, axis=0)


ks = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(12, 7))
lines = [("s_base", "Base model alone", COLORS["base"], "-"),
         ("s_ce_ft", "+ cross-encoder re-ranking (fine-tuned)", "#00a888", "-")]
for col, name, color, ls in lines:
    v = p_at_k(col)
    ax.plot(ks, v, color=color, lw=3, ls=ls, marker="o", ms=9, label=name)
    for k in (5,):
        ax.annotate(f"{v[k - 1]:.2f}", (k, v[k - 1]), textcoords="offset points",
                    xytext=(0, 12 if col == "s_ce_ft" else -24), ha="center", fontsize=15, color=INK)
ax.annotate("same 10 jobs, so equal at 10", (10, p_at_k("s_base")[-1]), textcoords="offset points",
            xytext=(-10, -34), ha="right", fontsize=13, color=MUTE)
ax.set_xticks(ks)
ax.set_xlim(0.6, 10.4)
ax.set_ylim(0.75, 1.0)
ax.set_xlabel("Top k jobs shown")
ax.set_ylabel("Precision at k (share of good fits)")
ax.set_title("Re-ranking puts more good fits in the top 5", pad=12)
ax.grid(color=GRID, lw=1)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", fontsize=15)
fig.savefig(OUT / "reranker.png", dpi=120, bbox_inches="tight")
plt.close(fig)

print("Wrote:", ", ".join(sorted(p.name for p in OUT.glob("*.png"))))
