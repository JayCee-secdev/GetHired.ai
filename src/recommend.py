"""Resume -> ranked jobs demo with a simple skill overlap/gap view.

Stage 1: embedding retrieval (bi-encoder) over all postings. Stage 2 (--rerank): a cross-encoder reads
the resume and each of the top-k postings together and re-orders them by a fit score.

    .venv/bin/python src/recommend.py --resume path/to/resume.txt --k 10
    .venv/bin/python src/recommend.py --text "Python, FastAPI, AWS ..." --tech-only --rerank

Needs data/job_embeddings_<tag>.npy from src/embed_jobs.py (same --model/--tag).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder

ROOT = Path(__file__).resolve().parent.parent
# Fine-tuned on the judged pairs (src/cross_encoder.py --save-final); models/ is not in git, so fall
# back to the pretrained MS MARCO cross-encoder, which scored almost as well (P@5 0.93 vs 0.94).
CE_FINETUNED = ROOT / "models" / "cross_encoder"
CE_PRETRAINED = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Small starter vocabulary for the overlap/gap display (extend as needed)
SKILLS = [
    "python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "sql", "nosql",
    "react", "angular", "vue", "node.js", "fastapi", "django", "flask", "spring",
    "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "ci/cd", "git", "linux",
    "postgresql", "mysql", "mongodb", "redis", "kafka", "spark", "hadoop", "airflow",
    "machine learning", "deep learning", "pytorch", "tensorflow", "scikit-learn", "nlp",
    "pandas", "numpy", "tableau", "power bi", "excel", "rest", "microservices", "agile",
]


def skills_in(text: str) -> set:
    t = text.lower()
    return {s for s in SKILLS if re.search(r"(?<![\w+#])" + re.escape(s) + r"(?![\w+#])", t)}


def clean(t) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


def load_cross_encoder():
    """Returns (model, name). Same text limits as training: resume 4,000 chars, posting 1,000."""
    if CE_FINETUNED.exists():
        return CrossEncoder(str(CE_FINETUNED), max_length=512), "fine-tuned on judged pairs"
    return CrossEncoder(CE_PRETRAINED, max_length=512), "pretrained MS MARCO"


def rerank(ce, resume: str, jobs: pd.DataFrame, idx) -> tuple:
    """Re-order the candidate rows idx by cross-encoder fit score (0 to 1, higher = better fit)."""
    pairs = [(clean(resume)[:4000], f"{clean(jobs.iloc[i]['title'])}. {clean(jobs.iloc[i]['description'])[:1000]}")
             for i in idx]
    logits = np.asarray(ce.predict(pairs, batch_size=len(pairs), show_progress_bar=False,
                                   activation_fn=torch.nn.Identity()), dtype=float)
    fit = 1 / (1 + np.exp(-logits))  # sigmoid: trained against average judge score / 2
    order = np.argsort(-fit)
    return np.asarray(idx)[order], fit[order]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--resume", help="path to a .txt resume")
    g.add_argument("--text", help="resume text")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--tech-only", action="store_true", help="restrict to tech postings")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--rerank", action="store_true", help="stage 2: re-order the top k with the cross-encoder")
    args = ap.parse_args()

    resume = Path(args.resume).read_text() if args.resume else args.text
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")
    emb = np.load(ROOT / "data" / f"job_embeddings_{args.tag}.npy")

    mask = np.ones(len(jobs), dtype=bool)
    if args.tech_only:
        tech_ids = set(pd.read_parquet(ROOT / "data" / "jobs_tech.parquet")["job_id"])
        mask = jobs["job_id"].isin(tech_ids).to_numpy()

    model = SentenceTransformer(args.model)
    model.max_seq_length = 256
    q = model.encode(resume, normalize_embeddings=True)
    scores = emb @ q
    scores[~mask] = -1
    top = np.argsort(-scores)[: args.k]
    fit = None
    if args.rerank:
        top, fit = rerank(load_cross_encoder()[0], resume, jobs, top)

    have = skills_in(resume)
    for rank, i in enumerate(top, 1):
        r = jobs.iloc[i]
        need = skills_in(r["description"])
        tag = f"fit {fit[rank - 1]:.2f}, sim {scores[i]:.3f}" if fit is not None else f"{scores[i]:.3f}"
        print(f"{rank:>2}. [{tag}] {r['title']} - {r['company_name']} ({r['location']})")
        print(f"     category: {r['category']} | level: {r['formatted_experience_level']}")
        print(f"     skills matched: {', '.join(sorted(have & need)) or '-'}")
        print(f"     skills to add : {', '.join(sorted(need - have)) or '-'}")
        print(f"     {r['job_posting_url']}")
