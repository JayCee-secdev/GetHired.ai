"""Resume -> ranked jobs demo (stage 1: embedding retrieval) with a simple skill overlap/gap view.

    .venv/bin/python src/recommend.py --resume path/to/resume.txt --k 10
    .venv/bin/python src/recommend.py --text "Python, FastAPI, AWS ..." --tech-only

Needs data/job_embeddings_<tag>.npy from src/embed_jobs.py (same --model/--tag).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent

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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--resume", help="path to a .txt resume")
    g.add_argument("--text", help="resume text")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--tech-only", action="store_true", help="restrict to tech postings")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--tag", default="base")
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

    have = skills_in(resume)
    for rank, i in enumerate(top, 1):
        r = jobs.iloc[i]
        need = skills_in(r["description"])
        print(f"{rank:>2}. [{scores[i]:.3f}] {r['title']} - {r['company_name']} ({r['location']})")
        print(f"     category: {r['category']} | level: {r['formatted_experience_level']}")
        print(f"     skills matched: {', '.join(sorted(have & need)) or '-'}")
        print(f"     skills to add : {', '.join(sorted(need - have)) or '-'}")
        print(f"     {r['job_posting_url']}")
