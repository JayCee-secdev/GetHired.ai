"""Download and load the LinkedIn Job Postings dataset (Kaggle: arshkon/linkedin-job-postings).

Usage (from the project folder):
    .venv/bin/python src/load_jobs.py            # download + build data/jobs_clean.parquet
    .venv/bin/python src/load_jobs.py --no-download   # reuse an existing download

Needs Kaggle credentials: either ~/.kaggle/kaggle.json or the KAGGLE_USERNAME /
KAGGLE_KEY environment variables (kagglehub reads both).
"""
import argparse
from pathlib import Path

import pandas as pd

DATASET = "arshkon/linkedin-job-postings"
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
OUT_PATH = ROOT / "data" / "jobs_clean.parquet"

# Columns we care about for resume matching
KEEP = [
    "job_id", "company_name", "title", "description", "location",
    "formatted_experience_level", "skills_desc", "work_type",
    "min_salary", "max_salary", "pay_period", "listed_time", "job_posting_url",
]


def download() -> Path:
    import kagglehub
    path = Path(kagglehub.dataset_download(DATASET, output_dir=str(RAW_DIR)))
    print(f"Downloaded to {path}")
    return path


def load_postings() -> pd.DataFrame:
    csv = next(RAW_DIR.rglob("postings.csv"), None)
    if csv is None:
        raise FileNotFoundError(f"postings.csv not found under {RAW_DIR}; run without --no-download")
    df = pd.read_csv(csv)
    df = df[[c for c in KEEP if c in df.columns]]
    # Drop rows without usable text, and exact duplicate descriptions
    df = df.dropna(subset=["title", "description"])
    df = df.drop_duplicates(subset=["description"]).reset_index(drop=True)
    df["description"] = df["description"].str.replace(r"\s+", " ", regex=True).str.strip()
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    args = ap.parse_args()
    if not args.no_download:
        download()
    jobs = load_postings()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    jobs.to_parquet(OUT_PATH, index=False)
    print(f"{len(jobs):,} postings saved to {OUT_PATH}")
    print(jobs[["title", "company_name", "formatted_experience_level"]].head())
