"""Label the Kaggle resumes (Joseph's dataset) with the same tech sub-roles as the jobs.

The resume's title is the text before its first section header ("Summary", "Objective"...).
We run label_tech_jobs.label() on that title, across ALL 24 categories, so tech resumes
filed under ENGINEERING, CONSULTANT, etc. are found too.

    .venv/bin/python src/label_tech_resumes.py --audit 6
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_tech_jobs import label  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
HEADER = re.compile(
    r"\b(summary|professional summary|career overview|objective|highlights|profile|"
    r"core qualifications|qualifications|skills|executive profile|career focus)\b", re.I)


def extract_title(text: str) -> str:
    text = re.sub(r"\s+", " ", str(text)).strip()
    m = HEADER.search(text)
    title = text[: m.start()] if m and m.start() > 2 else text[:60]
    return title.strip()[:80]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                     usecols=["ID", "Resume_str", "Category"])
    df = df.dropna(subset=["Resume_str"])
    df["title"] = df["Resume_str"].map(extract_title)
    df["tech_role"] = df["title"].map(label)
    out = ROOT / "data" / "resumes_labeled.parquet"
    df.to_parquet(out, index=False)

    tech = df.dropna(subset=["tech_role"])
    print(f"{len(tech)} of {len(df)} resumes got a tech sub-role; saved to {out}\n")
    print(tech["tech_role"].value_counts().to_string())
    print("\nOriginal Kaggle category of those tech resumes:")
    print(tech["Category"].value_counts().to_string())
    it = df[df["Category"] == "INFORMATION-TECHNOLOGY"]
    print(f"\nKaggle INFORMATION-TECHNOLOGY resumes: {len(it)}, of which labeled: {it['tech_role'].notna().sum()}")

    if args.audit:
        for cat, grp in tech.groupby("tech_role"):
            print(f"\n--- {cat} ---")
            for t in grp["title"].sample(min(args.audit, len(grp)), random_state=0):
                print("  ", t)
        print("\n--- IT resumes with NO sub-role ---")
        for t in it[it["tech_role"].isna()]["title"].head(args.audit * 2):
            print("  ", t)
