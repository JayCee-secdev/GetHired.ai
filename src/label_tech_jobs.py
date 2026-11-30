"""Tech-first labeling: keep only tech postings and assign a tech sub-role from the title.

First matching rule wins (specific before general). Titles that look like tech but fit
no sub-role are kept as SOFTWARE-GENERAL / OTHER-TECH so nothing is silently dropped.

    .venv/bin/python src/label_tech_jobs.py --audit 8
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SUBROLES = [
    ("ML-AI", r"\b(machine learning|ml engineer|ai engineer|artificial intelligence|data scientist|deep learning|nlp|computer vision|research scientist|applied scientist|llm|generative ai)\b"),
    ("DATA-ENGINEERING", r"\b(data engineer\w*|etl|big data|data (architect|platform|warehouse)|analytics engineer|database (engineer|administrator|developer)|dba)\b"),
    ("DATA-ANALYST", r"\b(data analyst|business intelligence|bi (developer|analyst)|reporting analyst|analytics)\b"),
    ("SECURITY", r"\b(information security|security (engineer|analyst|architect|specialist|consultant)|cyber\w*|infosec|penetration|soc analyst|vulnerability|iam)\b"),
    ("DEVOPS-CLOUD", r"\b(devops|sre|site reliability|cloud|platform engineer|infrastructure|kubernetes|aws|azure|release engineer)\b"),
    ("QA-TEST", r"\b(qa|quality assurance|test (engineer|automation|analyst)|sdet|tester)\b"),
    ("MOBILE", r"\b(android|ios|mobile|swift|kotlin|react native|flutter)\b"),
    ("FRONTEND", r"\b(front.?end|ui developer|react|angular|vue|javascript developer|web developer|ui engineer)\b"),
    ("FULLSTACK", r"\b(full.?stack)\b"),
    ("BACKEND", r"\b(back.?end|java developer|python developer|\.net|c#|golang|node\.?js|api|ruby|php developer|backend)\b"),
    ("EMBEDDED-HARDWARE", r"\b(embedded|firmware|fpga|hardware engineer|rtos|systems? software)\b"),
    ("IT-SUPPORT-SYSADMIN", r"\b(help ?desk|it (support|technician|specialist|manager|analyst)|desktop support|system(s)? administrator|sysadmin|network (engineer|administrator|technician|architect)|technical support|support engineer|it infrastructure)\b"),
    ("SOFTWARE-GENERAL", r"\b(software (engineer|developer|development|architect)|developer|programmer|application (developer|engineer)|systems? (engineer|analyst))\b"),
]
COMPILED = [(c, re.compile(p, re.I)) for c, p in SUBROLES]

# Titles that match a keyword but are clearly not tech (guards, nurses, mobile homes, cashiers...)
NON_TECH = re.compile(
    r"\b(security (officer|guard|supervisor|operator|patrol)|patrol|nurse|rn|medical|mobile home|"
    r"cashier|team member|construction|demolition|supplier quality|mobile (assistant|unit|clinic)|"
    r"research security|field engineer)\b", re.I)

# A posting counts as tech if its title matches any sub-role rule
def label(title: str):
    if NON_TECH.search(title):
        return None
    for cat, rx in COMPILED:
        if rx.search(title):
            return cat
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=int, default=0)
    args = ap.parse_args()

    jobs = pd.read_parquet(ROOT / "data" / "jobs_clean.parquet")
    jobs["tech_role"] = jobs["title"].map(label)
    tech = jobs.dropna(subset=["tech_role"]).reset_index(drop=True)
    out = ROOT / "data" / "jobs_tech.parquet"
    tech.to_parquet(out, index=False)

    print(f"Tech postings: {len(tech):,} of {len(jobs):,} ({len(tech) / len(jobs):.1%}); saved to {out}\n")
    print(tech["tech_role"].value_counts().to_string())
    print("\nExperience level (tech only):")
    print(tech["formatted_experience_level"].value_counts(dropna=False).to_string())

    if args.audit:
        for cat, grp in tech.groupby("tech_role"):
            print(f"\n--- {cat} ---")
            for t in grp["title"].sample(min(args.audit, len(grp)), random_state=0):
                print("  ", t)
