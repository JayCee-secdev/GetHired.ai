"""Weak-label job postings with the 24 resume categories from Joseph's dataset
(Kaggle snehaanbhawal/resume-dataset) using ordered regex rules on the job TITLE.

First matching rule wins, so more specific rules come first. Unmatched jobs get
category = NaN (left out of training rather than guessed).

    .venv/bin/python src/label_jobs.py            # writes data/jobs_labeled.parquet
    .venv/bin/python src/label_jobs.py --audit 8  # also prints 8 random titles per category
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

# (category, title regex). Order matters.
RULES = [
    # Tech first, so "Banking Software Developer" or "Automotive Data Engineer" stay IT
    ("INFORMATION-TECHNOLOGY", r"\b(software|developer|devops|data (scientist|engineer|analyst)|it (support|manager|specialist|analyst)|network (engineer|administrator|architect|technician)|system(s)? (administrator|analyst|engineer)|cyber\w*|security (engineer|analyst|operations)|cloud|programmer|web|database|help ?desk|qa|machine learning|technical support|full.?stack|front.?end|back.?end|sap|salesforce|server (engineer|administrator)|android|ios (engineer|developer))\b"),
    ("AVIATION", r"\b(pilot|flight (attendant|instructor)|aircraft|avionics|aviation|airline|air traffic)\b"),
    ("AUTOMOBILE", r"\b(automotive (technician|service|sales|mechanic|body|detailer)|auto (body|technician|mechanic|sales|detailer)|collision|diesel mechanic|service advisor|car wash|vehicle (technician|inspector))\b"),
    ("CHEF", r"\b(chef|cook|sous|line cook|kitchen|culinary|baker|dishwasher|food prep)\b"),
    ("FITNESS", r"\b(fitness|personal trainer|yoga|pilates|gym|strength (and|&) conditioning|athletic trainer|(sports|swim|basketball|football|soccer|baseball|tennis) coach)\b"),
    ("AGRICULTURE", r"\b(agricultur(e|al)|farm (hand|worker|manager|technician|laborer)|crop|livestock|horticultur\w*|agronom\w*|greenhouse)\b"),
    ("APPAREL", r"\b(apparel|fashion|garment|merchandis(er|ing)|boutique|stylist|textile|footwear)\b"),
    ("PUBLIC-RELATIONS", r"\b(public relations|communications? (manager|specialist|director|coordinator)|media relations|publicist|pr (manager|specialist))\b"),
    ("DIGITAL-MEDIA", r"\b(social media|content (creator|writer|strategist|manager)|video (editor|producer)|digital (marketing|media)|seo|copywriter|videographer|photographer|editor)\b"),
    ("DESIGNER", r"\b(designer|graphic|ux|ui/ux|art director|creative director|interior design\w*)\b"),
    ("ARTS", r"\b(musician|theat(er|re) (technician|manager|director)|curator|gallery|museum|actor|dancer)\b"),
    ("ADVOCATE", r"\b(attorney|lawyer|paralegal|legal (assistant|secretary|counsel)|counsel|litigation|advocate|law clerk)\b"),
    ("HR", r"\b((?<![/$.\w])hr|human resources?|recruit\w*|talent acquisition|payroll|benefits (administrator|specialist|coordinator)|people operations|sourcer)\b"),
    ("BANKING", r"\b(bank\w*|teller|loan (officer|processor|originator)|mortgage|credit (analyst|officer)|branch manager|underwriter|relationship (manager|banker))\b"),
    ("ACCOUNTANT", r"\b(accountant|accounting|bookkeep\w*|auditor|audit (associate|manager)|controller|cpa|accounts (payable|receivable)|tax (preparer|accountant|manager|associate))\b"),
    ("FINANCE", r"\b(financial (analyst|advisor|planner|consultant)|finance|investment|treasury|fp&a|wealth|portfolio)\b"),
    ("CONSTRUCTION", r"\b(construction|carpenter|electrician|plumber|hvac|welder|roofer|laborer|estimator)\b"),
    ("HEALTHCARE", r"\b(nurse|rn|lpn|cna|physician|medical (assistant|biller|billing|coder|receptionist|technologist|office|secretary|director|technician|records)|clinical (nurse|coordinator|specialist|manager|director|supervisor)|therapist|dental|dentist|pharmac\w*|patient|healthcare|health care|caregiver|hospital|phlebotom\w*|radiolog\w*|surgical)\b"),
    ("TEACHER", r"\b(teacher|instructor|professor|tutor|teaching|educator|faculty|lecturer|paraprofessional|(assistant|school|elementary) principal)\b"),
    ("ENGINEERING", r"\b(engineer\w*|mechanical|electrical|manufacturing|quality (engineer|control)|maintenance technician|cad|drafter)\b"),
    ("BPO", r"\b(customer (service|support|care)|call cent(er|re)|customer experience|contact cent(er|re)|collections|telemarket\w*|support representative)\b"),
    ("SALES", r"\b(sales|retail|cashier|store manager|territory|inside sales|outside sales|account representative)\b"),
    ("CONSULTANT", r"\b(consultant|consulting|management analyst)\b"),
    ("BUSINESS-DEVELOPMENT", r"\b(business development|partnerships? (manager|lead|specialist)|account (executive|manager)|bd manager|market development)\b"),
]
COMPILED = [(c, re.compile(p, re.I)) for c, p in RULES]


def label_title(title: str):
    for cat, rx in COMPILED:
        if rx.search(title):
            return cat
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=int, default=0, help="print N random titles per category")
    args = ap.parse_args()

    jobs = pd.read_parquet(ROOT / "data" / "jobs_clean.parquet")
    jobs["category"] = jobs["title"].map(label_title)
    out = ROOT / "data" / "jobs_labeled.parquet"
    jobs.to_parquet(out, index=False)

    n_lab = jobs["category"].notna().sum()
    print(f"Labeled {n_lab:,} of {len(jobs):,} postings ({n_lab / len(jobs):.1%}); saved to {out}\n")
    print(jobs["category"].value_counts(dropna=False).to_string())

    if args.audit:
        for cat, grp in jobs.dropna(subset=["category"]).groupby("category"):
            print(f"\n--- {cat} ---")
            for t in grp["title"].sample(min(args.audit, len(grp)), random_state=0):
                print("  ", t)
