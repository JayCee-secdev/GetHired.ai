"""Check the ratings CSVs teammates send back, before scoring.

    .venv/bin/python src/check_ratings.py [--eval-dir data/eval]

Put each ratings_<name>.csv in data/eval/ratings/. For each judge this compares the file against the
jobs on that judge's page (data/eval/judge_<name>.html) and reports what is missing or invalid.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", default=str(ROOT / "data" / "eval"))
    args = ap.parse_args()
    ev = Path(args.eval_dir)
    (ev / "ratings").mkdir(exist_ok=True)

    pages = sorted(ev.glob("judge_*.html"))
    if not pages:
        raise SystemExit(f"No judge pages in {ev}. Run src/make_judging_pages.py first.")

    all_ok = True
    for page in pages:
        name = page.stem.replace("judge_", "")
        expected = set(re.findall(r'type="radio" name="([^"]+)"', page.read_text(encoding="utf-8")))
        f = ev / "ratings" / f"ratings_{name}.csv"
        if not f.exists():
            print(f"{name:<10} NOT RECEIVED  (expects {len(expected)} ratings)")
            all_ok = False
            continue
        df = pd.read_csv(f)
        problems = []
        if not {"judge", "pair_id", "score"} <= set(df.columns):
            print(f"{name:<10} BAD FILE: needs columns judge, pair_id, score")
            all_ok = False
            continue
        bad = df[~df["score"].isin([0, 1, 2])]
        dup = df[df.duplicated("pair_id", keep=False)]
        extra = set(df["pair_id"]) - expected
        done = set(df["pair_id"]) & expected
        missing = expected - done
        if len(bad):
            problems.append(f"{len(bad)} invalid scores")
        if len(dup):
            problems.append(f"{dup['pair_id'].nunique()} duplicated pairs")
        if extra:
            problems.append(f"{len(extra)} pairs not on this judge's page")
        if (df["judge"] != name).any():
            problems.append("judge name in file does not match")
        if missing:
            problems.append(f"{len(missing)} still unrated")
        status = "OK" if not problems else "; ".join(problems)
        all_ok &= not problems
        print(f"{name:<10} {len(done)}/{len(expected)} rated  {status}")

    print("\nReady to score." if all_ok else "\nNot ready: fix or wait for the items above.")
