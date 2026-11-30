"""Build blind human-judging pages for the resume-to-job evaluation.

Picks N held-out resumes (about half tech), takes each model's top-K jobs over ALL postings,
pools and shuffles them (model names hidden), and writes one HTML page per judge.
Each resume is assigned to two judges so we can measure agreement.

    .venv/bin/python src/make_judging_pages.py --n 40 --judges Juan,Joseph,Jaime,Ethan

Outputs (in data/eval/, git-ignored because they contain real resumes):
    key.csv                 pair_id -> resume, job, each model's rank (keep private, do not share)
    judge_<name>.html       open in a browser, rate, click Download ratings, send the CSV back
"""
import argparse
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_tech_jobs import label as tech_label  # noqa: E402
from label_tech_resumes import extract_title  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "eval"
MODELS = {  # key name: (model id, embedding tag)
    "base": ("sentence-transformers/all-MiniLM-L6-v2", "base"),
    "first": ("JosephGabrie/resume-bi-encoder-minilm-v1", "first"),
}


def clean(t):
    return re.sub(r"\s+", " ", str(t)).strip()


def pick_resumes(n, seed):
    res = pd.read_csv(ROOT / "data" / "raw_resumes" / "Resume" / "Resume.csv",
                      usecols=["ID", "Resume_str", "Category"]).dropna(subset=["Resume_str", "Category"])
    # Same split Joseph used: only the 20% his model never trained on
    _, test = train_test_split(res, test_size=0.2, random_state=42, stratify=res["Category"])
    test = test.copy()
    test["title"] = test["Resume_str"].map(extract_title)
    test["is_tech"] = test["title"].map(tech_label).notna()
    rng = np.random.default_rng(seed)
    tech, other = test[test["is_tech"]], test[~test["is_tech"]]
    n_tech = min(len(tech), n // 2)
    chosen = pd.concat([tech.sample(n_tech, random_state=seed),
                        other.sample(n - n_tech, random_state=seed)])
    print(f"Held-out resumes: {len(test)} ({len(tech)} tech). Chosen: {n_tech} tech + {n - n_tech} other.")
    return chosen.sample(frac=1, random_state=seed).reset_index(drop=True), rng


PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>GetHired.ai judging: {judge}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#1b2430;background:#f6f4ef}}
.bar{{position:sticky;top:0;background:#0f1b2d;color:#f6f4ef;padding:12px 16px;border-radius:8px;display:flex;gap:16px;align-items:center;justify-content:space-between}}
button{{padding:8px 14px;border-radius:6px;border:0;background:#e3a83b;font-weight:600;cursor:pointer}}
.res{{margin:32px 0;border-top:3px solid #12746d;padding-top:16px}}
.resume{{white-space:pre-wrap;background:#fbfaf6;border:1px solid #d9d5ca;border-radius:8px;padding:12px;max-height:340px;overflow:auto;font-size:14px}}
.job{{background:#fbfaf6;border:1px solid #d9d5ca;border-radius:8px;padding:12px;margin:12px 0}}
.job h4{{margin:0 0 4px}} .meta{{color:#566172;font-size:14px}}
.opts label{{margin-right:18px;font-weight:600;cursor:pointer}}
details{{margin:8px 0;font-size:14px}}
.rubric{{background:#fbfaf6;border:1px solid #d9d5ca;border-radius:8px;padding:12px;margin:16px 0}}
</style></head><body>
<div class="bar"><span><b>Judge: {judge}</b> &nbsp; <span id="prog"></span></span>
<button id="dl">Download ratings</button></div>
<div class="rubric"><b>How to rate each job against the resume above it</b><br>
<b>2</b> Good fit: you would expect this person to apply, and the role and level match.<br>
<b>1</b> Related: same field, but the level, skills or focus do not really match.<br>
<b>0</b> Not relevant.<br>
Read the resume, then rate every job under it. Your progress saves in this browser. When done, click Download ratings and send the CSV file back.</div>
{body}
<script>
const JUDGE={judge_js};const KEY='gethired_'+JUDGE;let saved={{}};
try{{saved=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{}}
function total(){{return new Set([...document.querySelectorAll('input[type=radio]')].map(r=>r.name)).size}}
function update(){{document.getElementById('prog').textContent=Object.keys(saved).length+' of '+total()+' rated'}}
document.querySelectorAll('input[type=radio]').forEach(r=>{{
 if(saved[r.name]===r.value)r.checked=true;
 r.addEventListener('change',()=>{{saved[r.name]=r.value;try{{localStorage.setItem(KEY,JSON.stringify(saved))}}catch(e){{}}update()}})}});
document.getElementById('dl').onclick=()=>{{
 const rows=['judge,pair_id,score'];for(const [k,v] of Object.entries(saved))rows.push(JUDGE+','+k+','+v);
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([rows.join('\\n')],{{type:'text/csv'}}));
 a.download='ratings_'+JUDGE+'.csv';a.click()}};
update();
</script></body></html>"""


def resume_block(idx, total, resume_text, jobs_html):
    return (f'<div class="res"><h3>Resume {idx} of {total}</h3>'
            f'<div class="resume">{html.escape(resume_text[:7000])}</div>{jobs_html}</div>')


def job_block(pair_id, r):
    meta = " · ".join(str(x) for x in [r["company_name"], r["location"], r["formatted_experience_level"]]
                      if isinstance(x, str))
    desc = html.escape(clean(r["description"])[:1800])
    opts = "".join(f'<label><input type="radio" name="{pair_id}" value="{v}"> {v} {t}</label>'
                   for v, t in [(2, "Good fit"), (1, "Related"), (0, "Not relevant")])
    return (f'<div class="job"><h4>{html.escape(str(r["title"]))}</h4><div class="meta">{html.escape(meta)}</div>'
            f'<details><summary>Description</summary>{desc}</details><div class="opts">{opts}</div></div>')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="number of resumes")
    ap.add_argument("--k", type=int, default=10, help="top-k jobs per model")
    ap.add_argument("--judges", default="A,B,C,D", help="comma-separated judge names")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    judges = [j.strip() for j in args.judges.split(",") if j.strip()]
    OUT.mkdir(parents=True, exist_ok=True)

    chosen, rng = pick_resumes(args.n, args.seed)
    jobs = pd.read_parquet(ROOT / "data" / "jobs_labeled.parquet")

    # Each model's top-k over ALL postings, for every chosen resume
    ranks = {}  # model -> (n_resumes, k) job row indices
    for name, (mid, tag) in MODELS.items():
        emb = np.load(ROOT / "data" / f"job_embeddings_{tag}.npy")
        model = SentenceTransformer(mid)
        model.max_seq_length = 256
        q = model.encode([clean(t) for t in chosen["Resume_str"]], batch_size=32,
                         normalize_embeddings=True, show_progress_bar=False)
        ranks[name] = np.argsort(-(q @ emb.T), axis=1)[:, :args.k]

    key_rows, per_resume = [], []
    for i, row in chosen.iterrows():
        pool = sorted({int(j) for m in ranks for j in ranks[m][i]})
        rng.shuffle(pool)
        for j in pool:
            pid = f"{row['ID']}_{jobs.iloc[j]['job_id']}"
            kr = {"pair_id": pid, "resume_id": row["ID"], "job_id": jobs.iloc[j]["job_id"],
                  "is_tech_resume": bool(row["is_tech"]), "resume_category": row["Category"]}
            for m in ranks:
                hits = np.where(ranks[m][i] == j)[0]
                kr[f"{m}_rank"] = int(hits[0]) + 1 if len(hits) else ""
            key_rows.append(kr)
        per_resume.append((i, row, pool))
    pd.DataFrame(key_rows).to_csv(OUT / "key.csv", index=False)

    # Each resume goes to two different judges (round robin)
    pages = {j: [] for j in judges}
    for i, row, pool in per_resume:
        for off in range(min(2, len(judges))):
            pages[judges[(i + off) % len(judges)]].append((row, pool))
    for judge, items in pages.items():
        blocks = []
        for n_, (row, pool) in enumerate(items, 1):
            jobs_html = "".join(job_block(f"{row['ID']}_{jobs.iloc[j]['job_id']}", jobs.iloc[j]) for j in pool)
            blocks.append(resume_block(n_, len(items), clean(row["Resume_str"]), jobs_html))
        (OUT / f"judge_{judge}.html").write_text(
            PAGE.format(judge=html.escape(judge), judge_js=repr(judge), body="".join(blocks)), encoding="utf-8")
        n_pairs = sum(len(p) for _, p in items)
        print(f"judge_{judge}.html: {len(items)} resumes, {n_pairs} jobs to rate")
    print(f"\nKey (private): {OUT / 'key.csv'} ({len(key_rows)} unique resume-job pairs)")
