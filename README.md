# GetHired.ai

AI-powered resume-to-job recommendation (Intro to Machine Learning final project, FIU).
Upload a resume, get ranked job postings with similarity, matched skills and skills to add.

Pipeline (from the proposal): embed resumes and jobs, retrieve candidates by vector similarity (stage 1),
then re-rank with a cross-encoder fit score (stage 2, not built yet).

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Kaggle access is needed for the data. Create a token at kaggle.com (Settings, API) and save it to
`~/.kaggle/access_token`, or set the `KAGGLE_API_TOKEN` environment variable. Never commit a token.

## Run, in order

```bash
.venv/bin/python src/load_jobs.py              # download + clean job postings -> data/jobs_clean.parquet
.venv/bin/python src/label_jobs.py             # weak category labels (24 resume categories)
.venv/bin/python src/label_tech_jobs.py        # tech postings + 13 sub-roles
.venv/bin/python src/embed_jobs.py             # base model vectors
.venv/bin/python src/embed_jobs.py --model JosephGabrie/resume-bi-encoder-minilm-v1 --tag first
.venv/bin/streamlit run app.py                 # web prototype (base version)
```

Human evaluation (blind judging). Teammate instructions are in [TESTING.md](TESTING.md). Scripts:
`src/make_judging_pages.py`, `src/check_ratings.py`, `src/score_judgments.py`:

```bash
.venv/bin/python src/make_judging_pages.py --n 40 --judges Juan,Joseph,Jaime,Ethan   # builds data/eval/judge_<name>.html + key.csv
# each judge opens their HTML page, rates, clicks "Download ratings", sends back ratings_<name>.csv
# put all ratings CSVs in data/eval/ratings/ then:
.venv/bin/python src/check_ratings.py          # are all ratings in and valid?
.venv/bin/python src/score_judgments.py        # P@k, MRR, nDCG per model + judge agreement
```

Judging pages contain real resume text: share only inside the team, never publicly. `key.csv` stays private.

Resume data (Kaggle `snehaanbhawal/resume-dataset`, file `Resume/Resume.csv`) goes in
`data/raw_resumes/Resume/`; `src/label_tech_resumes.py` and `src/eval_resume_to_job.py` read it from there.

## Layout

| Path | What it is |
|---|---|
| `src/load_jobs.py` | Download and clean the LinkedIn Job Postings dataset |
| `src/label_jobs.py`, `label_tech_jobs.py`, `label_tech_resumes.py` | Rule-based weak labels |
| `src/embed_jobs.py` | Embed all postings with a chosen model |
| `src/compare_models.py` | Label-free proxy comparison (title to description) |
| `src/eval_resume_to_job.py` | Resume-to-job test using weak category labels |
| `src/recommend.py` | Command-line recommender and skill overlap helper |
| `app.py` | Streamlit web prototype (base version) |
| `notebooks/01_jobs_eda.ipynb` | Job postings EDA |
| `01_resume_bi_encoder_training.py` | Colab export of the first resume model training run |
| `PROGRESS.md` | Running progress notes |

## Status

See `PROGRESS.md`. Current focus: a trustworthy evaluation, then model improvements.
Data and model files are not stored in this repo (see `.gitignore`).
