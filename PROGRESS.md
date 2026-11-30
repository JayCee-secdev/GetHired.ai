# Progress: Job Postings Side (Juan)

## Done
- **Job dataset connected:** Kaggle LinkedIn Job Postings (`arshkon/linkedin-job-postings`), 124k raw rows -> **107,827** cleaned, de-duplicated postings (`src/load_jobs.py`).
- **EDA** (`notebooks/01_jobs_eda.ipynb`): skills column 98% empty and salary 74% empty, so matching relies on title + description. Descriptions average ~3,700 chars (77% exceed the 256-token limit). Experience level labeled for 75% of postings. Postings span 2024-04-05 to 2024-04-20 (two-week snapshot).
- **Reviewed Joseph's resume encoder** (MiniLM fine-tuned with triplet loss on 24 resume categories). It was trained on resumes only, never on job text.
- **Model comparison on jobs** (`src/compare_models.py`, 2,000 sampled postings): the base MiniLM beat Joseph's model on title -> description retrieval (R@5 58% vs 38%); Joseph's model returned more on-target jobs for a sample SWE resume. Conclusion: one shared encoder trained on both resumes and jobs is the way forward.
- **Weak labels** (`src/label_jobs.py`): 52% of postings mapped to Joseph's 24 resume categories from the job title.
- **Tech slice** (`src/label_tech_jobs.py`): 10,823 tech postings split into 13 sub-roles.
- **Tech resumes check** (`src/label_tech_resumes.py`): Kaggle resumes contain only 56 usable tech resumes, too few for tech-specific training.
- **Demo** (`src/embed_jobs.py`, `src/recommend.py`): resume text in, ranked jobs out with similarity score, skills matched and skills to add (stage 1 of the proposal's pipeline, base MiniLM).

- **Resume-to-job test** (`src/eval_resume_to_job.py`): on ~500 held-out resumes, our first model puts the resume's own category in ~66% of its top-10 jobs vs ~51% for base MiniLM (chance ~5%).
- **Web prototype** (`app.py`, run with `.venv/bin/streamlit run app.py`): paste or upload a PDF resume, choose model, tech-only filter, see ranked jobs with similarity, matched skills, skills to add and retrieval time.

- **Human evaluation tooling** (`src/make_judging_pages.py`, `src/check_ratings.py`, `src/score_judgments.py`, [TESTING.md](TESTING.md)): ~40 held-out resumes (about 7 tech), each model's top-10 jobs pooled and shuffled blind, two judges per resume, scored with P@k, MRR, nDCG and judge agreement. Ratings not collected yet.

- **Speed benchmark** (`src/benchmark_speed.py`, Apple M5 Pro, MPS): ~650 postings/s embedded (all 100K+ in under 3 min), resume encode ~5 ms, exact search over all postings ~1.5 ms, end-to-end ~7 ms, index ~170 MB.
- **Bootstrap intervals** (`src/eval_resume_to_job.py`): our first model beats base on resume-to-job category match by about +11 (P@1) to +14 (P@10) points, 95% intervals all above zero. Caveat: this automatic test favors a model trained on the same categories; human ratings are the fairer check.

## Decisions
- Build the general pipeline first (all roles, Joseph's 24 categories), report tech as a separate slice, then iterate toward a tech-focused model.

## Next
1. Fine-tune one shared encoder on resumes + labeled postings (start from Joseph's checkpoint, mix his resume data back in to avoid forgetting).
2. Stage 2 cross-encoder for fit scores.
3. Tech depth: synthetic tech resumes generated from postings; hunt for real tech resumes as a test set.
4. Benchmark vs Jobright / baseline for the report.

## Caveats
- Labels are rule-based on titles (weak labels, spot-checked only).
- Model comparison used one sample, one seed, and one resume; no ground truth for resume-job fit.
