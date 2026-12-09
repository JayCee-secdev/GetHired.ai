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
- **Class-style metrics** (`src/eval_classification.py`, same metrics as HW2): each held-out resume is classified by a similarity-weighted vote of its 10 nearest labeled postings. Base vs our first model: accuracy 0.56 vs 0.69, macro precision 0.63 vs 0.76, recall 0.52 vs 0.65, F1 0.50 vs 0.62, ROC-AUC 0.83 vs 0.86, PR-AUC 0.53 vs 0.61. Confusion matrices and per-class tables are in `data/eval/`.
- **Retrained encoder v2** (`src/train_v2.py`, saved to `models/v2`, not in git): starts from our first model, trained 1 epoch (~2 min on M5 Pro) with MultipleNegativesRankingLoss on ~9,900 pairs of (train resume, same-category job posting) plus one same-category resume pair per resume. Only the 80% train resumes and 80% of labeled postings are used; the other 20% of postings are saved in `data/v2_heldout_jobs.npy`. Class-style metrics (held-out resumes):
  - all labeled postings: accuracy 0.56 / 0.69 / 0.75 (base / first / v2), macro F1 0.50 / 0.62 / 0.70, ROC-AUC 0.83 / 0.86 / 0.87
  - only the 20% postings v2 never saw (`--heldout-jobs`): accuracy 0.54 / 0.67 / 0.75, macro F1 0.46 / 0.59 / 0.68, ROC-AUC 0.83 / 0.86 / 0.89
  - Caveat: still scored with the rule-based category labels v2 was trained toward; the Claude judge is the label-free check.
- **Claude as judge (LLM-as-judge)** (`src/build_llm_pool.py`): same 40 held-out resumes, top-10 from base, first and v2 pooled blind (1,052 pairs, `data/eval/key_llm.csv`), rated 0/1/2 with the TESTING.md rubric by two independent Claude judges into `data/eval/llm_ratings/`. Score with `src/score_judgments.py --key data/eval/key_llm.csv --ratings data/eval/llm_ratings`.
  - Results (base / first / v2): P@5 0.88 / 0.83 / 0.77, P@10 0.88 / 0.82 / 0.79, MRR 0.98 / 0.88 / 0.86, nDCG@10 0.76 / 0.70 / 0.65. Judges agree on 90% of pairs (weighted kappa 0.86; both are Claude, so this overstates human-level agreement).
  - Paired bootstrap, P@10: base - v2 = +0.10 (0.03 to 0.17), base - first = +0.06 (-0.00 to 0.12). Strict cutoff (avg >= 1.5): 0.50 / 0.47 / 0.42, gaps not significant.
  - **Finding:** tuning toward category labels raises the label-based scores but not judged fit; jobs inside the resume's rule category scored about the same as jobs outside it (~1.3 average). Base MiniLM is the best model today. Next: train on fit labels (judged pairs, teammate ratings) and add a cross-encoder.
- **Stage 2 cross-encoder re-ranker** (`src/cross_encoder.py`, log in `data/cross_encoder.log`): `cross-encoder/ms-marco-MiniLM-L-6-v2` reads resume + posting together and re-orders the bi-encoder's top 10. Tested out of the box and fine-tuned on the Claude-judged pairs (avg score / 2, BCE loss, 2 epochs, ~25 s per fold), 5-fold grouped by resume so each resume is scored by a model that never saw it.
  - Re-ranking base's top 10, P@5: 0.88 base alone, 0.93 zero-shot, **0.94 fine-tuned** (bootstrap +0.06, 0.02 to 0.12). P@10 cannot change (same 10 jobs); MRR 0.98 to 0.95; nDCG@10 0.76 to 0.76.
  - Picking the top 10 from the full pool (~26 candidates): P@10 0.90, nDCG@10 0.80, gains within noise.
  - Speed: ~35 ms to re-rank 10 jobs on the laptop (MPS), so ~40 ms end to end.
  - Results in `data/eval/cross_encoder_results.csv`.
  - **In the app:** `app.py` and `src/recommend.py --rerank` re-order the top k by fit score (sigmoid, 0 to 1, trained against avg judge score / 2). The app uses `models/cross_encoder` (fine-tuned on all 1,052 judged pairs via `src/cross_encoder.py --save-final`, not in git) and falls back to the pretrained MS MARCO cross-encoder when that folder is missing. Re-ranking can be switched off in the sidebar. Warm timing in the app: ~25 ms search + ~35 ms re-rank.
- **Code repository** set up on GitHub (JayCee-secdev/GetHired.ai) so the team can share code and notes.

## Decisions
- Build the general pipeline first (all roles, Joseph's 24 categories), report tech as a separate slice, then iterate toward a tech-focused model.

## Next
1. Fine-tune one shared encoder on resumes + labeled postings (start from Joseph's checkpoint, mix his resume data back in to avoid forgetting).
2. ~~Stage 2 cross-encoder for fit scores.~~ Done and in the app; next confirm with teammate ratings.
3. Tech depth: synthetic tech resumes generated from postings; hunt for real tech resumes as a test set.
4. Benchmark vs Jobright / baseline for the report.

## Caveats
- Labels are rule-based on titles (weak labels, spot-checked only).
- Model comparison used one sample, one seed, and one resume; no ground truth for resume-job fit.
