# GetHired.ai: human rating instructions

We are testing how well our models match resumes to jobs, and we need people to say which matches are good. You do not need to code, and you do not need to know how the models work.

**Time:** about 30 to 40 minutes. You can stop and come back.
**What you need:** a web browser (Chrome or Safari) and the file `judge_<YourName>.html` that Juan sends you privately.

## What you will do

1. Open your `judge_<YourName>.html` file by double-clicking it.
2. You will see about 20 resumes, one after another. Under each resume is a list of job postings.
3. Read the resume, then rate **every job** under it.
4. Click **Download ratings** at the top, and send the file `ratings_<YourName>.csv` back to Juan.

## How to rate each job

Ask: *would this person reasonably apply to this job, and would they be a plausible candidate?*

| Score | Meaning | Example |
|---|---|---|
| **2 Good fit** | The role is what this person is trained for, the level is about right, and their main skills overlap | A resume with 5 years of accounting, and a "Senior Accountant" posting |
| **1 Related** | Same general field, but a stretch: wrong level, only some skills match, or an adjacent role | An entry-level resume and a "Director of Finance" posting, or an accountant and a "Financial Analyst" |
| **0 Not relevant** | Different field, or clearly not qualified | A chef's resume and a "Software Engineer" posting |

Rules of thumb:
- Judge on **role, skills and seniority** only.
- **Ignore** location, salary, company name and how well the posting is written.
- If you are torn between 2 and 0, pick **1**.
- If a resume is messy or short, judge on what it shows.
- Rate every job. Do not skip.
- Click "Description" under a job if the title is not enough.

## Please keep these rules

- **Rate on your own.** Do not compare ratings with teammates until everyone has sent their file. We measure how much people agree, and talking first would spoil that.
- **Do not look up or guess which model picked a job.** The page does not say, on purpose.
- **Keep the file private.** It contains real people's resumes. Do not post it, upload it to GitHub, or forward it outside the team.
- Do not edit the file or the downloaded CSV.

## Saving and sending

- Your progress **saves automatically in your browser.** Use the **same browser** and the **same file** each time, and do not clear your browsing data.
- The top bar shows "X of Y rated".
- Click **Download ratings** whenever you like, even when you are only partway, to keep a backup. When you are finished, send the **last** downloaded file.
- Send it to Juan privately (not in a public channel or the GitHub repo).

## If something goes wrong

| Problem | What to do |
|---|---|
| Progress disappeared | You probably opened it in a different browser or moved the file. Open the original in the browser you used before. If it is lost, tell Juan |
| The download button does nothing | Try Chrome, and allow downloads for the page |
| A resume is cut off or odd | Rate from what you can see. Do not worry about it |
| You made a mistake | Click the other score. The last click counts |

## Who rates what

Each resume is rated by two teammates, so everyone gets about 20 resumes (about 380 jobs).

| Teammate | File to open |
|---|---|
| Juan | `judge_Juan.html` |
| Joseph | `judge_Joseph.html` |
| Jaime | `judge_Jaime.html` |
| Ethan | `judge_Ethan.html` |

**Deadline:** [add date]

---

## For Juan (running the test)

1. Generate the pages (already done once, rerun only to change settings):

   ```bash
   .venv/bin/python src/make_judging_pages.py --n 40 --judges Juan,Joseph,Jaime,Ethan
   ```

2. Send each teammate **only their own** `data/eval/judge_<name>.html`, privately. **Never send `data/eval/key.csv`**: it shows which model returned which job.
3. Save the returned files in `data/eval/ratings/`, then check them:

   ```bash
   .venv/bin/python src/check_ratings.py
   ```

4. When it says "Ready to score", get the results:

   ```bash
   .venv/bin/python src/score_judgments.py
   ```

   It reports P@5, P@10, MRR and nDCG for each model (all resumes, tech only, and other), plus how much the judges agree.

5. Do not regenerate the pages after sending them out: a new run can change the jobs, and ratings would no longer match the key.
