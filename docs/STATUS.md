# Where things stand

A running note of what we're working on, updated at the end of each work session.
The full plan is in [plans/data-ingestion.md](plans/data-ingestion.md).

**Last updated:** 2026-12-06

## How we work

- **Keep [README.md](../README.md) up to date.** Whenever a change is merged to `main`, check whether the README
  still describes the app correctly. If it doesn't, fix it in the same PR, or in a follow-up straight after.
  (Asked for 2026-11-14, when the README had fallen behind.)
- **Log every major change in the README's "What's changed" list,** newest first: the date, what changed in a line
  or two, and the PR link. Do it in the same PR as the change. Status-only PRs don't need a line. (Asked for
  2026-12-07, for easy visibility into all changes.)

## Right now

- **Every Excel format is read (merged to `main` in PR #16, 2026-12-07, after three rounds of Codex review).** Ben asked to make reading Excel files of all
  formats easy. Both the campaign screens and science mode now read `.xlsx`, `.xlsm`, templates, old `.xls`, binary
  `.xlsb` and OpenDocument `.ods` (new pinned dependency: python-calamine), plus `.tsv`/`.txt` and Excel's UTF-16
  "Unicode Text". The reader is picked from the file's contents, so an `.xls` that's really tab-separated text is read
  as text. An Excel file dropped on step 1 opens "Put them together" (which finds title and total rows) instead of
  being refused. `.xlsx` is still read by openpyxl exactly as before, so earlier reports reproduce unchanged. Test
  workbooks saved by Excel in each format are in `tests/fixtures/excel/`. 454 tests pass, 14 of them browser tests.
- **Science mode (merged to `main` in PR #14, 2026-11-27, after two rounds of Codex review).** Ben asked to try a mode for
  scientific analysis, with a more scientific but still playful style and the analyses GraphPad Prism offers. It's a
  separate page at `/science` with a lab-notebook look. The campaign screens are unchanged apart from a link.
  414 tests pass, 13 of them browser tests. Plan and later phases: [plans/science-mode.md](plans/science-mode.md).
  What's in it:
  - **Analyses:** t tests, one-way ANOVA (Welch's or ordinary) with Tukey, Dunnett or Games-Howell,
    repeated-measures ANOVA, rank-based tests, Fisher's exact test, chi-square, correlation.
  - **Excel workbooks with one sheet per group** (animals down, days across) are read by fixed rules with one
    confirmation click. Blank sheets are ignored, and anything inferred is listed for checking.
  - **Time courses:** two-way repeated-measures ANOVA (group × day, Greenhouse-Geisser) with Holm-adjusted
    comparisons at each day. Groups can also be compared on one chosen day.
  - The reproduction script contains the engine (and the workbook reader) word for word, and is tested against
    the report.
  Ben's own workbook (`sample_data/House comparison LA.xlsx`) runs end to end. It isn't in git, and its contents and
  results are deliberately kept out of the repo, which is public.
  **Next for science mode, each in its own PR (Ben, 2026-11-26):**
  1. Mixed-effects models, so animals with a missing day are kept instead of left out.
  2. Ordinary two-way ANOVA without repeated measures.
  3. Analysing the logarithm of a measurement, as a choice made before running (for skewed values like volumes).
  4. A check that groups vary alike over time (currently a "you confirm" assumption).
  Then ask the potential customer which Prism analyses they run each month, and reorder phases 3–9 to match.
- **Branch:** `main`. Also merged: phases 1 and 2 of the one-screen combine flow (PRs #5 and #6) and question
  recommender phase 1 (PR #8, labelled cases and the scoring harness, no app change), all reviewed by Codex.
  All 414 tests pass on `main`, including 13 browser tests.
- **Recommender baseline:** `.venv/bin/python -m evals.recommender`. Labels reviewed by Ben (2026-11-17 and 18,
  branch `review-checkout-labels`). Against them, today's suggestions (Baseline A) put a well-fitting question in
  the top 3 for 38% of cases (37% with renamed columns), and never say "can't answer". Weakest: LaLonde 6%,
  Hillstrom 11%, loyalty 25%.
  Rules from the review: near answers on a different measure, or that ignore the dates an effect question needs,
  get no credit; "should we...?" goals are can't-answer (`decision`); "worth it" without costs is can't-answer;
  when people chose the program, a goal about its effect needs the "compare similar people" method, and a plain
  difference gets no credit; in an experiment, "do X customers do more than Y?" wants the effect compared across
  X and Y (`effect_by`), which the app can't suggest yet. The labelled cases are a test, never training data.
- **README** brought up to date with `main` (PR #9, merged 2026-11-14), and given a short status section (2026-11-25).
- **Next after that:** recommender phase 2, or phase 3 of the combine flow (AI suggestions for the combine
  screen's answers, see [plans/combine-flow.md](plans/combine-flow.md)). The order isn't decided.

## The project in one paragraph

Databoarder helps nontechnical people answer "did this campaign work?" questions. The current work is
**step 1, the data stage**: someone uploads the messy files their analyst sent, confirms a list of
preparation steps, and gets one clean, frozen table that the existing analysis screens use.

## Done

- **Step 0, test data:** a fake messy analyst pull built from the Hillstrom dataset, with a known answer.
- **Step 1, merged to `main` (PR #2):** uploading files, the review screen, preparation steps, AI-suggested
  steps that need confirming, and hiding IDs, emails and phone numbers from the AI.
- **Step 1 finish, merged to `main` (PRs #3, #4, reviewed by Codex):**
  - Exact library versions pinned, so results can be reproduced.
  - The downloadable script stops if the original files or the rebuilt table don't match what the report used.
    Tested in every mode.
  - The column the person confirmed while building the table (who got the campaign, or the date) now carries
    into the question screens instead of being guessed again. If the AI picks a different group or date column,
    the confirmed one is used and a note says why. A before/after question that sets aside the confirmed group
    is allowed, with a note saying it can't show whether the campaign made the difference.

## Next up, in order

1. **One-screen combine flow.** Mockup approved 2026-11-13: [mockups/combine-flow.html](mockups/combine-flow.html)
   (published privately at https://claude.ai/artifact/81LqwpTmSo4mA9E9W6YLAu). Building it, following [plans/combine-flow.md](plans/combine-flow.md) (three PRs: server, screen, AI).
   **Phase 1 (server) merged to `main` (PR #5, reviewed by Codex, 2026-11-14):** suggested answers, previews, blocking checks,
   the analyst note, and building from confirmed answers. 290 tests pass.
   **Phase 2 (screen) merged to `main` (PR #6, reviewed by Codex, 2026-11-14):** the new combine screen replaces what
   "Put them together first" opens; the old builder is behind "Build it step by step instead". 7 Playwright browser
   tests; 300 tests pass. **Next: phase 3 (AI suggestions).**
   Decided 2026-11-13: keep "Confirm all suggestions" (the choices stay visible above it). Matching IDs by
   digits and adding up orders stay automatic, but become an extra choice when matching looks risky (people
   would merge, or many IDs don't match). The optional question asked before upload steers the suggestions and
   carries into the question screen.
   Add browser tests (Playwright) with it, since the screens have no automated tests yet. Original idea: Replace the step-by-step recipe builder
   with: upload the files, see the finished table with sanity numbers ("10,000 customers, 50% got the email"),
   and answer only the 3–4 choices that change the answer (who counts, who got the campaign, what counts as
   the result and over what window, what to do with people who don't match or appear twice). Each answer
   is shown as a suggestion until confirmed. Mechanical fixes (trimming, stacking, reading Excel) are applied
   by fixed code and listed, collapsed, with row counts. Matching IDs across files is done by code, not the AI.
   Possibly ask the question before the upload so the table is built for it.
2. **Recognize more messy formats:** IDs Excel turned into `9.941E+14`, codes like `XX` meaning "missing",
   and `YYYYMMDD` dates. The `XX` one can silently count missing values as real data. These fit the
   "mechanical fixes" part of the new flow.
3. **Step 2:** a ready-to-forward note telling the analyst exactly what's missing from a pull.
4. **Question recommender.** Planned 2026-11-14: [plans/recommender.md](plans/recommender.md). Ranks questions the
   data can answer by how well they fit the person's goal, built as a standard two-stage recommender (candidates,
   hard feasibility filter, embedding retrieval, ranking, feedback logging, offline evaluation). Six PRs.
   **Phase 1 (cases and harness) merged to `main` (PR #8, reviewed by Codex), 2026-11-14.** Where the rest goes in this order isn't decided.
   **Don't forget (Ben, 2026-11-14): kinds of question.** Effect of a change, prevalence from a sample,
   forecasting, drivers. Not an up-front question yet; infer it from the goal and the table. Phase 2 adds a `task`
   field to candidates; phase 4 adds a `different_task` "can't answer" reason and test cases. New kinds of analysis
   only if real users ask. Details: [plans/recommender.md, "Kinds of question"](plans/recommender.md#kinds-of-question-noted-2026-11-14-for-later).

## To do: from a talk with a potential customer (2026-11-25)

Not yet planned or ordered against "Next up". Each needs a plan in `docs/plans/` before building.

1. **A version of the screens for biomedical researchers and scientists.** Their words, examples and defaults
   (e.g. "treatment arm", "outcome", study designs instead of campaigns), probably with more of the technical
   detail shown by default.
   **First try built:** science mode (`/science`, merged in PR #14; see "Right now"), with a lab-notebook look.
   **They use GraphPad Prism today.** When this was written, Databoarder only covered comparing two groups. Science
   mode adds more than two groups (ANOVA with corrected follow-up tests), paired and repeated-measures data
   (including two-way repeated-measures ANOVA for time courses), non-parametric tests, contingency tables,
   correlation, pasted small datasets, and Excel workbooks with one sheet per group. Still missing: dose-response
   curve fits, survival curves, regression, and graphs for papers (item 2). Pitch it as "the right test, explained
   and reproducible", not as a Prism replacement. **Ask them first:** which Prism analyses do
   they actually run each month? That shows whether this is a few new analyses or a different product.
2. **Graphs ready for a manuscript.** Figures to drop into a paper, drawn by fixed code from the same frozen
   table and approved choices as the report, with exportable vector files and the script that redraws them.
3. **An insight generator: "what sticks out in this data?"** Deliberately close to p-hacking; Ben wants to try it
   to see what it looks like. To stay within the review rules in [AGENTS.md](../AGENTS.md), it would need to:
   say how many things were looked at, correct for that (as the Research mode's Holm correction does), call
   every finding a lead to check, never an answer, and say that checking a lead needs new data or a question
   chosen before looking. Fixed code does the search; the AI may only describe what the code found.

## Open question: why not just use Claude or ChatGPT?

A chatbot already combines files and answers "did it work?" easily. The pitch is "an answer you can defend":
no hidden choices, the same answer every time, no causal overclaiming, and a result someone else can check.
That only matters if users get challenged on their numbers. Check with one or two real users how they answer
these questions today, and what goes wrong. Harder-to-copy parts: the analyst note, saved queries, warehouse
connections, and monthly reruns with the same choices.

## Waiting on you

- **Study details already on GitHub (2026-11-26).** The repo is public. Science-mode commits, now in `main`'s
  history too, include the group names and file name from Ben's workbook (no measurements). Decide whether to leave
  them, remove them from the current files, or make the repo private. Rewriting history would now mean force-pushing
  `main`.
- **A question about the workbook's baseline values,** raised in the session, for whoever made the file.
- **Real-model test of AI suggestions.** Needs an API key and costs money. Run
  `ANTHROPIC_API_KEY=… .venv/bin/python -m evals.recipe_cases`, or give me the key.
- **Deployment for real customer data.** One shared password isn't suitable. Options: a separate deployment
  per company, or running inside the customer's environment. Also shapes step 4.
- **A real analyst pull,** to check size limits and whether the AI suggestions help.

## Decided

- **The old step-by-step builder** stays, hidden behind a "Build it step by step instead" link, for pulls
  the four choices can't describe. (Decided 2026-11-14.)

- **People on more than one row:** a table can't be confirmed until it has one row per person. Clustered error
  estimates are on hold until a real pull needs them. (Recommended 2026-11-10; confirm if you disagree.)

## Later

- Step 3: save the analyst's query with the report.
- Step 4: warehouse connections, once there's a pilot company.
- Step 5: more kinds of analysis, chosen from what users ask. Candidates so far: prevalence from a sample, then
  forecasting (see "Kinds of question" in [plans/recommender.md](plans/recommender.md)).

## Setup notes

- Run locally: `.venv/bin/python -m uvicorn app.main:app --reload`, then open http://localhost:8000. Messy test
  files are in `local_data/hillstrom/pull_full/`.
- Browser tests need Chromium once: `.venv/bin/python -m playwright install chromium`. Without it they're skipped.
- Tests: `.venv/bin/python -m pytest` (install with `.venv/bin/pip install -r requirements-dev.txt`).
- **On a new computer:** clone the repo, then `python3.12 -m venv .venv`, install `requirements-dev.txt`, and
  install Chromium as above. `local_data/` isn't in git: copy it over, or regenerate the messy pull with
  `tools/make_messy_hillstrom.py` from the public Hillstrom CSV.
