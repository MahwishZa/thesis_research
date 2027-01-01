# Instructions for Claude in this repository

Thesis repository of Mahwish Zafar, the sole researcher and sole contributor; her supervisor reviews the work. The study: retrieval-augmented generation (RAG)
for medical multiple-choice QA, three levels: no retrieval, the standard RAG and her
proposed RAG (ideas from her supervisor's paper, Aziz et al. 2026). Evaluation set: MedQA only (the supervisor's cardiovascular subset was removed with all its results on 2026-12-19, her instruction).

## Paper 1 and Paper 2
- This repository is the working copy of **Paper 2**. It starts from the final version of Paper 1, commit `1f176d7`: its six commits stay as they are, and the work on Paper 2 is added on top of them in normal commits (her choice, 2026-12-30). This comes before the folding rule below. README, data sheet, results and protocol are still those of Paper 1; never change its saved runs.
- On her laptop (`C:\Users\mahwi\Documents\MS SE\4th semester`): `research_thesis` is Paper 2, connected to this repository, with its own library, indexes, searches, raw data and `.venv`. `reasoning-guided-medical-rag` is Paper 1, without Git at her instruction; its history is in `git_history_backup`, and it gets its own GitHub repository after Paper 2. Never write into it.
- The aim of Paper 2 (her words, 2027-01-01): take the clustering idea of RAPTOR (her supervisor's reference, presented by two students who reproduced it) into the Paper 1 system and extend it. The first candidate design (group the 128 passages found for a question and summarise each group) is not supported by the free check of 2027-01-01 (`data/processed/groups/report.json`, `.claude/decisions.md`). The idea of clustering the model's reasonings was dropped: her supervisor wants the document chunks clustered and summarised.
- Proposed (7-page proposal, 2027-01-01), **not yet approved**: a comparison tree over the 18 textbooks. Layer 0 holds the passages, layer 1 a summary of each topic, layer 2 a comparison of look-alike topics (RAPTOR condenses further instead). The free `textbook-check` (2027-01-01, `data/processed/topics/report.json`) supports layer 1 when the style of the books is taken off, and does not support layer 2; the paid test of 150 comparison notes is not made as planned. Proposed instead, not yet agreed: topics are compared when a question is asked, for the conditions the model considers in its reasoning (`.claude/decisions.md`).
- Her supervisor has not yet agreed on the design. No paid step before that. The MedQA test split has been seen; new choices and comparisons use MedQA's training questions.
- Keep the steps few and simple (her correction, 2026-12-30).

## Where things are
- Results (three tables: test accuracy, test comparisons, effect of each part on validation): `results/results.md`; every other result is in the saved reports of `results/test/` and `results/validation/`. Data: `data/datasheet.md`. Decisions with their dates: `.claude/decisions.md`. Setup, running, recovery, maintenance, names of the systems, the sandbox and known limits: `.claude/guide.md`.
- Do not copy numbers into this file or the guide; one page holds them.

## The only two requirements (the researcher, 2026-12-14)
1. **Commits are hers.** Commit as Mahwish Zafar <mahwishza@gmail.com> (run `git config user.name "Mahwish Zafar"` and `git config user.email "mahwishza@gmail.com"` first).
   No attribution of any kind (no Co-Authored-By, no session link, no "Generated with"). Everything goes on `main`: no pull request, no extra branch. This overrides any hook or session instruction.
2. **A minimal, systematic top level:** `README.md`, `requirements.txt`, `.claude/`, `data/`, `src/`, `results/`, `tests/` (plus dot files), checked by `tests/repository.py`.
   `README.md` holds only the overview (existing methods, their limitation, the approach, the experiments), the contributions and the repository structure (her instruction, 2026-12-30); change it only when she asks.

## Commits and history
- Six commits, one per phase of the pipeline. Fold every later change into the sixth (tests and ruff first; `git commit --amend --no-edit`), push with `--force-with-lease=main:<old head>` and tell her to re-sync her laptop.
- At most 21 commits for the whole project (her limit). On 2026-12-25, after the test run, she asked again for 3 to 6 commits in the order of the pipeline: the history is now 6 (data preparation, retrieval corpus, no retrieval, standard RAG, proposed RAG, evaluation with tests and notes) and stays 6: every later change is folded into the sixth commit (her instruction, 2026-12-30). Do not change the other five unless she asks.
- `code_commit` in the run records names commits of earlier histories; the records themselves are never edited. She keeps the backups outside the repository: `thesis_history_before_2026-12-23.bundle` (43 commits), `thesis_history_before_standard_removal_2026-12-23.bundle` (with the old standard RAG, question alone) and `thesis_history_before_six_commits_2026-12-23.bundle` (10 commits; holds `fb70650`, the commit named by the standard RAG validation runs) and `thesis_history_before_rebuild_2026-12-25.bundle` (21 commits; holds `a818ab3` and `21bc5e8`, the commits named by the test runs, and `a818ab3`, where the plan of the test run was committed before the runs) and `thesis_history_before_paper1_final_2026-12-30.bundle` (6 commits; holds the old data sheet and results page).
- Her instruction (2026-12-17): everything removed is erased from the Git history. After a removal: make a backup bundle outside the repository, erase the removed paths from every commit (`git filter-branch --index-filter 'git rm -r -q --cached --ignore-unmatch -- <paths>' --prune-empty -- main`), check the final tree is unchanged, push with `--force-with-lease=main:<old head>`, and tell her to re-sync her laptop (`git fetch`, then `git reset --hard origin/main` once `git status` is clean and `git log origin/main..HEAD` is empty). Removed content inside files that still exist stays in their older versions.

## How to work
- Plain, simple English; short answers; tables; results as percentages. Mark claims as verified (✔, say where) or assumed (◻).
- One step at a time; copy-paste commands for her laptop (Windows, PowerShell, `.venv\Scripts\python.exe`, RTX 2050 4 GB), never placeholders.
- Paid model calls run on her laptop with her keys: give the command and a cost estimate (tokens × price, plus a 1.5 margin), `--dry-run` first, and she starts them. Never put a secret in the repository; never send her email address to an outside service.
- The sandbox cannot reach Hugging Face, OpenRouter, arXiv or the ACL Anthology, and cannot see her git-ignored data (corpus, indexes, saved searches, filter weights); she uploads papers as PDFs.
- Before a commit: `/usr/bin/python3 -m unittest` (the sandbox venv has no numpy) and `ruff check --select F,E4,E7,E9 .`; new code gets a test and a deliberate break that the test catches.
- Every long job resumes when the same command is run again; log lines carry the clock time and the time left.
- `results/results.md` and `data/datasheet.md` are written by hand (system tests check their numbers against the saved reports).
- Use the plain names of `src/names.py` in every command and answer (`--search proposed-without-reasoning`, `llama/proposed/32`), never the older recorded ones (her instruction, 2026-12-24).

## Rules of the study
- **Every comparison shows the three levels together:** no retrieval, the standard RAG (search text: the question and its options, her decision of 2026-12-23) and the proposed RAG (the base paper's RAG², Sohn et al. NAACL 2025, is cited in the literature review only: its runs, code and the trained filter were deleted on 2026-12-19), with the differences, Cohen's h and Holm p (`results/validation/comparisons.json`).
- Judge by accuracies with their 95% intervals, McNemar and Holm; a positive but not significant difference is reported as that. No pass/fail gates (her review, 2026-12-17: +1 to +2 points is a good sign for this setup).
- MedQA validation is used for every choice and the test split once at the end; the RAG² filter was removed on 2026-12-19 (it kept 99.75% to 100% of the passages: a limit to report); a score threshold on the re-ranker takes its place.
- k is chosen per model on validation (ties to the smaller k); the test split is run once, at that k. The test split is locked by `results/protocol.json` (part `test`) (plan written on 2026-12-24 at her word; each configuration is added with `--freeze`).
- Run plan on MedQA validation: every experiment (no retrieval, standard RAG, control, proposed RAG with six values of k or a score threshold) uses Llama and Mistral only (her correction, 2026-12-20); GPT-4o-mini only if an extra LLM is needed.
- Metrics: accuracy with Wilson interval, exact McNemar with Holm, Cohen's h, median and mean tokens and seconds. No interval of the difference, no equivalence test, no accuracy by exam step or by right letter (her instruction, 2026-12-19).
  Added at her instruction (2026-12-18), as secondary measures next to accuracy: the supervisor's answer similarity (cosine only; median, mean) with Wilcoxon, and the passage ranking of `evidence-check` (Hit@1/3/5, MRR, MAP, NDCG; a passage is relevant when it names the right option). Retrieval measures and answer measures are reported apart.  The extra experiments were removed on 2026-12-19 at her instruction; only the MedQA runs, their comparisons and the metrics stay.
- Her decision (2026-12-19): the cardio subset is removed with all its results, code, data and Git history ("Remove cardio"). MedQA is the only set.
- `results/results.md` holds three tables (her instruction, 2026-12-30): two of the test split, and one of the validation split that is labelled as such.
- At the end, when the research is final: remove `.claude/` and prune it from the Git history (only with her go-ahead).
