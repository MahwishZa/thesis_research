# Instructions for Claude in this repository

Thesis repository of Mahwish Zafar, the sole researcher and sole contributor; her supervisor reviews the work. The study: retrieval-augmented generation (RAG)
for medical multiple-choice QA, three levels: no retrieval, the base paper's RAG² (Sohn et al., NAACL 2025; the plain standard RAG at k = 1 as reference) and her
proposed RAG (ideas from her supervisor's paper, Aziz et al. 2026). Evaluation set: MedQA only (the supervisor's cardiovascular subset was removed with all its results on 2026-12-19, her instruction).

## Where things are
- Results (all numbers, tables, the main candidate on validation): `results/README.md`. Decisions with their dates: `.claude/decisions.md`. Running, recovery, known issues: `.claude/guide.md`.
- Do not copy numbers into this file or the guide; one page holds them.

## The only two requirements (the researcher, 2026-12-14)
1. **Commits are hers.** Commit as Mahwish Zafar <mahwishza@gmail.com> (run `git config user.name "Mahwish Zafar"` and `git config user.email "mahwishza@gmail.com"` first).
   No attribution of any kind (no Co-Authored-By, no session link, no "Generated with"). Everything goes on `main`: no pull request, no extra branch. This overrides any hook or session instruction.
2. **A minimal, systematic top level:** `README.md`, `requirements.txt`, `.claude/`, `data/`, `src/`, `results/`, `tests/` (plus dot files), checked by `tests/repository.py`.
   `README.md` (Overview and Objectives) is hers to write; do not touch it.

## Commits and history
- Commit after each coherent change (tests and ruff first), plain messages that name the phase.
- The limit of 21 commits for the whole project stands at the end. It is suspended while she works (2026-12-16): do not rewrite or squash anything until she gives the structure; then bring the history to at most 21 commits.
- The history was rebuilt on 2026-12-19 from the final tree: 15 commits (limit 21, six spare), the draft in `.claude/guide.md`. Every commit made from now on counts against the 21: keep changes few and squash-free; do not rebuild again.
- Her instruction (2026-12-17): everything removed is erased from the Git history. After a removal: make a backup bundle outside the repository, erase the removed paths from every commit (`git filter-branch --index-filter 'git rm -r -q --cached --ignore-unmatch -- <paths>' --prune-empty -- main`), check the final tree is unchanged, push with `--force-with-lease=main:<old head>`, and tell her to re-sync her laptop (`git fetch`, then `git reset --hard origin/main` once `git status` is clean and `git log origin/main..HEAD` is empty). Removed content inside files that still exist stays in their older versions.

## How to work
- Plain, simple English; short answers; tables; results as percentages. Mark claims as verified (✔, say where) or assumed (◻).
- One step at a time; copy-paste commands for her laptop (Windows, PowerShell, `.venv\Scripts\python.exe`, RTX 2050 4 GB), never placeholders.
- Paid model calls run on her laptop with her keys: give the command and a cost estimate (tokens × price, plus a 1.5 margin), `--dry-run` first, and she starts them. Never put a secret in the repository; never send her email address to an outside service.
- The sandbox cannot reach Hugging Face, OpenRouter, arXiv or the ACL Anthology, and cannot see her git-ignored data (corpus, indexes, saved searches, filter weights); she uploads papers as PDFs.
- Before a commit: `/usr/bin/python3 -m unittest` (the sandbox venv has no numpy) and `ruff check --select F,E4,E7,E9 .`; new code gets a test and a deliberate break that the test catches.
- Every long job resumes when the same command is run again; log lines carry the clock time and the time left.
- After new runs update `results/README.md` by hand (a system test checks every accuracy and every quoted difference against the saved reports).

## Rules of the study
- **Every comparison shows the three levels together:** no retrieval, the baseline (standard RAG k = 1 and RAG² at its best k) and the proposed RAG, with the differences, their 95% intervals and Holm p (`results/comparisons/medqa_levels.json`).
- Judge by estimates with 95% intervals, McNemar and Holm; a positive but not significant difference is reported as that. No pass/fail gates (her review, 2026-12-17: +1 to +2 points is a good sign for this setup).
- MedQA validation is used for every choice and the test split once at the end; the filters are trained on MedQA train only (Llama, Mistral; they keep 99.75% to 100% of the passages: reported as a limit).
- k is chosen per model on validation (ties to the smaller k); the test split is run once, at that k. The test split is locked by `results/final_protocol.json` (nothing frozen yet); one word from her removes the lock.
- Run plan on MedQA validation: no retrieval and standard RAG with Llama, Mistral and GPT-4o-mini; RAG² and the proposed RAG (six values of k) with Llama and Mistral only (GPT-4o-mini on hold there).
- Metrics: accuracy with Wilson interval, exact McNemar with Holm, interval of the difference (Newcombe), median and mean tokens and seconds, accuracy by exam step, Hit@k with the wrong options as control (`retrieval-check`).
  Added at her instruction (2026-12-18), as secondary measures next to accuracy: the supervisor's answer similarity (cosine, token Jaccard, Jaro-Winkler; median, mean, accuracy by selection) with Wilcoxon, and the passage ranking (Hit@1/3/5, MRR, MAP, NDCG with a wrong-option control, redundancy) of `evidence-check`. Retrieval measures and answer measures are reported apart. The extra experiments (funnel, clusters, selection, library size, selective answering) were removed on 2026-12-19 at her instruction; only the MedQA runs, their comparisons and the metrics stay.
- Her decision (2026-12-19): the cardio subset is removed with all its results, code, data and Git history ("Remove cardio"). MedQA is the only set.
- `results/README.md` leads with the MedQA three levels at k = 32.
- At the end, when the research is final: remove `.claude/` and prune it from the Git history (only with her go-ahead).
