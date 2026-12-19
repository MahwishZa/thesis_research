# Guide: layout, running, recovery, maintenance (2026-12-17)

## Layout
| Folder | Holds |
|---|---|
| `src/` | `main.py` (one entry point, `python -m src.main --help`), `runner.py` (the shared run loop: prompt, answer rule, resume, registry, the options and the dry-run/test-lock/paid-client steps every paid command shares), `utils.py`, `data/` (question sets), `retrieval/` (corpus, index, search, the Step-Down sub-queries that feed it), `models/` (OpenRouter client, encoders, filter), `pipelines/` (one small file per system: no_retrieval, standard, baseline, proposed), `evaluation/` (`metrics.py` the statistics and similarity functions; `evaluate.py` reports, comparisons, Hit@k, passage ranking, answer similarity and the loaders the checks share; the free checks that read a finished run and its saved search, one file each: `funnel.py` where the evidence is lost, `selection.py` option-balanced selection, `clusters.py` option clusters, `expansion.py` topic-cluster expansion, `show.py` whole answers with their passages) |
| `data/processed/` | committed: question files and reports, filter labels (`llama`, `mistral`); git-ignored: corpus chunks, indexes, saved searches, filter weights |
| `results/` | `README.md` (the one results page), one folder per system of `src/pipelines/` (`no_retrieval`, `standard`, `baseline`, `proposed`) and `retrieval/subqueries/` (the sub-query replies, made by `src/retrieval/subqueries.py`), each holding `<dataset>/<split>/<run>/`, `comparisons/` (4 files), `experiments.jsonl` (every run), `protocol.json`, `final_protocol.json` |
| `tests/` | one file per stage, each with the unit and the integration tests of its code: `library.py` (question sets, corpus, index), `search.py` (the searches and the sub-queries), `runs.py` (the run loop, the systems, the client, scores and comparisons), `filter.py` (the RAG² filter); `repository.py` checks the committed repository (layout, `results/README.md`, every report and comparison against the saved answers), `status.py` the real data on a laptop (`python -m tests.status --status`), `offline.py` has what lets the tests run without network, key or GPU (fake client, encoders, a small corpus and index; no test); `tests/__init__.py` lists the files `python -m unittest` loads |
| `.claude/` | `CLAUDE.md` (rules), `decisions.md` (one line per decision), this guide |

A run folder is `results/<system>/<dataset>/<split>/<model>_<design>_k<k>`, e.g. `llama_hybrid_k16`: model llama, mistral or gpt; design standard, rag2, hybrid, merge, pool or rag2_adaptive. `--model` still takes the full name (`llama-3.1-8b-instruct`).

## Running (laptop: PowerShell, `.venv\Scripts\python.exe`; paid steps need `--allow-paid`, always `--dry-run` first)
1. Questions: `prepare-medqa`. Library (hours, resumable): `build-corpus`, `check-leakage`, `audit-corpus`, `build-index --encoder medcpt` (and `--encoder bge` for hybrid: 2.7 h on her GPU, once).
2. Baselines: `no_retrieval` → `standard` → `retrieve --method medcpt.baseline --rationales <no_retrieval predictions>` → `filter-apply` → `baseline`.
3. The proposed RAG on MedQA validation, one model (example Llama; repeat with `mistral-small-3.2-24b-instruct` and `--filter mistral`):
```
python -m src.main retrieve --dataset medqa --method hybrid.baseline --rationales results\no_retrieval\medqa\validation\llama\predictions.jsonl
python -m src.main filter-apply --dataset medqa --filter llama --method hybrid.baseline --model llama-3.1-8b-instruct
python -m src.main proposed --dataset medqa --model llama-3.1-8b-instruct --method hybrid.baseline+filter --k 32 --workers 3 --dry-run
```
Then the same `proposed` line with `--allow-paid` in place of `--dry-run`. The search keeps the whole pool at k = 32, so one search serves every k (1, 2, 4, 8, 16, 32).
   - Merge (design 7): first `subqueries --dataset medqa --model <model> --allow-paid` (about $0.1), then `retrieve --method hybrid.stepdownpool --rationales ... --subqueries results\retrieval\subqueries\medqa\validation\<llama|mistral>\predictions.jsonl` (about 30 minutes per model), `filter-apply --method hybrid.stepdownpool`, `proposed --method hybrid.stepdownpool+filter`.
   - Step-Down pool: `retrieve --method medcpt.stepdownpool --rationales ... --subqueries ...`, then `filter-apply` and `proposed --method medcpt.stepdownpool+filter`.
   - Adaptive k: `proposed --method medcpt.baseline+filter --k 10 --tau 0.5`.
   - Free checks: `retrieval-check --ks 1,2,4,8,16,32 [--by-answer <no_retrieval run>]` (Hit@k margin of the right option over the wrong ones).
   - `metrics-report --model llama|mistral [--k 32] [--standard-k 1] [--lexical-only] [--skip-passages]` (free, no model call; the saved runs, and for the passages the corpus files and the BGE-small encoder, so the laptop): the result tables for the supervisor, the five systems side by side (no retrieval, standard RAG, RAG², hybrid, merge): accuracy; answer similarity to the right option (cosine, Jaccard, Jaro-Winkler); the explanation against the right and the chosen option; context relevance (question against each passage); grounding (explanation against each passage); consistency with the no-retrieval explanation; fixed and broken answers; tokens and seconds. Each as median / mean, with mean, median, mode, standard deviation, quartiles, minimum, maximum and a 95% interval of the mean in a statistics file, and Wilcoxon tests with the rank-biserial effect size and Holm p. Per-question rows go to `results/metrics/` (a value that does not exist is empty, never 0); embeddings are kept in `data/processed/semantic/` so a stopped run resumes. Example: `.venv\\Scripts\\python.exe -m src.main metrics-report --model llama`; `--lexical-only --skip-passages` runs anywhere.
   - `vector-index-check [--queries 500] [--k 32]` (free; the MedCPT index; the laptop; needs `pip install faiss-cpu`): builds the FAISS flat inner-product indexes (one for each source, 16-bit storage, exact, saved in `data/processed/index/medcpt/faiss/`, git-ignored) and checks on random query vectors that FAISS finds the same chunks in the same order as the NumPy search (and the time of each). `retrieve --backend faiss` uses them; the default stays `--backend numpy` until the check has been run on the laptop. Example: `.venv\\Scripts\\python.exe -m pip install faiss-cpu==1.16.1` then `.venv\\Scripts\\python.exe -m src.main vector-index-check`.
   - `evidence-check --run <run> [--run ...] --against <no_retrieval run>` (reads the passages each answer was given from the run itself and the corpus files; for the answers: right or wrong, the right and the chosen option named in the passages or not, the answers retrieval fixed and broke, and the overlap of the passages with the first run). Laptop, e.g. `.venv\Scripts\python.exe -m src.main evidence-check --run results\baseline\medqa\validation\llama_rag2_k16 --run results\proposed\medqa\validation\llama_hybrid_k16 --against results\no_retrieval\medqa\validation\llama`.
     It also prints the passages as a ranked list: Hit@1/3/5, MRR, MAP and NDCG (a passage counts as relevant when it names the right option; the control row counts a wrong option), the redundancy of the passages, and a Wilcoxon test on the per-question NDCG against the first run.
   - `show-answer --run <run> [--run ...] --id <question id> [--id ...] [--passages 16] [--words 60] [--tail 700]` (free; the corpus files, so the laptop): a question with the options, the right answer, what each run answered, the end of its saved step-by-step explanation and the passages it was given, each marked with the options whose text it contains (a string test). For the examples of the write-up. Code: `src/evaluation/show.py`. Example: `.venv\Scripts\python.exe -m src.main show-answer --run results\no_retrieval\medqa\validation\mistral --run results\proposed\medqa\validation\mistral_hybrid_k16 --id medqa-validation-00162`.
   - `answer-similarity --run <run> [--run ...]` (the supervisor's Table 6 and 7: cosine with BGE-small, token Jaccard and Jaro-Winkler of the answer to the right option, as median, mean and accuracy by selection; Wilcoxon on the per-question cosine). Free, needs torch, so the laptop; the BGE model loads once. Her runs end with a letter, so the answer text is the chosen option's text and the accuracy by selection equals the accuracy. Jaccard and Jaro-Winkler are also in every `report.json` (`answer_similarity`), with `by_exam_step` and `mean_tokens`.
4. Results: `evaluate <run folder> ...` writes `report.json` into each folder; `compare --pair <A> <B> ... --out results\comparisons\<file>.json --family <name>` adds or replaces one family of pairs (Holm over that family); then update `results/README.md` by hand (a test checks every number in it against the reports).

## Recovery (nothing is repeated that was finished)
- Run the **same command again**: runs, index builds, filter labels, filter training and filter-apply continue from what is saved; a finished run asked again is left as it is (nothing is asked, `run.json` and the registry stay).
- A search (`retrieve`) resumes in its expensive part only: the cross-encoder re-ranking is checkpointed per question (`*.partial.jsonl`), but the dense search before it starts again (about 5 minutes for hybrid, 30 for the merge, on the 1,272 MedQA questions: longer).
- Files are written whole (temporary file, then rename); a half-written last line of a growing JSONL file is cut off and asked again; checkpoints are `*.partial.jsonl` (git-ignored, deleted when the job finishes).
- Every run is recorded in `results/experiments.jsonl` with its settings hash; a run whose settings changed is refused, not mixed. The tests recompute every report and every committed comparison from the saved predictions, so a changed number is found.
- Saved searches and filtered searches say when they are stale (other questions, index, rationales, sub-queries or filter) and are refused until made again.

## Before a commit
`/usr/bin/python3 -m unittest` and `ruff check --select F,E4,E7,E9 .` (newer ruff versions without `--select` also list style notes: not errors of this project). New code gets a test and a deliberate break the test catches. Commits: Mahwish Zafar, on `main`, no attribution (see `CLAUDE.md`).

## Known issues and open points
- The MedQA-trained filters keep 99.75% (Llama, MedQA) to 100% of the passages (held-out AUC about 0.55, no signal in any checked feature): RAG² is effectively RAG² without a filter. Reported as a limit.
- Filter labels compare the perplexity of two different replies, not the paper's Eq. 4 (needs host-side scoring of a given text).
- `code_commit` in `results/experiments.jsonl` is provenance only (nothing reads it); the history rewrites of 2026-12-17 orphaned its values. Keep the file as it is.
- The default method of `proposed` is `hybrid.baseline+filter` (the main candidate; her supervisor decides the final design). Hybrid works with `baseline` (design 1) and `stepdownpool` (design 7, the merge); `hybrid.stepdown` is not supported. GPT-4o-mini is on hold for RAG² and the proposed RAG.
- The test split is locked by `results/final_protocol.json` (nothing frozen yet): test numbers are made once, at the end.
- Open for her decision: whether MedQA stays in the thesis (it stays for now), flattening `results/` to `<dataset>/<split>/<run>`, the history structure (limit 21).

- The library is 1.9% of the base paper's (textbooks and CPG are complete; PubMed is 20 of about 1,300 baseline files, PMC 9,813 articles). Most wrong answers without evidence in the prompt were never found by the search (`results/README.md` section 4, the note on approaches not kept). A larger library changes the index, so every saved search goes stale: build it in a copy (`--data data/lib2 --results results/lib2`), never in place.
- The diagnostics that read the corpus (`evidence-check`, `show-answer`) run on her laptop only (the corpus, index and saved searches are git-ignored); their outputs are copied into `results/README.md` by hand and are not recomputed by a test. The checks stay valid only while the saved searches are current.
- A commit must not hold a running run folder (`run.json` without `config_sha256` fails `tests/repository.py`): stop or finish every window before `git add -A results`, then `git pull --rebase` before the push (`results/experiments.jsonl` is appended by every run).
- The merge on MedQA is made for both models (six k each); the Llama and Mistral searches and their `filter-apply` are in the git-ignored `data/processed/retrieval/medqa/hybrid_stepdownpool*`.

## Her saved searches (checked on the laptop, 2026-12-17)
All saved searches (MedQA, validation) have `pool` and `dataset`; the cross-encoder ran in float16 and the filter in float32 in all of them. Only the 4 MedQA `rag2` and `rag2_filter` searches lack `rerank.against`: `reranked_against_rationale` still reads their `rerank.query` text (kept for as long as the MedQA runs stay). The `subqueries.counts` record of the sub-query searches was not checked: the code that refuses a search without it stays.

## The final clean sweep (planned, nothing below is removed yet)
Her statement (2026-12-17): every result in the repository is exploration on the validation split. Which of it enters the research is decided when the proposed design is final (her supervisor decides); the ablation study waits for that. Then she cleans the code, the results and the Git history and keeps only what the research needs.

| Part | Code | Results | Fate |
|---|---|---|---|
| Core of any final design: data, corpus, index, models, no retrieval, standard RAG, RAG², the filter, accuracy and paired tests | `src/data`, `corpus.py`, `indexer.py` (MedCPT), `model.py`, `embeddings.py`, `filter.py`, `pipelines/{no_retrieval,standard,baseline}.py`, `evaluate.py`, `metrics.py`, `runner.py`, `utils.py` | `no_retrieval/`, `standard/`, `baseline/`, `comparisons/medqa.json`, the filter reports | keep |
| Design 1, hybrid (main candidate) | BGE index (`build-index --encoder bge`), `fuse`, `FUSION_ALPHA` in `retriever.py` | `proposed/` `*_hybrid_*` (12 runs) | keep if hybrid or the merge is final |
| Design 2, Step-Down (and the pooled variant) | `retrieval/subqueries.py`, `parse_subqueries`, `subquery_lists`, `load_subqueries`, `pool_queries`, `--subqueries`, the `subqueries` command | `retrieval/subqueries/` (2 runs), used by the merge | remove unless the merge is final |
| Design 7, the merge | `hybrid.stepdownpool` (needs designs 1 and 2) | `proposed/` `*_merge_*` (12 runs) | keep only if the merge is final |
| Design 6, adaptive k | `minmax`, `above_threshold`, `--tau` | `proposed/` `*_rag2_adaptive_*` (2 runs) | optional |
| Analyses | `retrieval-check`, `evidence-check` | tables in `results/README.md`, `comparisons/medqa.json` | keep what the thesis quotes |
| MedQA results (earlier study) | the MedQA data and `prepare-medqa` stay: they are the study's only evaluation set and train the filter | `*/medqa/` (54 files), `comparisons/medqa.json`, 39 lines of `experiments.jsonl` | wait for her supervisor |
| Numbers on the results page that no repository command makes | the bootstrap of hybrid against RAG² and the optimism of the best k, the minimum detectable difference, the run-to-run noise | `results/README.md` section 2 and 4, `protocol.json` | add a command that makes them, or cut them |
| `.claude/` | the notes | none | removed at the end, with her go-ahead |
| Test split | locked by `results/final_protocol.json` | none | run once, after the design is final |

Cannot be removed now, and not relevant to the research pipeline (checked with `git ls-remote origin` on 2026-12-17 ✔):
- **Eight pull-request refs on GitHub** (`refs/pull/1/head` to `refs/pull/8/head`) still hold 3 to 302 commits each (the largest, number 8, has 302) of an earlier version of this work, written between 2026-09-11 and 2026-10-09 on a different topic (an Alzheimer's evaluation pool, Cochrane reviews and the like). None of them is in `main`. Their commits are authored "Claude <noreply@anthropic.com>" and carry `Co-Authored-By` and `Claude-Session` lines, which her rule of no attribution forbids. A force-push, closing a pull request or deleting a branch does not remove these refs, and nobody with access to the repository can delete them; only GitHub itself can.
- Facts from GitHub's public API on 2026-12-17 ✔: the repository is public, has no forks, stars, watchers or issues, and the eight pull requests are all closed (six merged, two not). Until they are gone, anyone with the link can read those commits.
- The ways to remove them (her choice, at the final clean sweep): (a) ask GitHub Support to remove the pull-request refs and the cached views of those commits (◻ the answer and its time are not known); (b) after the final history is built, delete this repository and create a new one with the same name, then push the final history (◻ complete, as the old objects go with the old repository; the link stays the same, stars, issues and forks do not carry over).
- The Git history also keeps older versions of every file that still exists (code and notes removed from a file survive in its older commits), and clones, forks and caches may hold copies.

Steps of way (b), once the final history is built and checked: (1) copy the repository folder as a backup outside the repository (it still holds the old history; delete the copy when she is sure); (2) on GitHub, Settings, General, Danger Zone, "Delete this repository"; (3) create a new empty repository with the same name (no README, no licence), public or private as she wants; (4) on her laptop: `git push -u origin main --force` from the rebuilt history; (5) add the supervisor again if the repository is private, and check that the Claude Code integration still has access. Until then, switching the repository to private (Settings, General, Danger Zone, "Change visibility") hides the old commits from the public at once and can be undone.

All of it stays until the final clean sweep, which rebuilds the history from the final tree in at most 21 commits, one per step of the research, so that no removed part is left in any commit of the new history.

### Draft of the final history (at most 21 commits, written 2026-12-17)
Built once, from the final tree, after the proposed design is final and the clean sweep is done (new root, then a push with `--force-with-lease`; the backup bundle goes outside the repository; her laptop is re-synced as in the guide). Each commit holds the code, tests and results of one step of the research, so no removed part is left in any commit. The list changes with the final design; 17 steps leave 4 spare:

| # | Commit | Holds |
|---|---|---|
| 1 | Data preparation | MedQA preparation, the data sheet |
| 2 | Retrieval corpus | the four sources, the audit and the leakage check |
| 3 | Indexes | MedCPT (and BGE if the final design uses it) |
| 4 | Level 1: no retrieval | the three models, the runner, the answer rule |
| 5 | Level 2a: standard RAG | k = 1 |
| 6 | The RAG² filter | labels, training, check, apply |
| 7 | Level 2b: RAG² | the base paper's method, k = 1 to 32 |
| 8 | Evaluation protocol | accuracy, Wilson, McNemar, Holm, Newcombe, the comparison files |
| 10 | Level 3: the proposed RAG | the final design only |
| 11 | Validation runs of the final design | k chosen on validation, the three levels together |
| 12 | Ablation study | code and runs (on hold) |
| 13 | Analyses | fixed and broken answers, passage overlap, evidence check, cost per correct answer |
| 14 | Results page and protocol | the one results page, `protocol.json`, `final_protocol.json` |
| 15 | Test split | run once at the frozen settings |
| 16 | Tests by area | only if kept apart from the steps above |
| 17 | Final clean-up | `.claude/` removed, with her go-ahead |

