# Guide: layout, running, recovery, maintenance, known issues (2026-12-24)

## Layout
| Folder or file | Holds |
|---|---|
| `src/main.py` | the one entry point: `python -m src.main --help` lists every command |
| `src/names.py` | the plain name of every search and run, next to the older name inside the saved files |
| `src/utils.py`, `src/runs.py` | files, hashing, logging; the run loop (resume, lock, test lock, experiment record) shared by every system |
| `src/data/preprocessing.py` | the MedQA question sets |
| `src/models/model.py`, `embeddings.py` | the OpenRouter client; the encoders (MedCPT, BGE-small) |
| `src/pipelines/` | the three systems: `no_retrieval.py`, `standard.py`, `proposed.py` |
| `src/retrieval/` | `corpus.py` (corpus build in recursive chunks, leakage and audit checks), `indexer.py` (index build and the FAISS index, the vector database), `retriever.py` (the searches: standard, reasoning query, hybrid fusion, Step-Down pool, re-ranking, score cut-off), `subqueries.py` (the Step-Down sub-queries) |
| `src/evaluation/evaluate.py` | the commands that read saved answers: `evaluate`, `compare`, `evidence-check`, `answer-similarity`, `measures`, `show-answer` |
| `src/evaluation/metrics.py` | the metrics: accuracy and the checks of a run, Hit@k, MRR, MAP, NDCG, the supervisor's cosine similarity, cost |
| `src/evaluation/statistics.py` | the statistics: Wilson interval, McNemar, Holm, Cohen's h, Wilcoxon |
| `data/processed/` | committed: question files and reports; git-ignored: corpus chunks, indexes (and `faiss/`), saved searches |
| `results/` | `README.md`; `validation/` and `test/` (`<model>/<system>/<k>-passages/`, `comparisons.json`, `measures.md`, `evidence.json`); `experiments.jsonl`, `protocol.json` |
| `tests/` | `python -m unittest` (fast, offline): `library.py`, `search.py`, `runs.py`, `repository.py` (the committed repository and its results), `status.py` (real data on a laptop: `python -m tests.status --status`), `offline.py` (fake client, encoders, a small fake corpus; no test) |
| `.claude/` | `CLAUDE.md` (rules), `decisions.md` (one line per decision), this guide |

A run is named `<model>/<system>/<passages>`, for example `llama/proposed/32` or `llama/no-retrieval` (`src/names.py`; the table of names is in `results/README.md`). Its folder is `results/<split>/<model>/<system>/<passages>-passages`. The older search codes inside `run.json` are part of the fingerprints and are never changed; they are still accepted in commands.

## Running (laptop: PowerShell, `.venv\Scripts\python.exe`; paid steps need `--allow-paid`, always `--dry-run` first; the cost estimate goes first)
1. Questions: `prepare-medqa`. Library (hours, resumable): `build-corpus --source textbooks|cpg|pubmed|pmc` (recursive chunks; each build prints `library so far: ... % of the paper's`, target 3%), `check-leakage`, `audit-corpus`, `build-index --encoder medcpt` (about 8.8 h for the 4.29 million rows on her GPU, from the benchmark of 2026-12-20) and `--encoder bge` (about 4.7 h; it ran at about 300 rows per second). A changed corpus needs an empty index folder or `--restart`.
2. No retrieval: `no_retrieval --model llama`.
3. Standard RAG: `retrieve --search standard`, then `standard --model llama --k 32`; the random-passage control: `standard --model llama --k 32 --control` (the same saved search, each question gets the passages of another question).
4. Proposed RAG: `retrieve --search proposed --model llama` (the model whose reasoning is searched; found by itself), then `proposed --model llama --k 32`.
5. Its ablations, `retrieve --search <name>` and then `proposed --search <name> --model llama --k 32`:
   - `reasoning-query` and `proposed-without-fusion`: `retrieve` needs `--model llama`.
   - `proposed-without-reasoning`: one search serves both models, so `retrieve` takes no `--model`.
   - `proposed-with-subqueries`: first `subqueries --model llama`, then `retrieve ... --model llama --subqueries <that run's predictions.jsonl>`.
   - A finished search is not made again: `retrieve` says so and stops at once. `--again` forces it; the runs made from the old search then no longer match it.
   - Score cut-off: `proposed ... --min-score=<value>` keeps, of the k passages, those at or above it (the search's .json holds the percentiles of the scores).
6. Free checks: `evaluate llama/proposed/32`, `compare --family <name> --pair llama/proposed/32 llama/standard/32` (saved in `results/<split>/comparisons.json`), `evidence-check` and `answer-similarity` (printed, and saved in `results/<split>/`), `measures --model llama`, `show-answer`, `vector-index-check`.

Every paid command with `--dry-run` prints the run's fingerprint, its estimated cost and the start of the first prompt (`--full-prompt` for all of it).

## The final test run (done on 2026-12-25; not run again)
- Ten frozen runs, listed in `results/protocol.json` (part `test`). A finished test run is refused if asked again, and no further configuration should be frozen: the results have been seen.
- The free scoring can be repeated from the saved answers: `evaluate`, `compare` (names ending in `/test`) and `measures --model llama --k 32 --split test` (Mistral: `--k 16`). `evidence-check` and `answer-similarity` need the corpus files and torch.

## Recovery
- Ctrl+C (press it once) stops a command with a message; answers already saved stay, and a run first waits for the answers already on their way and saves them, so nothing paid is asked again. A second Ctrl+C during that wait can lose them.
- Run the **same command again**: runs, searches, index builds and corpus downloads continue from what is saved; a finished run asked again is left as it is; a second window on the same run, search or index is refused; after a crash the same command works again within two minutes.
- A second command never touches a folder that is being written: the lock is checked before the answers are read or repaired.
- Any broken connection to a host is retried (6 times; a rate limit 20 times); then the run stops and resumes with the same command.
- An answer run needs the saved search and the corpus files, not the index files (about 10 GB): `retrieve` checks those by SHA-256. A search holds one FAISS index in memory at a time.
- Saved searches say when they are stale (other questions, index, reasoning or sub-queries, or a changed file) and are refused until made again.
- A run folder with answers but no `run.json` is refused: restore `run.json` from Git (`git checkout -- <file>`), or move the folder away.
- `python -m tests.status --status --quick` lists every built file, search and run with its state and the command that repairs it.
- The test split is locked by `results/protocol.json` (part `test`, list `runs`) and is run once.

## Maintenance
- Before a commit: `python -m unittest` (the sandbox: `/usr/bin/python3 -m unittest`) and `ruff check --select F,E4,E7,E9 .`; new code gets a test and a deliberate break that the test catches.
- After new runs update `results/README.md` by hand; `tests/repository.py` checks every quoted accuracy and difference against the saved reports.
- `__pycache__`, `.ruff_cache`, and the FAISS files are git-ignored and can be deleted at any time.

## Known issues (design, not code; found on 2026-12-23 from the saved runs)
- **Hit@k, MRR, MAP and NDCG read with care:** a passage counts as relevant when it names the right option. The standard query names all four options; the reasoning names the right option in 88.1% (Llama) and 94.4% (Mistral) of the 788 questions with short options and often favours one option.
- **Run-to-run noise:** the same one-passage prompt in two runs gave another letter in 3.3% (Llama) and 7.2% (Mistral) of the cases (temperature 0, seed 0). Differences of half a point, such as the hybrid fusion, are below it.
- Settings were chosen on validation; the final numbers are from the test split, run once on 2026-12-25 (`results/README.md`). It is not run again.
