# Guide: setup, running, recovery and maintenance (2026-12-30)

The layout of the code is in the first lines of each file in `src/`; `src/main.py` lists the commands.

## Setup

Python 3.11 to 3.13. A graphics card is needed only to build the indexes and to retrieve in reasonable time.

```text
python -m venv .venv
python -m pip install -r requirements.txt
```

Activate the environment after the first line (Windows: `.venv\Scripts\activate`; Linux and macOS: `source .venv/bin/activate`). On Windows, install PyTorch with CUDA from the PyTorch website first. Put the key for the model calls in a file called `.env`, which Git ignores: `OPENROUTER_API_KEY=<your key>`.

## Running

The saved answers are in this repository, so every score can be checked without a key, a graphics card or the library. The tests calculate all of them again:

```text
python -m unittest
python -m src.main evaluate llama/proposed/32/test
```

To run the study from the start, use these steps in order. `--model` is `llama` or `mistral`.

```text
# 1. Questions and library (free; several hours)
python -m src.main prepare-medqa
python -m src.main build-corpus --source textbooks
python -m src.main build-corpus --source cpg
python -m src.main build-corpus --source pubmed
python -m src.main build-corpus --source pmc
python -m src.main check-leakage
python -m src.main build-index --encoder medcpt
python -m src.main build-index --encoder bge

# 2. No retrieval (paid); its answers are also the reasoning used in step 4
python -m src.main no_retrieval --model llama --allow-paid

# 3. Standard RAG, and its random-passage control (retrieval free, answers paid)
python -m src.main retrieve --search standard
python -m src.main standard --model llama --k 32 --allow-paid
python -m src.main standard --model llama --k 32 --control --allow-paid

# 4. Reasoning-guided RAG (retrieval free, answers paid)
python -m src.main retrieve --search proposed --model llama
python -m src.main proposed --model llama --k 32 --allow-paid

# 5. Scores and comparisons (free)
python -m src.main evaluate llama/proposed/32
python -m src.main compare --family example --pair llama/proposed/32 llama/standard/32
```

- Replace `--allow-paid` with `--dry-run` to see the estimated cost and the first prompt without sending anything.
- The other systems use `--search <name>` in `retrieve` and `proposed`, with the names in the table below.
- The commands use the validation split. The test split is locked in `results/protocol.json`, and each frozen test run can be made only once.
- `python -m src.main <command> --help` explains every option.

## Paper 2: the free checks

The passages found for each question (`group-check`). Free, on the laptop; about 15 minutes for each model. It needs the saved proposed searches, the two indexes and the corpus files.

```text
python -m pip install -r requirements.txt
python -m src.main group-check --model llama
python -m src.main group-check --model mistral
```

It writes `data/processed/groups/report.json` (numbers) and `examples_<model>.txt` (groups to read; not in Git, because it holds text of the sources). The measures are explained at the top of `src/retrieval/groups.py`. After a stop, the same command goes on.

The textbooks (`textbook-check`). Free, on the laptop, without an internet connection; about 45 minutes (estimated from a full-size run on made-up data in the sandbox). It needs the two indexes, the textbook passages and the saved Paper 1 answers.

```text
python -m src.main textbook-check
```

It writes `data/processed/topics/report.json` (numbers) and `examples.txt` (topics to read; not in Git). The measures are explained at the top of `src/retrieval/topics.py`. After a stop, the same command goes on: a finished grouping is not made again.

## If something stops

- **Run the same command again.** Answers, retrieval, index building and downloads continue from what is saved. No saved answer is paid for twice.
- Press Ctrl+C once to stop. A run first saves the answers that are already on their way.
- Two commands cannot write to the same folder. After a crash, wait two minutes and start the command again.
- `python -m tests.status --status --quick` checks every built file, search and run, and names the command that repairs it.

## Maintenance

- Before a commit, run `python -m unittest` and `ruff check --select F,E4,E7,E9 .`
- Do not edit or rename anything in `results/<split>/<model>/`. Each run records a fingerprint of its settings, and the tests calculate every saved report and comparison again.
- Keep a copy of `data/raw/` and `data/processed/` outside Git. NCBI replaces the PubMed baseline every year and PMC changes over time, so an identical library can only be rebuilt from the saved downloads.

## Names of the systems

The commands and result folders use short names.

| Name in the text | Name in the code |
|---|---|
| No retrieval | `no-retrieval` |
| Standard RAG | `standard` |
| Random-passage control | `random-passages` |
| Reasoning query | `reasoning-query` |
| Balanced retrieval and re-ranking | `proposed-without-fusion` |
| Question-guided RAG | `proposed-without-reasoning` |
| **Reasoning-guided RAG** | `proposed` |
| Reasoning-guided RAG with six sub-queries (tested, not used) | `proposed-with-subqueries` |
| Reasoning-guided RAG with a score cut-off (tested, not used) | `proposed-cutoff-<score>` |

## In the cloud sandbox
- The tests run with `/usr/bin/python3 -m unittest` (that Python has numpy and faiss). To save time, start `tests.library tests.search`, `tests.runs tests.status` and `tests.repository` side by side.
- There is no library, index, saved search or torch here: `python -m tests.status --status` shows six problems (four corpus files, two indexes), and `src/models/embeddings.py` cannot be tested with real models. Do not refactor it without a run on her laptop.

## Her laptop (Windows, PowerShell, `.venv\Scripts\python.exe`, RTX 2050 4 GB)
- MedCPT index: 6.1 hours, BGE index: about 4.2 hours for the 4.29 million passages. A changed corpus needs an empty index folder or `--restart`.
- `evidence-check`, `answer-similarity` and `show-answer` need the corpus files, so they run there.
- `git checkout -- <file>` brings back a lost `run.json`; without it a folder with answers is refused.

## Rules that protect the runs
- The older search codes inside `run.json` (for example `hybrid.baseline`) are part of the fingerprints and are never changed; `src/names.py` joins them to the plain names.
- The final test run (ten runs, 2026-12-25) is done. No further configuration should be frozen: the results have been seen.

## Known limits (of the design, not the code)
- **Hit@k, MRR, MAP and NDCG:** a passage counts as relevant when it names the right option. The question with its options names all four; the reasoning names the right option in 88.1% (Llama) and 94.4% (Mistral) of the 788 validation questions with short options.
- **Run-to-run noise:** the same one-passage prompt in two runs gave another letter in 3.3% (Llama) and 7.2% (Mistral) of the cases (temperature 0, seed 0).
- **Seconds per answer** include the waiting time of retries, so they are only a rough guide.
