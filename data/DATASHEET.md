# Data sheet

What the data of this study are, where they come from and what is known to be wrong with them. Every number is copied from a committed report
(`data/processed/*/report.json`, `corpus/leakage.json`); `python -m unittest` fails when this page and the reports disagree.

## Questions: MedQA-US

| | Train | Validation | Test |
|---|---|---|---|
| Questions | 10,178 | 1,272 | 1,273 |
| Use | training data of the RAG² filter only | every choice (settings, number of passages) | final evaluation, once per frozen configuration |

- Source: Hugging Face `awinml/medqa`, config `questions`, at commit `afdb980b627374a7f10a0a11ed68455596c52742`; the raw files are checked by SHA-256.
- The same sizes as the base paper's splits (RAG², Sohn et al., NAACL 2025, Table 1). Four options (A to D) per question.
- Cleaning changes the text only in form (Unicode NFC, invisible characters removed, whitespace collapsed); no question was removed. Train holds 2
  questions whose options repeat each other (flagged, kept).
- Correct letters in test: A 353, B 309, C 346, D 265. Always answering the most frequent letter scores about 27.7% on validation.
- The test split is locked in code (`results/final_protocol.json`).

The cardiovascular subset of MedQA (the supervisor's, used on validation from 2026-12-16) was removed on 2026-12-19 with all its results (her instruction).

## Retrieval library

| Source | Chunks | Made from |
|---|---|---|
| Textbooks | 133,846 | the 18 MedQA textbooks (12.8 million words), cut here into 128-word windows |
| Guidelines (CPG) | 605,538 | Self-BioRAG's `CPG_128` chunks as published (606,785 pieces; 1,247 exact repeats removed) |
| PubMed | 984,037 | 417,107 citations with an abstract, from 20 of NCBI's 2026 baseline files spread over the whole baseline (600,000 citations) |
| PMC | 494,195 | 9,813 open-access full texts (10,158 downloaded; scans of old print, retracted, not English, under 100 words and later versions skipped) |
| **All** | **2,217,616** | about 1.9% of the base paper's 116.7 million chunks |

- Chunks are a sliding window of 128 words moving 96 words at a time (32 words shared), as in the base paper. Text is cleaned like the questions.
- The chunk files are not in Git (rebuilt by `build-corpus`, checked by SHA-256 in `data/processed/corpus/report.json`). The PMC articles carry
  mixed licences (CC BY 6,265; CC BY-NC-ND 1,238; CC BY-NC 1,106; no code 715; CC BY-NC-SA 386; CC0 52; TDM 32; CC BY-ND 19), so the chunk files are kept out of Git.
- The index is one MedCPT article-encoder vector per chunk (`ncbi/MedCPT-Article-Encoder`, commit `d05a736da4bb84ee4057b7f7999485be6ed85465`,
  768 numbers in float16, texts cut at 512 tokens); rows in the order textbooks, guidelines, PubMed, PMC.

## Known limits

- **The library is small**: 1.9% of the paper's, and PubMed and PMC are spread samples, not the whole. Results are not comparable with the paper's in absolute terms.
- **PubMed is not limited to English**: 393,066 of its 417,107 abstracts are English (94.2%); the rest are in other languages (Russian, Chinese,
  German, French ...). PMC is limited to English. Other-language chunks are rarely retrieved by an English question, but they are in the index.
- **Question text in the library** (a run of 12 words shared with a chunk): train 27 of 10,178, validation 0 of 1,272, test 2 of 1,273 (one textbook, one
  guideline). These two are the only ones this check finds in the final evaluation set (a paraphrase would not be found); they are reported, not removed.
- `corpus/audit.json` (facts about chunk quality) is out of date until `python -m src.main audit-corpus` is run again on the current library;
  `python -m tests.status --status` says so.

## Files

| File | What | In Git |
|---|---|---|
| `raw/evaluation/<set>/` | the untouched source files of each question set (`medqa/`: the Hugging Face files) | no (SHA-256 in the reports) |
| `processed/evaluation/medqa/{train,validation,test}.jsonl`, `report.json` | the MedQA questions and how they were made | yes |
| `processed/corpus/report.json`, `leakage.json`, `audit.json` | counts, SHA-256 and checks of the library | yes |
| `processed/corpus/<source>.jsonl` | the chunks | no (rebuilt) |
| `processed/index/report.json`; `processed/index/medcpt/`, `bge/` | the index report; the vectors (MedCPT 768 numbers per chunk; BGE-small 384, scaled to length 1) | report only |
| `processed/retrieval/<dataset>/<method folder>/` | saved searches per question set, method, model and split; folders `question`, `rationale`, `balanced`, `rag2`, `hybrid_rag2` and each `_filter` | no (rebuilt, free, on a GPU) |
| `processed/filter/<name>/` (`llama`, `mistral`) | filter labels, training record, `signals.json`, `crossval.json`; `closed_book/` and `with_passage/` (the paid replies) and `weights/` stay out | records only |
