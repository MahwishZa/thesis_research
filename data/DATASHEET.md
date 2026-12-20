# Data sheet

What the data of this study are, where they come from and what is known to be wrong with them. Every number is copied from a committed report
(`data/processed/*/report.json`, `corpus/leakage.json`); `python -m unittest` fails when this page and the reports disagree.

## Questions: MedQA-US

| | Train | Validation | Test |
|---|---|---|---|
| Questions | 10,178 | 1,272 | 1,273 |
| Use | not used for a choice (checked for leakage only) | every choice (settings, number of passages) | final evaluation, once per frozen configuration |

- Source: Hugging Face `awinml/medqa`, config `questions`, at commit `afdb980b627374a7f10a0a11ed68455596c52742`; the raw files are checked by SHA-256.
- The same sizes as the base paper's splits (RAG², Sohn et al., NAACL 2025, Table 1). Four options (A to D) per question.
- Cleaning changes the text only in form (Unicode NFC, invisible characters removed, whitespace collapsed); no question was removed. Train holds 2
  questions whose options repeat each other (flagged, kept).
- Correct letters in test: A 353, B 309, C 346, D 265. Always answering the most frequent letter scores about 27.7% on validation.
- The test split is locked in code (`results/protocol.json`).

The cardiovascular subset of MedQA (the supervisor's, used on validation from 2026-12-16) was removed on 2026-12-19 with all its results (her instruction).

## Retrieval library

| Source | Chunks | Made from |
|---|---|---|
| Textbooks | 121,547 | the 18 MedQA textbooks (12.8 million words) |
| Guidelines (CPG) | 634,964 | 36,848 full-text guidelines of `epfl-llm/guidelines` (Meditron; 1,073 not English and 49 under 50 words skipped; markdown heading marks removed) |
| PubMed | 2,218,183 | 985,485 citations with an abstract, from 45 of NCBI's 2026 baseline files spread over the whole baseline (retractions and errata skipped) |
| PMC | 1,318,649 | 28,317 open-access full texts (29,060 downloaded; scans of old print, retracted, not English, under 100 words and later versions skipped) |
| **All** | **4,293,343** | 3.68% of the base paper's 116.7 million chunks (the target was 3%) |

- Recursive chunks of at most 128 words, no overlap: a text is cut at line breaks first, then at sentence ends, then at 128 words, and short pieces are packed together.
- Cleaning drops a chunk under 20 words or with letters under 55% of its characters. Decontamination drops a chunk that shares a run of 10 words with any
  question of train, validation or test (textbooks 48, guidelines 46, PubMed 292, PMC 180 chunks). Both counts are in `data/processed/corpus/report.json`.
- The chunk files are not in Git (rebuilt by `build-corpus`, checked by SHA-256 in `data/processed/corpus/report.json`). The PMC articles carry
  mixed licences (CC BY 17,997; CC BY-NC-ND 3,749; CC BY-NC 3,316; no code 1,946; CC BY-NC-SA 1,040; CC0 131; TDM 93; CC BY-ND 44; CC BY-SA 1), and the
  guidelines differ by issuing body, so the chunk files are kept out of Git.
- The index is one MedCPT article-encoder vector per chunk (`ncbi/MedCPT-Article-Encoder`, commit `d05a736da4bb84ee4057b7f7999485be6ed85465`,
  768 numbers in float16, texts cut at 512 tokens) and one BGE-small vector (384 numbers); rows in the order textbooks, guidelines, PubMed, PMC.

## Known limits

- **The library is small**: 3.68% of the paper's, and PubMed and PMC are spread samples, not the whole. Results are not comparable with the paper's in absolute terms.
- **PubMed is not limited to English**: 922,856 of its 985,485 abstracts are English (93.6%); the rest are in other languages (Chinese, Russian,
  German, French ...). PMC is limited to English. Other-language chunks are rarely retrieved by an English question, but they are in the index.
- **Question text in the library** (a run of 12 words shared with a chunk): train 0 of 10,178, validation 0 of 1,272, test 0 of 1,273. A paraphrase would not be found.
- **Chunk quality** (`corpus/audit.json`): PubMed is clean (0.2% start in lower case, 0.1% without closing punctuation). Guidelines: no chunk holds a markdown heading
  (the marks were removed on 2026-12-19; before, 42.5% did) and 29.5% have no closing punctuation; PMC: 22.9% without closing punctuation (tables, lists); textbooks 11.0%.

## Files

| File | What | In Git |
|---|---|---|
| `raw/evaluation/<set>/` | the untouched source files of each question set (`medqa/`: the Hugging Face files) | no (SHA-256 in the reports) |
| `processed/evaluation/medqa/{train,validation,test}.jsonl`, `report.json` | the MedQA questions and how they were made | yes |
| `processed/corpus/report.json`, `leakage.json`, `audit.json` | counts, SHA-256 and checks of the library | yes |
| `processed/corpus/<source>.jsonl` | the chunks | no (rebuilt) |
| `processed/index/report.json`; `processed/index/medcpt/`, `bge/` | the index report; the vectors (MedCPT 768 numbers per chunk; BGE-small 384, scaled to length 1) | report only |
| `processed/retrieval/medqa/<search>/[<model>/]` | the saved searches: `options` (standard), `rationale` (reasoning query), `hybrid_rag2` (proposed), `hybrid_ordinary` (proposed without reasoning), `rag2` (without fusion), `hybrid_stepdown` (with sub-queries); a search made from a model's reasoning has a folder per model | no (rebuilt, free, on a GPU) |
