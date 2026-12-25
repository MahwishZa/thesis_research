# Data sheet

Every number on this page comes from the saved reports in `data/processed/`.

## 1. Retrieval library

| Source | Documents | Passages | Share | Origin |
|---|---|---|---|---|
| Textbooks | 18 books | 121,547 | 2.8% | MedQA (Hugging Face `awinml/medqa`) |
| Guidelines | 36,848 guidelines | 634,964 | 14.8% | Meditron project (Hugging Face `epfl-llm/guidelines`) |
| PubMed | 985,485 abstracts | 2,218,183 | 51.7% | 45 files of the 2026 PubMed baseline |
| PMC | 28,317 full articles | 1,318,649 | 30.7% | Open-access part of PubMed Central |
| **Total** | | **4,293,343** | **100.0%** | |

## 2. MedQA questions

Four-option questions in the style of the United States Medical Licensing Examination (USMLE).

| Split | Questions | Use |
|---|---|---|
| Training | 10,178 | Checks only; no model was trained |
| Validation | 1,272 | All choices, such as the number of passages |
| Test | 1,273 | Final comparison only |

Source: Hugging Face `awinml/medqa`, version `afdb980b627374a7f10a0a11ed68455596c52742`. The validation split is called the development set in the original release.

## 3. Preprocessing

**Questions and library texts**
- Characters were brought to one standard form (Unicode NFC).
- Invisible characters and repeated spaces were removed.
- No text was reworded, and no question was removed.

**Library only**
- Retracted PubMed records and corrections were left out, and so were retracted PMC articles.
- Guidelines and PMC articles that are not in English were left out.
- Guidelines under 50 words and PMC articles under 100 words were left out.
- PubMed is not limited to English: 922,856 of its 985,485 abstracts belong to English articles (93.6%).

## 4. Chunking

- Documents were divided into passages of at most 128 words, without overlap.
- The text was split at line ends first, then at sentence ends, and otherwise at the word limit.
- Passages under 20 words were removed.
- Passages in which letters make up less than 55% of the characters were removed, such as tables of numbers.
- Repeated passages within a source were removed.
- Passages that share 10 words in a row with a MedQA question were removed (566 passages).
- A second check found no question that shares 12 words in a row with a passage (0 of 12,723). A reworded question could still be present.

## 5. Indexing

- MedCPT, the medical encoder (`ncbi/MedCPT-Article-Encoder`), gives vectors of 768 numbers.
- BGE-small, the general encoder (`BAAI/bge-small-en-v1.5`), gives vectors of 384 numbers.
- Each encoder turned every passage into one vector, using at most 512 tokens.
- The vectors are stored as 16-bit numbers, in the order textbooks, guidelines, PubMed, PMC.
- FAISS compares the query with every passage, without approximation.

## 6. Structure of the data folder

```text
data/
├── datasheet.md
├── raw/                          original downloads, never changed        (not in Git)
└── processed/
    ├── evaluation/medqa/         train, validation and test questions, report
    ├── corpus/
    │   ├── <source>.jsonl        passages: textbooks, cpg (guidelines), pubmed, pmc   (not in Git)
    │   └── report, leakage, audit (.json)   counts and checks
    ├── index/
    │   ├── medcpt/, bge/         vectors of the two encoders             (not in Git)
    │   └── report.json           settings of the two indexes
    └── retrieval/                passages found for each question        (not in Git)
```

The passages are not in Git because the licences of the sources differ. The code rebuilds them from the saved downloads in `raw/`, and their SHA-256 values are in `processed/corpus/report.json`. The guidelines, the textbooks and the questions are pinned to one version. PubMed and PMC change over time, so an identical library needs the saved downloads.
