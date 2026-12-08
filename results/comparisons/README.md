# Paired comparisons

<!-- Written by `python -m tests.system --update-readmes` from the JSON files in this folder; do not edit by hand. -->

Each row compares two runs on the same questions: the difference is A minus B in percentage points; "only A right" and "only B right" count the questions that one run answered correctly and the other did not; p is McNemar's exact test, and Holm's p corrects it for the pairs tested together (one file = one family).

## no_retrieval_models.json

| A | B | Split | Questions | Accuracy A | Accuracy B | Difference | Only A right | Only B right | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| `no_retrieval/mistral-small-3.2-24b-instruct` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 81.4% | 67.0% | +14.4 points | 265 | 82 | < 0.0001 | < 0.0001 |
| `no_retrieval/gpt-4o-mini-2024-07-18` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 81.6% | 67.0% | +14.6 points | 267 | 81 | < 0.0001 | < 0.0001 |
| `no_retrieval/mistral-small-3.2-24b-instruct` | `no_retrieval/gpt-4o-mini-2024-07-18` | validation | 1,272 | 81.4% | 81.6% | -0.2 points | 103 | 106 | 0.8900 | 0.8900 |

Test: McNemar's exact test over questions; Holm over the pairs of this file; answer rule `standard`. Source: `results/comparisons/no_retrieval_models.json`.

