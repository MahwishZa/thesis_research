# Paired comparisons

<!-- Written by `python -m tests.system --update-readmes` from the JSON files in this folder; do not edit by hand. -->

Each row compares two runs on the same questions: the difference is A minus B in percentage points; "only A right" and "only B right" count the questions that one run answered correctly and the other did not; p is McNemar's exact test, and Holm's p corrects it for the pairs tested together (one file = one family).

## baseline_vs_others.json

| A | B | Split | Questions | Accuracy A | Accuracy B | Difference | Only A right | Only B right | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k1` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 66.7% | 67.0% | -0.3 points | 54 | 58 | 0.7770 | 1.0000 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k2` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 66.9% | 67.0% | -0.1 points | 79 | 80 | 1.0000 | 1.0000 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k4` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 67.0% | 67.0% | +0.0 points | 93 | 93 | 1.0000 | 1.0000 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k8` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 67.5% | 67.0% | +0.5 points | 112 | 105 | 0.6839 | 1.0000 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k16` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 68.5% | 67.0% | +1.6 points | 138 | 118 | 0.2350 | 1.0000 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k32` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 69.9% | 67.0% | +2.9 points | 150 | 113 | 0.0262 | 0.1837 |
| `baseline/llama-3.1-8b-instruct__medcpt.baseline+filter-k1` | `standard/llama-3.1-8b-instruct__medcpt-k1` | validation | 1,272 | 66.7% | 65.3% | +1.3 points | 170 | 153 | 0.3734 | 1.0000 |

Test: McNemar's exact test over questions; Holm over the pairs of this file; answer rule `standard`. Source: `results/comparisons/baseline_vs_others.json`.

## no_retrieval_models.json

| A | B | Split | Questions | Accuracy A | Accuracy B | Difference | Only A right | Only B right | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| `no_retrieval/mistral-small-3.2-24b-instruct` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 81.4% | 67.0% | +14.4 points | 265 | 82 | < 0.0001 | < 0.0001 |
| `no_retrieval/gpt-4o-mini-2024-07-18` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 81.6% | 67.0% | +14.6 points | 267 | 81 | < 0.0001 | < 0.0001 |
| `no_retrieval/mistral-small-3.2-24b-instruct` | `no_retrieval/gpt-4o-mini-2024-07-18` | validation | 1,272 | 81.4% | 81.6% | -0.2 points | 103 | 106 | 0.8900 | 0.8900 |

Test: McNemar's exact test over questions; Holm over the pairs of this file; answer rule `standard`. Source: `results/comparisons/no_retrieval_models.json`.

## standard_vs_no_retrieval.json

| A | B | Split | Questions | Accuracy A | Accuracy B | Difference | Only A right | Only B right | p | Holm p |
|---|---|---|---|---|---|---|---|---|---|---|
| `standard/llama-3.1-8b-instruct__medcpt-k1` | `no_retrieval/llama-3.1-8b-instruct` | validation | 1,272 | 65.3% | 67.0% | -1.7 points | 151 | 172 | 0.2658 | 0.5315 |
| `standard/mistral-small-3.2-24b-instruct__medcpt-k1` | `no_retrieval/mistral-small-3.2-24b-instruct` | validation | 1,272 | 80.5% | 81.4% | -0.9 points | 72 | 83 | 0.4219 | 0.5315 |
| `standard/gpt-4o-mini-2024-07-18__medcpt-k1` | `no_retrieval/gpt-4o-mini-2024-07-18` | validation | 1,272 | 80.3% | 81.6% | -1.3 points | 58 | 75 | 0.1651 | 0.4952 |

Test: McNemar's exact test over questions; Holm over the pairs of this file; answer rule `standard`. Source: `results/comparisons/standard_vs_no_retrieval.json`.
