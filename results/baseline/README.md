# E3, the base-paper RAG² (`baseline`)

<!-- Written by `python -m tests.system --update-readmes` from the saved run reports; do not edit by hand. -->

Accuracy is the share of questions answered correctly; an answer without a readable option letter counts as wrong. The interval is Wilson's 95% interval. Unreadable and cut off are answers without a readable letter and answers stopped by the 2,048-token limit (both counted wrong).

## MedQA validation (1,272 questions)

Always answering the most frequent letter scores 27.7%.

| Model | Search | k | Passages per question | No passage | Accuracy | 95% interval | Unreadable | Cut off | Run folder |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b-instruct | medcpt.baseline+filter | 1 | 0.36 | 816 | 66.7% | [64.0, 69.2] | 17 | 12 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k1` |
| llama-3.1-8b-instruct | medcpt.baseline+filter | 2 | 0.74 | 665 | 66.9% | [64.3, 69.4] | 19 | 13 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k2` |
| llama-3.1-8b-instruct | medcpt.baseline+filter | 4 | 1.50 | 525 | 67.0% | [64.3, 69.5] | 19 | 14 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k4` |
| llama-3.1-8b-instruct | medcpt.baseline+filter | 8 | 3.04 | 405 | 67.5% | [64.9, 70.0] | 25 | 19 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k8` |
| llama-3.1-8b-instruct | medcpt.baseline+filter | 16 | 6.24 | 289 | 68.5% | [66.0, 71.0] | 25 | 19 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k16` |
| llama-3.1-8b-instruct | medcpt.baseline+filter | 32 | 12.52 | 197 | 69.9% | [67.3, 72.4] | 24 | 20 | `results/baseline/medqa/validation/llama-3.1-8b-instruct__medcpt.baseline+filter-k32` |

Settings of these runs (from their run.json): prompt `rag_baseline_v1`; answer rule `standard`; temperature 0.0; seed 0; output limit 2,048 tokens; hosts: llama-3.1-8b-instruct on deepinfra/fp8.
