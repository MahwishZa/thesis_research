# E2, standard RAG (`standard`)

<!-- Written by `python -m tests.system --update-readmes` from the saved run reports; do not edit by hand. -->

Accuracy is the share of questions answered correctly; an answer without a readable option letter counts as wrong. The interval is Wilson's 95% interval. Unreadable and cut off are answers without a readable letter and answers stopped by the 2,048-token limit (both counted wrong).

## MedQA validation (1,272 questions)

Always answering the most frequent letter scores 27.7%.

| Model | Search | k | Passages per question | No passage | Accuracy | 95% interval | Unreadable | Cut off | Run folder |
|---|---|---|---|---|---|---|---|---|---|
| llama-3.1-8b-instruct | medcpt | 1 | 1.00 | 0 | 65.3% | [62.7, 67.9] | 15 | 6 | `results/standard/medqa/validation/llama-3.1-8b-instruct__medcpt-k1` |
| mistral-small-3.2-24b-instruct | medcpt | 1 | 1.00 | 0 | 80.5% | [78.2, 82.6] | 1 | 1 | `results/standard/medqa/validation/mistral-small-3.2-24b-instruct__medcpt-k1` |

Settings of these runs (from their run.json): prompt `rag_baseline_v1`; answer rule `standard`; temperature 0.0; seed 0; output limit 2,048 tokens; hosts: llama-3.1-8b-instruct on deepinfra/fp8; mistral-small-3.2-24b-instruct on deepinfra/fp8/flex.
