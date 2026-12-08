# E1, no retrieval (`no_retrieval`)

<!-- Written by `python -m tests.system --update-readmes` from the saved run reports; do not edit by hand. -->

Accuracy is the share of questions answered correctly; an answer without a readable option letter counts as wrong. The interval is Wilson's 95% interval. Unreadable and cut off are answers without a readable letter and answers stopped by the 2,048-token limit (both counted wrong).

## MedQA validation (1,272 questions)

Always answering the most frequent letter scores 27.7%.

| Model | Accuracy | 95% interval | Unreadable | Cut off | Run folder |
|---|---|---|---|---|---|
| llama-3.1-8b-instruct | 67.0% | [64.3, 69.5] | 14 | 9 | `results/no_retrieval/medqa/validation/llama-3.1-8b-instruct` |
| mistral-small-3.2-24b-instruct | 81.4% | [79.1, 83.4] | 1 | 1 | `results/no_retrieval/medqa/validation/mistral-small-3.2-24b-instruct` |
| gpt-4o-mini-2024-07-18 | 81.6% | [79.4, 83.6] | 0 | 0 | `results/no_retrieval/medqa/validation/gpt-4o-mini-2024-07-18` |

Settings of these runs (from their run.json): prompt `rag2_cot_v1`; answer rule `standard`; temperature 0.0; seed 0; output limit 2,048 tokens; hosts: gpt-4o-mini-2024-07-18 on openai; llama-3.1-8b-instruct on deepinfra/fp8; mistral-small-3.2-24b-instruct on deepinfra/fp8/flex.
