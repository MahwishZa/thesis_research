# LLM-only (closed-book) results

MedQA test split (1,273 questions), one prompt (`rag2_cot_v1`, the base paper's chain-of-thought prompt plus one answer-format line), temperature 0, seed 0, at most 1,024 output tokens, one answer per question. Configurations frozen in `results/final_protocol.json`; each run made once. Every number is copied from the `report.json` of its run folder; the runs are listed in `results/experiments.jsonl`.

Answer rule: one rule for the whole study (`STUDY_RULE` in `src/pipelines/llm_only.py`): the letter of the last "Answer" line, else of the last "answer is" phrase, and only when neither is found the letter after the last "Answer:" anywhere in the reply.

| Run | Accuracy | 95% interval (Wilson) | Readable answers | Cut off at the token limit | Always the most frequent letter | Folder |
|---|---|---|---|---|---|---|
| mistral-small-3.2-24b-instruct | 81.6% | [79.4, 83.7] | 1,271 / 1,273 | 5 | 27.7% | `results/llm_only/medqa/test/mistral-small-3.2-24b-instruct/` |
| gpt-4o-mini-2024-07-18 | 79.2% | [76.9, 81.3] | 1,273 / 1,273 | 0 | 27.7% | `results/llm_only/medqa/test/gpt-4o-mini-2024-07-18/` |
| llama-3.1-8b-instruct | 62.1% | [59.4, 64.7] | 1,252 / 1,273 | 13 | 27.7% | `results/llm_only/medqa/test/llama-3.1-8b-instruct/` |

Paired comparison on the same questions (`results/comparisons/closed_book_test_models.json`; exact McNemar test, Holm over the three pairs):

| Pair (A minus B) | Difference | Only A right | Only B right | p (McNemar) | p (Holm) |
|---|---|---|---|---|---|
| gpt-4o-mini-2024-07-18 minus mistral-small-3.2-24b-instruct | -2.4 points | 91 | 122 | 0.0396 | 0.0396 |
| gpt-4o-mini-2024-07-18 minus llama-3.1-8b-instruct | +17.1 points | 294 | 76 | 0.0000 | 0.0000 |
| mistral-small-3.2-24b-instruct minus llama-3.1-8b-instruct | +19.6 points | 315 | 66 | 0.0000 | 0.0000 |

Note on the answer rule: the rule was widened after the closed-book test runs (2026-12-05) so that a doubled label ("Final answer: Answer: X") is read; no reply was changed or asked again, only the reading. Llama-3.1-8B and Mistral Small 3.2 read the same before and after.
