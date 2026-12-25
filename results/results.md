# Results

All results are on MedQA with two LLMs, Llama-3.1-8B and Mistral Small 3.2. Tables 1 and 2 use the test split (1,273 questions), with 32 passages for Llama and 16 for Mistral. Table 3 uses the validation split (1,272 questions).

In all tables, differences are in percentage points, p is from the exact McNemar test adjusted with the Holm method, and \* marks a significant difference (p < 0.05).

## Table 1. Accuracy (test split)

Accuracy in percent, with the 95% Wilson interval in brackets. **Change** is the difference from no retrieval.

| System | Retrieves with | Llama-3.1-8B | Change | Mistral Small 3.2 | Change |
|---|---|---|---|---|---|
| No retrieval | – | 63.2 [60.6, 65.8] | – | 80.4 [78.2, 82.5] | – |
| Random-passage control | Another question | 59.4 [56.7, 62.1] | −3.8\* | 80.1 [77.8, 82.2] | −0.3 |
| Standard RAG | Question and options | 64.4 [61.7, 67.0] | +1.2 | 79.7 [77.4, 81.9] | −0.7 |
| Question-guided RAG | Question and options | 67.7 [65.1, 70.2] | +4.5\* | 81.1 [78.9, 83.2] | +0.7 |
| **Reasoning-guided RAG** | Model's reasoning | **70.4 [67.8, 72.8]** | **+7.1\*** | **84.5 [82.4, 86.4]** | **+4.1\*** |

## Table 2. Paired comparisons (test split)

| Comparison | Llama: difference | p | Mistral: difference | p |
|---|---|---|---|---|
| Reasoning-guided RAG − no retrieval | +7.1\* | < 0.0001 | +4.1\* | < 0.0001 |
| Reasoning-guided RAG − standard RAG | +6.0\* | < 0.0001 | +4.8\* | < 0.0001 |
| Reasoning-guided RAG − question-guided RAG | +2.7\* | 0.040 | +3.4\* | 0.003 |
| Question-guided RAG − standard RAG | +3.3\* | 0.036 | +1.4 | 0.405 |
| Question-guided RAG − no retrieval | +4.5\* | 0.005 | +0.7 | 0.554 |
| Standard RAG − no retrieval | +1.2 | 0.466 | −0.7 | 0.561 |
| Standard RAG − random-passage control | +5.0\* | 0.002 | −0.4 | 1.000 |
| Random-passage control − no retrieval | −3.8\* | 0.008 | −0.3 | 1.000 |

## Table 3. Effect of each part (validation split)

These are not test results. The parts were added one after another, and each row compares a system with the one before it, at the same number of passages.

| Part added | Compared with | Passages | Llama: difference | p | Mistral: difference | p |
|---|---|---|---|---|---|---|
| Reasoning as the query | Standard RAG | 8 | +4.2\* | 0.005 | +4.3\* | 0.0001 |
| Reasoning as the query | Standard RAG | 32 | +5.6\* | 0.0003 | +4.4\* | < 0.0001 |
| Balanced retrieval and re-ranking | Reasoning query | 8 | +3.3 | 0.052 | +1.9 | 0.173 |
| Balanced retrieval and re-ranking | Reasoning query | 32 | +2.6 | 0.142 | +0.9 | 0.784 |
| Second encoder | Balanced retrieval and re-ranking | 8 | +0.6 | 1.000 | −0.9 | 0.784 |
| Second encoder | Balanced retrieval and re-ranking | 32 | +0.5 | 1.000 | +0.5 | 0.784 |

## Files

The saved answers and reports are in `results/test/` and `results/validation/`. In the folder names, `proposed` is reasoning-guided RAG and `proposed-without-reasoning` is question-guided RAG.
