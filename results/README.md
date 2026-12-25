# Results

**Status (2026-12-25): all planned validation runs are finished: no retrieval, the standard RAG, its random-passage control, the proposed RAG and its ablations. The final test run is done: see the next section.** The sections after it are validation results. MedQA validation (1,272 questions), both readers. The proposed RAG is best at k = 32 for Llama (72.4%) and at k = 16 for Mistral (87.1%). The version with sub-queries and the score cut-offs are design variants, tested and not adopted. Every accuracy is the saved report; `tests/repository.py` checks the numbers against the `report.json` of every run and `results/validation/comparisons.json`. Validation is used for every choice.

The three levels are shown together in every comparison: **no retrieval**, the **standard RAG** and the **proposed RAG** (`.claude/guide.md` has the commands, `results/protocol.json` the written plan).

## Final results: test split (1,273 questions, run once, 2026-12-25)

Ten frozen runs (`results/protocol.json`, part `test`). Number of passages chosen on validation: Llama 32, Mistral 16; every system with passages gets the same number.

| System | Llama-3.1-8B (k = 32) | Mistral Small 3.2 (k = 16) |
|---|---|---|
| No retrieval | 63.2% [60.6, 65.8] | 80.4% [78.2, 82.5] |
| Standard RAG | 64.4% [61.7, 67.0] | 79.7% [77.4, 81.9] |
| Random passages | 59.4% [56.7, 62.1] | 80.1% [77.8, 82.2] |
| Proposed RAG | 70.4% [67.8, 72.8] | 84.5% [82.4, 86.4] |
| Proposed RAG without reasoning | 67.7% [65.1, 70.2] | 81.1% [78.9, 83.2] |

| Family | Comparison | Difference (points), Cohen's h, Holm p | Only first / only second right |
|---|---|---|---|
| main_llama | llama/proposed/32 minus llama/no-retrieval | +7.1, h +0.15, < 0.0001 | 190 / 99 |
| main_llama | llama/proposed/32 minus llama/standard/32 | +6.0, h +0.13, < 0.0001 | 207 / 131 |
| main_llama | llama/standard/32 minus llama/no-retrieval | +1.2, h +0.02, 0.466 | 192 / 177 |
| main_mistral | mistral/proposed/16 minus mistral/no-retrieval | +4.1, h +0.11, < 0.0001 | 105 / 53 |
| main_mistral | mistral/proposed/16 minus mistral/standard/16 | +4.8, h +0.13, < 0.0001 | 124 / 63 |
| main_mistral | mistral/standard/16 minus mistral/no-retrieval | -0.7, h -0.02, 0.561 | 90 / 99 |
| reasoning_llama | llama/proposed/32 minus llama/proposed-without-reasoning/32 | +2.7, h +0.06, 0.040 | 147 / 113 |
| reasoning_llama | llama/proposed-without-reasoning/32 minus llama/standard/32 | +3.3, h +0.07, 0.036 | 171 / 129 |
| reasoning_llama | llama/proposed-without-reasoning/32 minus llama/no-retrieval | +4.5, h +0.09, 0.005 | 190 / 133 |
| reasoning_mistral | mistral/proposed/16 minus mistral/proposed-without-reasoning/16 | +3.4, h +0.09, 0.003 | 102 / 59 |
| reasoning_mistral | mistral/proposed-without-reasoning/16 minus mistral/standard/16 | +1.4, h +0.04, 0.405 | 98 / 80 |
| reasoning_mistral | mistral/proposed-without-reasoning/16 minus mistral/no-retrieval | +0.7, h +0.02, 0.554 | 96 / 87 |
| random_passages_llama | llama/standard/32 minus llama/random-passages/32 | +5.0, h +0.10, 0.002 | 210 / 146 |
| random_passages_llama | llama/random-passages/32 minus llama/no-retrieval | -3.8, h -0.08, 0.008 | 138 / 187 |
| random_passages_mistral | mistral/standard/16 minus mistral/random-passages/16 | -0.4, h -0.01, 1.000 | 96 / 101 |
| random_passages_mistral | mistral/random-passages/16 minus mistral/no-retrieval | -0.3, h -0.01, 1.000 | 76 / 80 |

**Reading**
- ✔ The proposed RAG is above no retrieval (+7.1 Llama, +4.1 Mistral) and above the standard RAG (+6.0, +4.8), all significant.
- ✔ The standard RAG does not differ significantly from no retrieval (+1.2, -0.7).
- ✔ The reasoning adds to the same pipeline (+2.7, +3.4, both significant).
- ✔ **Differs from validation (Llama):** the pipeline without reasoning is above no retrieval (+4.5) and above the standard RAG (+3.3), both significant; on validation neither was. For Llama the retrieval steps account for more of the gain than the reasoning query; for Mistral they are not significant without it.
- ✔ **Differs from validation (Llama):** the standard RAG is above random passages (+5.0, significant). For Mistral the two do not differ (-0.4).
- ✔ Random passages lower Llama (-3.8, significant) and leave Mistral unchanged (-0.3).
- Secondary measures: `results/test/evidence.json` (ranking of the passages) and `results/test/similarity.json` (answer similarity); tables in `results/test/measures.md`.

## 1. The three levels at k = 32 (accuracy, Wilson 95% interval)

| Reader | No retrieval | Standard RAG, k = 32 | Random-passage control, k = 32 | Reasoning query, k = 32 | Proposed RAG, k = 32 |
|---|---|---|---|---|---|
| Llama-3.1-8B | 65.8% [63.2, 68.4] | 63.8% [61.1, 66.4] | 60.9% [58.2, 63.6] | 69.3% [66.8, 71.8] | 72.4% [69.9, 74.8] |
| Mistral Small 3.2 | 82.9% [80.7, 84.8] | 81.1% [78.9, 83.2] | 81.4% [79.1, 83.4] | 85.5% [83.5, 87.4] | 86.9% [85.0, 88.7] |

## 2. Accuracy of every run (MedQA validation, 1,272 questions)

#### medqa: llama-3.1-8b-instruct

| System | no passages | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| No retrieval | 65.8% |  |  |  |  |  |  |
| Standard RAG |  | 62.1% | 62.1% | 62.5% | 63.8% | 63.4% | 63.8% |
| Random-passage control |  |  |  |  |  |  | 60.9% |
| Reasoning query |  |  |  |  | 68.0% |  | 69.3% |
| Proposed RAG without reasoning | |  |  |  |  |  | 66.3% |
| Proposed RAG without fusion |  |  |  |  | 71.3% |  | 71.9% |
| Proposed RAG with sub-queries |  | 68.0% | 69.6% | 69.7% | 70.6% | 69.6% | 70.7% |
| Cut-off 6 |  |  |  |  |  |  | 71.8% |
| Cut-off 8 |  |  |  |  |  |  | 71.7% |
| Cut-off 10.5 |  |  |  |  |  |  | 72.6% |
| Proposed RAG |  | 67.3% | 70.0% | 70.0% | 71.9% | 71.9% | 72.4% |

#### medqa: mistral-small-3.2-24b-instruct

| System | no passages | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| No retrieval | 82.9% |  |  |  |  |  |  |
| Standard RAG |  | 79.2% | 79.0% | 79.7% | 79.3% | 80.2% | 81.1% |
| Random-passage control |  |  |  |  |  |  | 81.4% |
| Reasoning query |  |  |  |  | 83.6% |  | 85.5% |
| Proposed RAG without reasoning | |  |  |  |  |  | 83.4% |
| Proposed RAG without fusion |  |  |  |  | 85.5% |  | 86.5% |
| Proposed RAG with sub-queries |  | 82.8% | 84.0% | 85.1% | 85.4% | 85.8% | 86.0% |
| Cut-off 6 |  |  |  |  |  | 86.5% |  |
| Cut-off 8 |  |  |  |  |  | 86.0% |  |
| Cut-off 10.5 |  |  |  |  |  | 85.8% |  |
| Proposed RAG |  | 82.2% | 82.6% | 84.0% | 84.6% | 87.1% | 86.9% |

The standard RAG searches with the question and its options; the control gives each question the passages that this search found for another question.

## 3. Differences (paired, same 1,272 questions; difference in points, Cohen's h, Holm p over the family; fixed / broken = questions only A / only B answered right)

| Family | A minus B | difference, h, Holm p | A only right / B only right |
|---|---|---|---|
| standard_vs_no_retrieval_llama | llama/standard/1 minus llama/no-retrieval | -3.7, h -0.08, 0.079 | 155 / 202 |
| standard_vs_no_retrieval_llama | llama/standard/2 minus llama/no-retrieval | -3.7, h -0.08, 0.079 | 149 / 196 |
| standard_vs_no_retrieval_llama | llama/standard/4 minus llama/no-retrieval | -3.3, h -0.07, 0.106 | 150 / 192 |
| standard_vs_no_retrieval_llama | llama/standard/8 minus llama/no-retrieval | -2.0, h -0.04, 0.363 | 167 / 193 |
| standard_vs_no_retrieval_llama | llama/standard/16 minus llama/no-retrieval | -2.4, h -0.05, 0.312 | 155 / 186 |
| standard_vs_no_retrieval_llama | llama/standard/32 minus llama/no-retrieval | -2.0, h -0.04, 0.363 | 162 / 188 |
| standard_vs_no_retrieval_mistral | mistral/standard/1 minus mistral/no-retrieval | -3.7, h -0.09, 0.001 | 54 / 101 |
| standard_vs_no_retrieval_mistral | mistral/standard/2 minus mistral/no-retrieval | -3.9, h -0.10, 0.002 | 66 / 115 |
| standard_vs_no_retrieval_mistral | mistral/standard/4 minus mistral/no-retrieval | -3.1, h -0.08, 0.008 | 64 / 104 |
| standard_vs_no_retrieval_mistral | mistral/standard/8 minus mistral/no-retrieval | -3.5, h -0.09, 0.003 | 64 / 109 |
| standard_vs_no_retrieval_mistral | mistral/standard/16 minus mistral/no-retrieval | -2.7, h -0.07, 0.019 | 64 / 98 |
| standard_vs_no_retrieval_mistral | mistral/standard/32 minus mistral/no-retrieval | -1.7, h -0.05, 0.094 | 68 / 90 |
| reasoning_query_vs_standard_llama | llama/reasoning-query/8 minus llama/standard/8 | +4.2, h +0.09, 0.005 | 207 / 153 |
| reasoning_query_vs_standard_llama | llama/reasoning-query/32 minus llama/standard/32 | +5.6, h +0.12, 0.0003 | 206 / 135 |
| reasoning_query_vs_standard_mistral | mistral/reasoning-query/8 minus mistral/standard/8 | +4.3, h +0.11, 0.0001 | 127 / 72 |
| reasoning_query_vs_standard_mistral | mistral/reasoning-query/32 minus mistral/standard/32 | +4.4, h +0.12, < 0.0001 | 112 / 56 |
| proposed_vs_standard_llama | llama/proposed/1 minus llama/standard/1 | +5.2, h +0.11, 0.0004 | 203 / 137 |
| proposed_vs_standard_llama | llama/proposed/2 minus llama/standard/2 | +7.9, h +0.17, < 0.0001 | 225 / 125 |
| proposed_vs_standard_llama | llama/proposed/4 minus llama/standard/4 | +7.5, h +0.16, < 0.0001 | 225 / 130 |
| proposed_vs_standard_llama | llama/proposed/8 minus llama/standard/8 | +8.1, h +0.17, < 0.0001 | 227 / 124 |
| proposed_vs_standard_llama | llama/proposed/16 minus llama/standard/16 | +8.5, h +0.18, < 0.0001 | 240 / 132 |
| proposed_vs_standard_llama | llama/proposed/32 minus llama/standard/32 | +8.6, h +0.19, < 0.0001 | 225 / 115 |
| proposed_vs_standard_mistral | mistral/proposed/1 minus mistral/standard/1 | +3.0, h +0.08, 0.007 | 114 / 76 |
| proposed_vs_standard_mistral | mistral/proposed/2 minus mistral/standard/2 | +3.6, h +0.09, 0.004 | 131 / 85 |
| proposed_vs_standard_mistral | mistral/proposed/4 minus mistral/standard/4 | +4.2, h +0.11, 0.0004 | 123 / 69 |
| proposed_vs_standard_mistral | mistral/proposed/8 minus mistral/standard/8 | +5.3, h +0.14, < 0.0001 | 129 / 62 |
| proposed_vs_standard_mistral | mistral/proposed/16 minus mistral/standard/16 | +6.9, h +0.19, < 0.0001 | 134 / 46 |
| proposed_vs_standard_mistral | mistral/proposed/32 minus mistral/standard/32 | +5.8, h +0.16, < 0.0001 | 116 / 42 |
| random_passages_llama | llama/standard/32 minus llama/random-passages/32 | +2.8, h +0.06, 0.071 | 206 / 170 |
| random_passages_llama | llama/random-passages/32 minus llama/no-retrieval | -4.9, h -0.10, 0.003 | 154 / 216 |
| random_passages_mistral | mistral/standard/32 minus mistral/random-passages/32 | -0.2, h -0.01, 0.883 | 90 / 93 |
| random_passages_mistral | mistral/random-passages/32 minus mistral/no-retrieval | -1.5, h -0.04, 0.264 | 62 / 81 |
| reasoning_query_vs_no_retrieval_llama | llama/reasoning-query/8 minus llama/no-retrieval | +2.2, h +0.05, 0.132 | 175 / 147 |
| reasoning_query_vs_no_retrieval_llama | llama/reasoning-query/32 minus llama/no-retrieval | +3.5, h +0.08, 0.030 | 186 / 141 |
| reasoning_query_vs_no_retrieval_mistral | mistral/reasoning-query/8 minus mistral/no-retrieval | +0.8, h +0.02, 0.482 | 87 / 77 |
| reasoning_query_vs_no_retrieval_mistral | mistral/reasoning-query/32 minus mistral/no-retrieval | +2.7, h +0.07, 0.015 | 94 / 60 |
| proposed_vs_no_retrieval_llama | llama/proposed/1 minus llama/no-retrieval | +1.5, h +0.03, 0.309 | 166 / 147 |
| proposed_vs_no_retrieval_llama | llama/proposed/2 minus llama/no-retrieval | +4.2, h +0.09, 0.009 | 181 / 128 |
| proposed_vs_no_retrieval_llama | llama/proposed/4 minus llama/no-retrieval | +4.2, h +0.09, 0.009 | 182 / 129 |
| proposed_vs_no_retrieval_llama | llama/proposed/8 minus llama/no-retrieval | +6.1, h +0.13, < 0.0001 | 194 / 117 |
| proposed_vs_no_retrieval_llama | llama/proposed/16 minus llama/no-retrieval | +6.1, h +0.13, < 0.0001 | 190 / 113 |
| proposed_vs_no_retrieval_llama | llama/proposed/32 minus llama/no-retrieval | +6.6, h +0.14, < 0.0001 | 189 / 105 |
| proposed_vs_reasoning_query_llama | llama/proposed/8 minus llama/reasoning-query/8 | +3.9, h +0.08, 0.006 | 155 / 106 |
| proposed_vs_reasoning_query_llama | llama/proposed/32 minus llama/reasoning-query/32 | +3.1, h +0.07, 0.018 | 148 / 109 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/1 minus mistral/no-retrieval | -0.7, h -0.02, 1.000 | 72 / 81 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/2 minus mistral/no-retrieval | -0.2, h -0.01, 1.000 | 74 / 77 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/4 minus mistral/no-retrieval | +1.1, h +0.03, 0.856 | 81 / 67 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/8 minus mistral/no-retrieval | +1.7, h +0.05, 0.361 | 88 / 66 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/16 minus mistral/no-retrieval | +4.2, h +0.12, < 0.0001 | 103 / 49 |
| proposed_vs_no_retrieval_mistral | mistral/proposed/32 minus mistral/no-retrieval | +4.1, h +0.11, 0.000 | 99 / 47 |
| proposed_vs_reasoning_query_mistral | mistral/proposed/8 minus mistral/reasoning-query/8 | +0.9, h +0.03, 0.327 | 69 / 57 |
| proposed_vs_reasoning_query_mistral | mistral/proposed/32 minus mistral/reasoning-query/32 | +1.4, h +0.04, 0.184 | 60 / 42 |
| proposed_without_reasoning_llama | llama/proposed/32 minus llama/proposed-without-reasoning/32 | +6.1, h +0.13, < 0.0001 | 194 / 116 |
| proposed_without_reasoning_llama | llama/proposed-without-reasoning/32 minus llama/standard/32 | +2.5, h +0.05, 0.158 | 172 / 140 |
| proposed_without_reasoning_llama | llama/proposed-without-reasoning/32 minus llama/no-retrieval | +0.5, h +0.01, 0.793 | 185 / 179 |
| proposed_without_reasoning_mistral | mistral/proposed/32 minus mistral/proposed-without-reasoning/32 | +3.5, h +0.10, 0.001 | 95 / 50 |
| proposed_without_reasoning_mistral | mistral/proposed-without-reasoning/32 minus mistral/standard/32 | +2.3, h +0.06, 0.056 | 96 / 67 |
| proposed_without_reasoning_mistral | mistral/proposed-without-reasoning/32 minus mistral/no-retrieval | +0.6, h +0.01, 0.648 | 90 / 83 |
| proposed_without_fusion_llama | llama/proposed-without-fusion/8 minus llama/reasoning-query/8 | +3.3, h +0.07, 0.052 | 158 / 116 |
| proposed_without_fusion_llama | llama/proposed-without-fusion/32 minus llama/reasoning-query/32 | +2.6, h +0.06, 0.142 | 147 / 114 |
| proposed_without_fusion_llama | llama/proposed/8 minus llama/proposed-without-fusion/8 | +0.6, h +0.01, 1.000 | 130 / 123 |
| proposed_without_fusion_llama | llama/proposed/32 minus llama/proposed-without-fusion/32 | +0.5, h +0.01, 1.000 | 118 / 112 |
| proposed_without_fusion_llama | llama/proposed-without-fusion/8 minus llama/no-retrieval | +5.5, h +0.12, 0.001 | 194 / 124 |
| proposed_without_fusion_llama | llama/proposed-without-fusion/32 minus llama/no-retrieval | +6.1, h +0.13, < 0.0001 | 195 / 117 |
| proposed_without_fusion_mistral | mistral/proposed-without-fusion/8 minus mistral/reasoning-query/8 | +1.9, h +0.05, 0.173 | 77 / 53 |
| proposed_without_fusion_mistral | mistral/proposed-without-fusion/32 minus mistral/reasoning-query/32 | +0.9, h +0.03, 0.784 | 54 / 42 |
| proposed_without_fusion_mistral | mistral/proposed/8 minus mistral/proposed-without-fusion/8 | -0.9, h -0.03, 0.784 | 44 / 56 |
| proposed_without_fusion_mistral | mistral/proposed/32 minus mistral/proposed-without-fusion/32 | +0.5, h +0.01, 0.784 | 35 / 29 |
| proposed_without_fusion_mistral | mistral/proposed-without-fusion/8 minus mistral/no-retrieval | +2.7, h +0.07, 0.047 | 98 / 64 |
| proposed_without_fusion_mistral | mistral/proposed-without-fusion/32 minus mistral/no-retrieval | +3.6, h +0.10, 0.001 | 94 / 48 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/1 minus llama/proposed/1 | +0.7, h +0.02, 0.748 | 20 / 11 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/2 minus llama/proposed/2 | -0.4, h -0.01, 1.000 | 142 / 147 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/4 minus llama/proposed/4 | -0.3, h -0.01, 1.000 | 137 / 141 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/8 minus llama/proposed/8 | -1.3, h -0.03, 1.000 | 124 / 140 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/16 minus llama/proposed/16 | -2.3, h -0.05, 0.575 | 127 / 156 |
| proposed_with_subqueries_vs_proposed_llama | llama/proposed-with-subqueries/32 minus llama/proposed/32 | -1.7, h -0.04, 0.748 | 114 / 136 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/1 minus mistral/proposed/1 | +0.6, h +0.02, 0.934 | 43 / 35 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/2 minus mistral/proposed/2 | +1.3, h +0.04, 0.904 | 80 / 63 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/4 minus mistral/proposed/4 | +1.2, h +0.03, 0.926 | 76 / 61 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/8 minus mistral/proposed/8 | +0.8, h +0.02, 0.934 | 67 / 57 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/16 minus mistral/proposed/16 | -1.3, h -0.04, 0.812 | 49 / 66 |
| proposed_with_subqueries_vs_proposed_mistral | mistral/proposed-with-subqueries/32 minus mistral/proposed/32 | -0.9, h -0.03, 0.934 | 53 / 65 |
| score_cutoffs_vs_proposed_llama | llama/proposed-cutoff-6/32 minus llama/proposed/32 | -0.6, h -0.01, 1.000 | 69 / 77 |
| score_cutoffs_vs_proposed_llama | llama/proposed-cutoff-8/32 minus llama/proposed/32 | -0.7, h -0.02, 1.000 | 79 / 88 |
| score_cutoffs_vs_proposed_llama | llama/proposed-cutoff-10.5/32 minus llama/proposed/32 | +0.2, h +0.01, 1.000 | 107 / 104 |
| score_cutoffs_vs_proposed_mistral | mistral/proposed-cutoff-6/16 minus mistral/proposed/16 | -0.6, h -0.02, 0.382 | 28 / 36 |
| score_cutoffs_vs_proposed_mistral | mistral/proposed-cutoff-8/16 minus mistral/proposed/16 | -1.1, h -0.03, 0.291 | 30 / 44 |
| score_cutoffs_vs_proposed_mistral | mistral/proposed-cutoff-10.5/16 minus mistral/proposed/16 | -1.3, h -0.04, 0.291 | 33 / 49 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/1 minus llama/no-retrieval | +2.2, h +0.05, 0.126 | 170 / 142 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/2 minus llama/no-retrieval | +3.8, h +0.08, 0.014 | 168 / 120 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/4 minus llama/no-retrieval | +3.9, h +0.08, 0.014 | 160 / 111 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/8 minus llama/no-retrieval | +4.8, h +0.10, 0.001 | 161 / 100 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/16 minus llama/no-retrieval | +3.8, h +0.08, 0.014 | 163 / 115 |
| proposed_with_subqueries_vs_no_retrieval_llama | llama/proposed-with-subqueries/32 minus llama/no-retrieval | +4.9, h +0.10, 0.000 | 148 / 86 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/1 minus mistral/no-retrieval | -0.1, h -0.00, 1.000 | 76 / 77 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/2 minus mistral/no-retrieval | +1.1, h +0.03, 0.501 | 71 / 57 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/4 minus mistral/no-retrieval | +2.3, h +0.06, 0.034 | 76 / 47 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/8 minus mistral/no-retrieval | +2.5, h +0.07, 0.016 | 75 / 43 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/16 minus mistral/no-retrieval | +2.9, h +0.08, 0.006 | 81 / 44 |
| proposed_with_subqueries_vs_no_retrieval_mistral | mistral/proposed-with-subqueries/32 minus mistral/no-retrieval | +3.1, h +0.09, 0.002 | 82 / 42 |

## 4. What retrieval fixes and breaks at k = 32 (against no retrieval)

| Reader | fixed / broken | help rate (wrong answers fixed) | harm rate (right answers broken) | dollars per 1,000 questions, no retrieval → system |
|---|---|---|---|---|
| Llama-3.1-8B, random-passage control | 154 / 216 | 35.4% | 25.8% | (not part of `measures`) |
| Llama-3.1-8B, standard RAG | 162 / 188 | 37.2% [32.8, 41.9] | 22.5% [19.8, 25.4] | 0.024 → 0.128 |
| Llama-3.1-8B, reasoning query | 186 / 141 | 42.8% | 16.8% | (not part of `measures`) |
| Llama-3.1-8B, proposed RAG without reasoning | 185 / 179 | 42.5% | 21.4% | (not part of `measures`) |
| Llama-3.1-8B, proposed RAG | 189 / 105 | 43.4% [38.9, 48.1] | 12.5% [10.5, 15.0] | 0.024 → 0.144 |
| Mistral Small 3.2, random-passage control | 62 / 81 | 28.4% | 7.7% | (not part of `measures`) |
| Mistral Small 3.2, standard RAG | 68 / 90 | 31.2% [25.4, 37.6] | 8.5% [7.0, 10.4] | 0.096 → 0.423 |
| Mistral Small 3.2, reasoning query | 94 / 60 | 43.1% | 5.7% | (not part of `measures`) |
| Mistral Small 3.2, proposed RAG without reasoning | 90 / 83 | 41.3% | 7.9% | (not part of `measures`) |
| Mistral Small 3.2, proposed RAG | 99 / 47 | 45.4% [38.9, 52.0] | 4.5% [3.4, 5.9] | 0.096 → 0.505 |

**Ranking of the 32 passages supplied** (`evidence-check`, the 788 questions with short options; a passage is relevant when it names the right option; run on the researcher's laptop, 2026-12-23):

| Run | Hit@1 | Hit@3 | Hit@5 | MRR | MAP | NDCG |
|---|---|---|---|---|---|---|
| Random-passage control (same passages for both readers) | 0.000 | 0.001 | 0.003 | 0.002 | 0.002 | 0.005 |
| Standard RAG (same passages for both readers) | 0.066 | 0.148 | 0.201 | 0.131 | 0.094 | 0.181 |
| Proposed RAG without reasoning (same passages for both readers) | 0.176 | 0.324 | 0.381 | 0.272 | 0.202 | 0.328 |
| Llama, reasoning query | 0.140 | 0.268 | 0.331 | 0.227 | 0.160 | 0.283 |
| Llama, proposed RAG without fusion | 0.208 | 0.330 | 0.414 | 0.295 | 0.218 | 0.344 |
| Llama, proposed RAG | 0.208 | 0.332 | 0.412 | 0.300 | 0.225 | 0.358 |
| Mistral, reasoning query | 0.156 | 0.310 | 0.373 | 0.256 | 0.188 | 0.320 |
| Mistral, proposed RAG without fusion | 0.199 | 0.345 | 0.407 | 0.299 | 0.224 | 0.361 |
| Mistral, proposed RAG | 0.195 | 0.359 | 0.416 | 0.299 | 0.225 | 0.363 |

**Answer similarity** (`answer-similarity`, cosine of the reply to the right option's text, k = 32, median; Wilcoxon p against no retrieval; laptop, 2026-12-23). It does not follow accuracy:

| Reader | No retrieval | Standard RAG | Reasoning query | Proposed RAG |
|---|---|---|---|---|
| Llama-3.1-8B | 0.676 | 0.686 (p < 0.0001) | 0.687 (p < 0.0001) | 0.687 (p < 0.0001) |
| Mistral Small 3.2 | 0.678 | 0.680 (p 0.046) | 0.678 (p 0.22) | 0.673 (p 0.016) |

## 5. Reading of the validation split (what the numbers say, and what they do not)

These readings come from validation. On the test split (top of this page) two differ for Llama: the pipeline without the reasoning query is above no retrieval, and the standard RAG is above random passages.

- ✔ **The standard RAG (question and options as the search text) does not improve on no retrieval.** Llama is below it by 2.0 to 3.7 points, not significant after Holm (p 0.079 to 0.36); Mistral is below it by 1.7 to 3.9 points, significant at every k except 32. Its best k is 8 for Llama (tied with 32) and 32 for Mistral.
- ✔ **The standard RAG is not significantly better than random passages** at k = 32 (Llama +2.8, Holm p 0.071; Mistral -0.2, p 0.88), although its passages name the right option far more often. Random passages lower Llama by 4.9 points (Holm p 0.003); the loss of Mistral (1.5 points) is not significant.
- ✔ **The reasoning query beats the standard RAG** although both had the options: +4.2 and +5.6 points for Llama, +4.3 and +4.4 for Mistral (k = 8 and 32, all significant).
- ✔ **The proposed RAG beats the standard RAG at all six k** for both readers (Llama +5.2 to +8.6, Mistral +3.0 to +6.9). The gain over no retrieval stays the main claim, because no retrieval is the stronger baseline.
- ✔ **Proposed RAG with sub-queries** (`proposed-with-subqueries`), run at all six k: best at k = 32 for both readers (Llama 70.7%, Mistral 86.0%), below the proposed RAG at its best k (72.4% and 87.1%). Against the proposed RAG at the same k no difference is significant (Holm p 0.58 to 1.00). By the rule fixed before the runs (`results/protocol.json`), the design is not changed: Llama at k = 32, Mistral at k = 16.
- ✔ **Score cut-offs** (`proposed-cutoff-6`, `-8`, `-10.5`: at most 32 passages for Llama and 16 for Mistral): none differs significantly from the proposed RAG without a cut-off (Llama -0.6, -0.7, +0.2; Mistral -0.6, -1.1, -1.3). At 10.5 Llama reads 16.6 passages per question instead of 32. No significant difference does not show that two settings are equal.
- ✔ **The design without fusion** (`proposed-without-fusion`: the reasoning query, balanced search over the four sources, MedCPT only, cross-encoder re-ranking) reaches 71.3% (k = 8) and 71.9% (k = 32) for Llama and 85.5% and 86.5% for Mistral. It is above no retrieval at both k for both readers (Holm p 0.0005 to 0.047). Against the reasoning query alone it is +3.3 and +2.6 points for Llama and +1.9 and +0.9 for Mistral, not significant after Holm (p 0.052 to 0.78). Adding the fusion of BGE-small to it (the proposed RAG) is +0.6 and +0.5 for Llama and -0.9 and +0.5 for Mistral, not significant (Holm p 0.78 to 1.00): in this setting the fusion adds little beyond balanced search and re-ranking.
- ✔ **The reasoning query is what makes the proposed RAG work** (`proposed-without-reasoning`: the same four sources, fusion and re-ranking, searched and re-ranked with the question and its options; planned before its runs, k = 32). Without the reasoning, accuracy falls by 6.1 points for Llama (Holm p < 0.0001) and 3.5 for Mistral (Holm p 0.001). The pipeline with the ordinary query is not significantly above the standard RAG (+2.5, Holm p 0.158; +2.3, Holm p 0.056) or no retrieval (+0.5, Holm p 0.793; +0.6, Holm p 0.648). This does not show that the pipeline adds nothing: its gains are positive with both queries. The four cells at k = 32:

  | Search | Llama, question and options | Llama, reasoning | Mistral, question and options | Mistral, reasoning |
  |---|---|---|---|---|
  | One simple search | 63.8% | 69.3% | 81.1% | 85.5% |
  | Four sources, fusion, re-ranking | 66.3% | 72.4% | 83.4% | 86.9% |

- ✔ **Better ranking figures do not mean better answers.** The proposed RAG without reasoning is above the reasoning query with a simple search on all six ranking measures (both readers), but its accuracy is lower (66.3% against 69.3%, 83.4% against 85.5%; not a planned comparison, not tested). The ranking measures only see whether a passage names the right option, and the standard query names all four.
- ✔ **The model's own reasoning as the query** beats no retrieval at k = 32 (Llama +3.5, Holm p 0.030; Mistral +2.7, Holm p 0.015); at k = 8 it does not (+2.2 and +0.8, Holm p 0.13 and 0.48).
- ✔ **The proposed RAG (balanced search over four sources, MedCPT and BGE-small fused, cross-encoder re-ranking, with the reasoning as the query).** Llama: 67.3% at k = 1 up to 72.4% at k = 32; above no retrieval from k = 2 (+4.2, Holm p 0.009) to +6.6 at k = 32, and above the reasoning query alone by +3.9 at k = 8 (Holm p 0.006) and +3.1 at k = 32 (Holm p 0.018). Mistral: 82.2% at k = 1 up to 87.1% at k = 16 (86.9% at k = 32); above no retrieval only from k = 16 (+4.2 and +4.1, Holm p 0.0001), and above the reasoning query by +0.9 and +1.4 points, which is not significant (Holm p 0.33 and 0.18).
- ✔ The best k by the rule is 32 for Llama (72.4%) and 16 for Mistral (87.1%).
- ◻ Balanced search, re-ranking and fusion add a significant gain for Llama and a positive but not significant one for Mistral. The design without fusion shows that fusion adds little; balanced search and re-ranking were added together, so their separate effects are not known.
- ◻ Both readers are strong without help (65.8% and 82.9%), which leaves little room for a gain and much room for harm.

## What is still to come

1. Nothing is left to run. The test split was run once and is not run again.
2. The limits: 1,272 validation questions (small differences cannot be shown), the best k chosen on the same questions, the library at 3.7% of the base paper's, the guidelines of the Meditron collection (licences differ by issuing body), run-to-run noise of the hosted models (the same one-passage prompt in two saved runs gave another letter in 3.3% of the cases for Llama and 7.2% for Mistral).

## Names

The same plain names are used in commands and in folders.

| System | Name |
|---|---|
| No retrieval | `no-retrieval` |
| Standard RAG | `standard` |
| Random passages (control) | `random-passages` |
| Reasoning query, simple search | `reasoning-query` |
| **Proposed RAG** | `proposed` |
| Proposed RAG without the reasoning query (searches with the question and its options) | `proposed-without-reasoning` |
| Proposed RAG without fusion (MedCPT alone) | `proposed-without-fusion` |
| Proposed RAG with sub-queries (not adopted) | `proposed-with-subqueries` |

A run is named `<model>/<system>/<passages>`, for example `llama/proposed/32`; add `/test` for the test split.

## Files

- `results/<split>/<model>/<system>/<k>-passages/` with `predictions.jsonl`, `run.json`, `report.json`; without retrieval `results/<split>/<model>/no-retrieval/`. A score cut-off is part of the system name (`proposed-cutoff-6`).
- `results/<split>/<model>/subqueries/`: the sub-queries written from the model's own reasoning.
- `results/<split>/comparisons.json`: the paired comparisons. `results/<split>/<model>/measures.json` and `results/<split>/measures.md` (both models): the tables of `measures`. `results/<split>/evidence.json` and `similarity.json`: the figures of `evidence-check` and `answer-similarity`.
- `results/experiments.jsonl`: one line per run.
- `results/protocol.json`: the one protocol, in three parts: `shared`, `validation` (the rules written before the choices) and `test` (the plan of the final run and the lock).
- Inside `run.json` a search keeps its older code (for example `hybrid.baseline` is `proposed`): the code is part of the run's fingerprint and is never changed.
