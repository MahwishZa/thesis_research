# Results

Validation results (MedQA, the study's only evaluation set) of the three levels of the study: **no retrieval**, the **baseline** (the standard RAG at k = 1 and the base paper's RAG² at its best k) and the **proposed RAG**. Every number is the saved one (`results/<system>/<dataset>/validation/<run>/report.json`; `tests/repository.py` checks that this page quotes them). The test split is locked and has not been run: the validation numbers choose the system, the test numbers (made once, at the end) are the thesis result.

Every result below is exploration on the validation split. Which designs and results enter the final research is decided with the supervisor once the proposed design is final, and the ablation study waits for that; the plan for the clean sweep is in `.claude/guide.md`.

- **MedQA validation** (the study's only evaluation set since 2026-12-19): 1,272 questions, four options. An accuracy has a 95% interval of about 2.5 points on each side; the smallest difference that can be detected is about 3 to 4 points. The cardiovascular subset was removed with all its results on 2026-12-19 (her instruction; `data/DATASHEET.md`).
- Models: Llama-3.1-8B, Mistral Small 3.2 (24B), GPT-4o-mini (only no retrieval and the standard RAG; RAG² and the proposed RAG are on hold for it). Difference = percentage points from the comparison named; interval = 95% interval of the difference (Newcombe, paired); Holm p = McNemar's exact test corrected for the pairs of the table's file.

## 1. The three levels together (MedQA validation, k = 32)

k = 32 is the best k of RAG², hybrid and the merge on validation for both models (the largest k of the grid). The proposed RAG shown is the **hybrid** system, the main candidate until the supervisor decides the final design (the merge does not beat it, section 3).

| System | Llama-3.1-8B accuracy [95%] | Mistral Small 3.2 accuracy [95%] |
|---|---|---|
| No retrieval | 67.0% [64.3, 69.5] | 81.4% [79.1, 83.4] |
| Standard RAG, k = 1 | 65.3% [62.7, 67.9] | 80.5% [78.2, 82.6] |
| RAG² (baseline), k = 32 | 70.4% [67.9, 72.9] | 86.2% [84.2, 88.0] |
| **Proposed: hybrid (main candidate)**, k = 32 | 73.7% [71.3, 76.1] | 86.6% [84.6, 88.3] |
| Proposed: merge, k = 32 | 72.5% [70.0, 74.9] | 87.1% [85.2, 88.8] |

Difference A minus B in points, its 95% interval, Holm p (over these nine pairs of each model; `results/comparisons/medqa_levels.json`):

| A minus B | Llama | Mistral |
|---|---|---|
| standard RAG k = 1 minus no retrieval | -1.7 [-4.4, +1.1], 0.266 | -0.9 [-2.8, +1.1], 0.883 |
| RAG² k = 32 minus no retrieval | +3.5 [+0.8, +6.1], 0.038 | +4.8 [+2.9, +6.7], < 0.0001 |
| RAG² k = 32 minus standard RAG k = 1 | +5.1 [+2.4, +7.8], 0.001 | +5.7 [+3.6, +7.8], < 0.0001 |
| hybrid k = 32 minus no retrieval | +6.8 [+4.1, +9.4], < 0.0001 | +5.2 [+3.3, +7.1], < 0.0001 |
| hybrid k = 32 minus standard RAG k = 1 | +8.4 [+5.6, +11.2], < 0.0001 | +6.1 [+4.0, +8.1], < 0.0001 |
| hybrid k = 32 minus RAG² k = 32 | +3.3 [+0.9, +5.7], 0.032 | +0.4 [-1.2, +2.0], 0.883 |
| merge k = 32 minus no retrieval | +5.5 [+2.8, +8.2], 0.001 | +5.7 [+3.9, +7.7], < 0.0001 |
| merge k = 32 minus standard RAG k = 1 | +7.2 [+4.3, +10.0], < 0.0001 | +6.6 [+4.5, +8.7], < 0.0001 |
| merge k = 32 minus RAG² k = 32 | +2.0 [-0.3, +4.4], 0.201 | +0.9 [-0.7, +2.6], 0.883 |

**Reading.** Retrieval helps once it is RAG²: over no retrieval RAG² gains +3.5 (Llama) and +4.8 (Mistral) points, hybrid +6.8 and +5.2, the merge +5.5 and +5.7 (all significant after Holm). The standard RAG at k = 1 is below no retrieval for both models (-1.7 and -0.9, not significant) and far below RAG². **The proposed RAG against RAG²:** hybrid is above it for both models (+3.3 and +0.4 points); the Llama gap has an interval that excludes 0 and Holm 0.032 over these nine pairs (0.056 over the twelve pairs of all k in section 2, so it is borderline, not a clear result); Mistral shows no difference (Holm 0.883). The merge is +2.0 and +0.9 above RAG², not significant. Llama gains more from the design than Mistral, whose no-retrieval accuracy is already 14 points higher.

## 2. Every k (MedQA validation, 1,272 questions)

Accuracy of every finished run. Hybrid and the merge have all six k like RAG².

#### medqa: llama-3.1-8b-instruct

| System | no passages | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| No retrieval | 67.0% |  |  |  |  |  |  |
| Standard RAG |  | 65.3% |  |  |  |  |  |
| RAG² |  | 67.2% | 69.7% | 69.9% | 69.5% | 69.2% | 70.4% |
| Hybrid |  | 68.4% | 70.7% | 70.8% | 71.2% | 71.7% | 73.7% |
| Merge |  | 68.5% | 70.7% | 70.2% | 70.7% | 72.0% | 72.5% |

#### medqa: mistral-small-3.2-24b-instruct

| System | no passages | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| No retrieval | 81.4% |  |  |  |  |  |  |
| Standard RAG |  | 80.5% |  |  |  |  |  |
| RAG² |  | 82.9% | 84.0% | 83.6% | 85.0% | 86.0% | 86.2% |
| Hybrid |  | 83.7% | 82.8% | 85.0% | 85.1% | 85.9% | 86.6% |
| Merge |  | 83.3% | 83.3% | 83.6% | 83.7% | 86.2% | 87.1% |

#### medqa: gpt-4o-mini-2024-07-18

| System | no passages | k = 1 |
|---|---|---|
| No retrieval | 81.6% |  |
| Standard RAG |  | 80.3% |

Difference from RAG² at the same k, in points (the run minus RAG²):

#### gain over RAG², medqa

| Design | Model | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 | mean |
|---|---|---|---|---|---|---|---|---|
| Hybrid | Llama-3.1-8B | +1.2 | +1.0 | +0.9 | +1.7 | +2.5 | +3.3 | +1.8 |
| Hybrid | Mistral Small 3.2 | +0.8 | -1.2 | +1.4 | +0.1 | -0.1 | +0.4 | +0.2 |
| Merge | Llama-3.1-8B | +1.3 | +1.0 | +0.3 | +1.2 | +2.8 | +2.1 | +1.4 |
| Merge | Mistral Small 3.2 | +0.4 | -0.7 | +0.0 | -1.3 | +0.2 | +0.9 | -0.1 |

**Hybrid on MedQA validation (run 2026-12-18).** The best k is 32 for both models (k is chosen on validation, the largest k of the grid: accuracy was still rising for Llama, so a larger k was not tried). Hybrid minus RAG² at the same k, Holm p over the 12 pairs of each model (`results/comparisons/medqa.json`, families `hybrid_llama` and `hybrid_mistral`):

| Hybrid minus RAG² | Llama-3.1-8B | Mistral Small 3.2 |
|---|---|---|
| k = 1 | +1.2 [-0.9, +3.2], 1.000 | +0.8 [-0.9, +2.4], 1.000 |
| k = 2 | +0.9 [-1.2, +3.1], 1.000 | -1.2 [-2.9, +0.5], 1.000 |
| k = 4 | +0.9 [-1.3, +3.2], 1.000 | +1.4 [-0.2, +3.0], 0.710 |
| k = 8 | +1.7 [-0.6, +4.1], 0.867 | +0.2 [-1.4, +1.7], 1.000 |
| k = 16 | +2.5 [+0.2, +4.8], 0.234 | -0.1 [-1.6, +1.4], 1.000 |
| k = 32 (best k) | +3.3 [+0.9, +5.7], 0.056 | +0.4 [-1.2, +2.0], 1.000 |

- **Llama:** hybrid is above RAG² at every k (+0.9 to +3.3 points), and the gap grows with k; at k = 32 the interval excludes 0 and Holm is 0.056 over these twelve pairs (0.032 over the nine pairs of section 1), so it is borderline: significant in one family of pairs and not in the other. Hybrid is above no retrieval by +6.8 [+4.1, +9.4] (Holm < 0.0001), against +3.5 for RAG² (Holm 0.038).
- **Mistral:** hybrid and RAG² are the same (+0.4 at k = 32, between -1.2 and +1.4 at the other k); hybrid is above no retrieval by +5.2 [+3.3, +7.1] (Holm < 0.0001), against +4.8 for RAG² (Holm < 0.0001).
- **The merge (both models):** Llama 68.5% to 72.5%, Mistral 83.3% to 87.1% over the six k, both best at k = 32. At k = 32 (differences with the 95% interval and Holm p over the 18 pairs of each model's merge family in `medqa.json`) the merge is above no retrieval as section 1 shows (+5.5 and +5.7); above RAG² by +2.0 [-0.3, +4.4], 1.000 and +0.9 [-0.7, +2.6], 1.000; and against hybrid by -1.3 [-3.5, +1.0], 1.000 and +0.6 [-1.0, +2.1], 1.000. At the other k its difference from RAG² lies between -1.3 and +2.8 and from hybrid between -1.4 and +0.6; no merge-against-RAG² or merge-against-hybrid difference is significant after Holm (the best, Llama k = 16 against RAG², is +2.8 [+0.5, +5.2], Holm 0.307). It costs the same tokens as hybrid (Mistral k = 32: 7.48 million input tokens against 7.66 million; Llama 7.53 million against 7.64 million) but needs the sub-query run (about 2 hours) and a longer search (the Llama search took about 3.3 hours); on this evidence it adds nothing over hybrid.
- **Not shown:** the filter again keeps almost every passage (◻ not recounted for MedQA hybrid). The smallest difference these 1,272 questions can detect is about 3 to 4 points, so the +0.4 to +1.7 differences at the other k are inside the noise. The filter hardly filters: it kept 99.75% of the passages for Llama and 99.99% for Mistral, so these runs are close to RAG² without a filter and the gain comes from the reasoning query, the balanced search and the re-ranking.

## 3. The main candidate on validation

The k of each model is chosen on validation (the highest accuracy, the smaller k on a tie), then averaged over the two models; a tie between systems goes to the simpler one.

| System | Llama best k | Mistral best k | Average |
|---|---|---|---|
| RAG² | 70.4% (32) | 86.2% (32) | 78.3% |
| **Hybrid** | 73.7% (32) | 86.6% (32) | 80.1% |
| Merge | 72.5% (32) | 87.1% (32) | 79.8% |

Hybrid is ahead of RAG² on average (+1.0 point over the six k and both models: Llama +1.8, Mistral +0.2), the merge is level with hybrid at the best k (Llama -1.3, Mistral +0.6, neither significant) and costs the same tokens plus the sub-query run and a slower search, so **hybrid is the main candidate** (the supervisor decides the final design) and the merge is reported as the fuller integration of the supervisor's ideas.

Cost, median tokens per question (input + output), MedQA validation:

| System | Llama | Mistral |
|---|---|---|
| No retrieval | 706 | 760 |
| Standard RAG, k = 1 | 868 | 932 |
| RAG², k = 4 | 1,366 | 1,512 |
| RAG², k = 32 | 6,239 | 6,508 |
| Hybrid, k = 32 | 6,331 | 6,556 |
| Merge, k = 32 | 6,251 | 6,434 |

Mean tokens per question (all tokens of the run ÷ answers) and tokens per correct answer (all tokens ÷ correct answers), MedQA validation:

| System | Llama mean tokens | Llama per correct answer | Mistral mean tokens | Mistral per correct answer |
|---|---|---|---|---|
| No retrieval | 722 | 1,078 | 772 | 949 |
| Standard RAG, k = 1 | 880 | 1,347 | 951 | 1,181 |
| RAG², k = 4 | 1,384 | 1,981 | 1,522 | 1,822 |
| RAG², k = 32 | 6,249 | 8,871 | 6,506 | 7,551 |
| Hybrid, k = 32 | 6,341 | 8,599 | 6,565 | 7,585 |
| Merge, k = 32 | 6,260 | 8,637 | 6,428 | 7,379 |

The mean is what the bill follows (the median is the typical question). RAG² at k = 32 costs about 4.5 (Llama) and 4.1 (Mistral) times the tokens per correct answer of k = 4, for +0.6 and +2.6 points.

## 4. What the numbers can show

- **Optimism of the best k:** the best k is chosen on the same questions, so the best-k accuracy is a little too high (◻ not recomputed on MedQA; it was about 2 points on the 201 removed cardio questions, and is smaller with 1,272).
- **Run-to-run noise:** two runs with the same passages in the same order, temperature 0, seed 0 and the same host route still differ: over 776 (Llama) and 734 (Mistral) question pairs the answer letter differs in 4.6% and 9.4% and the correctness in 3.6% and 6.9%. The difference of two runs of one system therefore has a spread of about 1 point (Llama) to 2 points (Mistral); a difference of 1 to 2 points between two systems is inside it.

#### What retrieval fixes and what it breaks (MedQA validation, against no retrieval)

Fixed / broken, in questions of 1,272: fixed = wrong without passages and right with them, broken = right without and wrong with them (the two off-diagonal counts of the paired test, `results/comparisons/medqa.json`).

| System | Model | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| Standard RAG | Llama-3.1-8B | 151 / 172 |  |  |  |  |  |
| Standard RAG | Mistral Small 3.2 | 72 / 83 |  |  |  |  |  |
| RAG² | Llama-3.1-8B | 149 / 146 | 176 / 141 | 159 / 122 | 163 / 131 | 164 / 136 | 171 / 127 |
| RAG² | Mistral Small 3.2 | 90 / 70 | 93 / 60 | 94 / 66 | 101 / 55 | 110 / 51 | 108 / 47 |
| Hybrid | Llama-3.1-8B | 154 / 136 | 164 / 117 | 164 / 115 | 178 / 124 | 180 / 120 | 193 / 107 |
| Hybrid | Mistral Small 3.2 | 92 / 62 | 92 / 74 | 101 / 55 | 102 / 54 | 107 / 49 | 107 / 41 |
| Merge | Llama-3.1-8B | 159 / 140 | 180 / 133 | 178 / 137 | 183 / 136 | 184 / 120 | 191 / 121 |
| Merge | Mistral Small 3.2 | 98 / 73 | 91 / 66 | 91 / 62 | 97 / 67 | 110 / 48 | 114 / 41 |

- **Retrieval breaks answers as well as fixing them:** for RAG², hybrid and the merge Llama fixes 149 to 193 answers and breaks 107 to 146; Mistral fixes 90 to 114 and breaks 41 to 74. The standard RAG at k = 1 fixes 151 and breaks 172 (Llama), fixes 72 and breaks 83 (Mistral): it breaks about as many as it fixes.
- **A caution:** two runs with the same settings differ in correctness for about 46 (Llama) and 88 (Mistral) of the 1,272 answers (run-to-run noise, above), so a difference of a few broken answers is inside the noise.

#### How different are the passages? (hybrid and the merge against RAG², same k, MedQA validation)

Mean over the 1,272 questions of the Jaccard overlap of the two passage sets (shared passages divided by all different passages of both), and in brackets the mean number of passages the two runs share (computed from the passages each answer was given, `context_ids` in `predictions.jsonl`):

| Design | Model | k = 1 | k = 2 | k = 4 | k = 8 | k = 16 | k = 32 |
|---|---|---|---|---|---|---|---|
| Hybrid | Llama-3.1-8B | 55.0% (0.5) | 50.8% (1.2) | 52.3% (2.6) | 53.8% (5.4) | 56.3% (11.3) | 54.7% (22.2) |
| Hybrid | Mistral Small 3.2 | 56.4% (0.6) | 52.6% (1.2) | 54.1% (2.7) | 56.5% (5.6) | 59.7% (11.8) | 57.9% (23.2) |
| Merge | Llama-3.1-8B | 32.4% (0.3) | 29.2% (0.7) | 30.4% (1.7) | 31.9% (3.6) | 34.0% (7.7) | 35.7% (16.1) |
| Merge | Mistral Small 3.2 | 28.1% (0.3) | 24.3% (0.6) | 25.5% (1.5) | 27.5% (3.2) | 30.3% (7.1) | 32.5% (15.1) |

- **The designs change many of the passages:** hybrid keeps 51% to 60% of RAG²'s set (overlap) and the merge 24% to 36%.
- **The accuracy moves little for Mistral and more for Llama** (section 2): the passages mostly confirm what the model already believes, so changing a third to a half of them changes few answers.

#### Evaluation metrics: semantic similarity, context relevance, grounding, consistency (`metrics-report`, laptop runs 2026-12-19)

MedQA validation, 1,272 questions, k = 32 (the standard RAG at k = 1). Each cell is median / mean over the questions (accuracy and the 0/1 measures show the share with its 95% interval). Cosine uses BGE-small embeddings (the supervisor's paper used OpenAI's text-embedding-3-small, a paid service); Jaccard is on the sets of content words. The files `results/metrics/medqa_validation_<model>_tables.md`, `_statistics.csv` (mean, median, mode, standard deviation, quartiles, minimum, maximum and the 95% interval of the mean of every measure) and `_per_question.csv` (every number of every question) hold the full output, with the Wilcoxon tests.

**Table A. Answer quality**

| Measure | Model | No retrieval | Standard RAG (k = 1) | RAG² | Hybrid | Merge |
|---|---|---|---|---|---|---|
| Accuracy | Llama | 67.0% [64.4, 69.5] | 65.3% [62.7, 67.8] | 70.4% [67.9, 73.0] | 73.7% [71.5, 76.3] | 72.5% [70.0, 74.9] |
| | Mistral | 81.4% [79.2, 83.6] | 80.5% [78.4, 82.7] | 86.2% [84.2, 88.1] | 86.6% [84.6, 88.4] | 87.1% [85.1, 89.0] |
| Chosen option vs right option, cosine (the supervisor's measure) | Llama | 1.000 / 0.883 | 1.000 / 0.878 | 1.000 / 0.897 | 1.000 / 0.906 | 1.000 / 0.902 |
| | Mistral | 1.000 / 0.938 | 1.000 / 0.933 | 1.000 / 0.954 | 1.000 / 0.954 | 1.000 / 0.957 |
| Chosen option vs right option, Jaccard | Llama | 1.000 / 0.705 | 1.000 / 0.692 | 1.000 / 0.738 | 1.000 / 0.767 | 1.000 / 0.757 |
| | Mistral | 1.000 / 0.833 | 1.000 / 0.823 | 1.000 / 0.874 | 1.000 / 0.876 | 1.000 / 0.883 |
| Chosen option vs right option, Jaro-Winkler | Llama | 1.000 / 0.857 | 1.000 / 0.852 | 1.000 / 0.875 | 1.000 / 0.886 | 1.000 / 0.881 |
| | Mistral | 1.000 / 0.922 | 1.000 / 0.918 | 1.000 / 0.941 | 1.000 / 0.942 | 1.000 / 0.946 |
| Explanation vs right option, cosine | Llama | 0.671 / 0.669 | 0.671 / 0.668 | 0.685 / 0.680 | 0.684 / 0.680 | 0.686 / 0.681 |
| | Mistral | 0.672 / 0.670 | 0.677 / 0.673 | 0.677 / 0.673 | 0.677 / 0.674 | 0.680 / 0.675 |
| Explanation vs right option, Jaccard | Llama | 0.020 / 0.025 | 0.021 / 0.027 | 0.027 / 0.035 | 0.028 / 0.035 | 0.027 / 0.035 |
| | Mistral | 0.019 / 0.024 | 0.020 / 0.024 | 0.019 / 0.023 | 0.019 / 0.023 | 0.019 / 0.023 |
| Explanation closest to the right option (cosine) | Llama | 40.2% [37.6, 42.9] | 39.2% [36.5, 41.7] | 47.8% [45.0, 50.5] | 48.5% [45.7, 51.1] | 47.3% [44.6, 49.9] |
| | Mistral | 43.1% [40.2, 45.8] | 43.0% [40.1, 45.7] | 45.4% [42.5, 48.0] | 45.2% [42.3, 47.8] | 46.9% [44.1, 49.6] |

**Table B. Context quality (the passages the answer was given)**

| Measure | Model | Standard RAG (k = 1) | RAG² | Hybrid | Merge |
|---|---|---|---|---|---|
| Context relevance: question vs passage, cosine, mean of the passages | Llama | 0.726 / 0.721 | 0.710 / 0.707 | 0.723 / 0.721 | 0.715 / 0.713 |
| | Mistral | 0.726 / 0.721 | 0.712 / 0.711 | 0.723 / 0.721 | 0.712 / 0.710 |
| Context relevance, cosine, best passage | Llama | 0.726 / 0.721 | 0.781 / 0.780 | 0.791 / 0.790 | 0.787 / 0.786 |
| | Mistral | 0.726 / 0.721 | 0.781 / 0.780 | 0.790 / 0.789 | 0.784 / 0.783 |
| Context relevance, Jaccard, mean | Llama | 0.061 / 0.064 | 0.042 / 0.043 | 0.044 / 0.045 | 0.043 / 0.044 |
| | Mistral | 0.061 / 0.064 | 0.042 / 0.044 | 0.044 / 0.046 | 0.043 / 0.044 |
| Context relevance, Jaccard, best | Llama | 0.061 / 0.064 | 0.088 / 0.090 | 0.090 / 0.093 | 0.090 / 0.093 |
| | Mistral | 0.061 / 0.064 | 0.088 / 0.091 | 0.091 / 0.094 | 0.090 / 0.092 |
| Grounding: explanation vs passage, cosine, mean | Llama | 0.744 / 0.741 | 0.763 / 0.760 | 0.778 / 0.775 | 0.770 / 0.768 |
| | Mistral | 0.746 / 0.743 | 0.776 / 0.775 | 0.788 / 0.787 | 0.775 / 0.775 |
| Grounding, cosine, best passage | Llama | 0.744 / 0.741 | 0.840 / 0.839 | 0.847 / 0.847 | 0.846 / 0.845 |
| | Mistral | 0.746 / 0.743 | 0.848 / 0.848 | 0.853 / 0.852 | 0.849 / 0.849 |
| Grounding, Jaccard, mean | Llama | 0.065 / 0.074 | 0.073 / 0.074 | 0.076 / 0.077 | 0.075 / 0.077 |
| | Mistral | 0.068 / 0.076 | 0.086 / 0.086 | 0.087 / 0.088 | 0.084 / 0.086 |
| Grounding, Jaccard, best | Llama | 0.065 / 0.074 | 0.132 / 0.139 | 0.136 / 0.145 | 0.138 / 0.147 |
| | Mistral | 0.068 / 0.076 | 0.147 / 0.152 | 0.148 / 0.153 | 0.147 / 0.151 |

**Table C. Consistency with the no-retrieval answer, fixed and broken answers, cost**

| Measure | Model | Standard RAG (k = 1) | RAG² | Hybrid | Merge |
|---|---|---|---|---|---|
| Explanation vs no-retrieval explanation, cosine | Llama | 0.940 / 0.934 | 0.926 / 0.920 | 0.927 / 0.921 | 0.927 / 0.920 |
| | Mistral | 0.963 / 0.960 | 0.957 / 0.954 | 0.957 / 0.955 | 0.957 / 0.955 |
| Explanation vs no-retrieval explanation, Jaccard | Llama | 0.434 / 0.436 | 0.372 / 0.371 | 0.370 / 0.368 | 0.367 / 0.366 |
| | Mistral | 0.528 / 0.530 | 0.466 / 0.467 | 0.465 / 0.467 | 0.467 / 0.469 |
| Same answer letter as no retrieval | Llama | 66.5% [63.9, 69.0] | 69.6% [67.1, 71.9] | 69.7% [67.2, 72.2] | 68.1% [65.5, 70.5] |
| | Mistral | 85.5% [83.5, 87.5] | 85.5% [83.5, 87.5] | 86.5% [84.5, 88.4] | 86.2% [84.2, 88.1] |
| Answers fixed by retrieval | Llama | 11.9% [10.1, 13.8] | 13.4% [11.6, 15.3] | 15.2% [13.3, 17.1] | 15.0% [13.1, 16.9] |
| | Mistral | 5.7% [4.5, 7.0] | 8.5% [7.1, 10.1] | 8.4% [7.1, 10.1] | 9.0% [7.5, 10.7] |
| Answers broken by retrieval | Llama | 13.5% [11.6, 15.5] | 10.0% [8.3, 11.7] | 8.4% [7.1, 10.1] | 9.5% [7.9, 11.3] |
| | Mistral | 6.5% [5.3, 7.9] | 3.7% [2.8, 4.8] | 3.2% [2.3, 4.2] | 3.2% [2.3, 4.2] |
| Tokens in (no retrieval: Llama 263 / 273, Mistral 258 / 269) | Llama | 459 / 471 | 5,908 / 5,918 | 6,013 / 6,008 | 5,920 / 5,918 |
| | Mistral | 454 / 466 | 5,951 / 5,953 | 6,016 / 6,019 | 5,867 / 5,881 |
| Tokens out (no retrieval: Llama 434 / 449, Mistral 490 / 503) | Llama | 403 / 409 | 316 / 331 | 311 / 332 | 314 / 342 |
| | Mistral | 472 / 485 | 542 / 553 | 537 / 547 | 534 / 547 |
| Seconds of the answer call (no retrieval: Llama 4.0 / 4.2, Mistral 10.9 / 11.7) | Llama | 5.4 / 5.7 | 3.5 / 3.7 | 3.2 / 3.7 | 4.4 / 4.8 |
| | Mistral | 10.6 / 11.5 | 17.6 / 19.5 | 16.8 / 18.2 | 13.5 / 15.9 |

- **The supervisor's answer similarity cannot say more than accuracy here.** The answers are letters, so the chosen option is either the right option (similarity 1) or another option; the median is 1.000 for every system and the mean rises with accuracy (Llama 0.883 to 0.906 for hybrid). It measures how close the wrong options are, not how the model writes.
- **Explanations lean a little more to the right option once passages are given** (Llama, cosine to the right option 0.669 without retrieval, 0.680 with RAG², hybrid and merge; Wilcoxon r +0.30 to +0.34, Holm p < 0.0001); for Mistral the gain is 0.004 to 0.005 (r +0.12 to +0.17). The share of questions whose explanation is closest to the right option rises for Llama from 40.2% to 48.5% with hybrid (+8.3 points, r +0.37, Holm p < 0.0001); for Mistral from 43.1% to 45.2% (not significant), and to 46.9% with the merge (Holm p 0.016).
- **Context relevance:** hybrid brings passages that are closer to the question than RAG²'s (Llama mean cosine 0.721 against 0.707, r +0.97: higher for almost every question; best passage 0.790 against 0.780); the merge lies between for Llama and is level with RAG² for Mistral. The standard RAG's single passage (0.721) is not comparable with the means and bests of 32 passages: its k differs.
- **Grounding:** the explanations of hybrid are closer to their passages than those of RAG² (Llama 0.775 against 0.760, r +0.68; Mistral 0.787 against 0.775, r +0.80); the merge is level with RAG² for Mistral. This is the similarity of two texts, not a check of facts.
- **Retrieval-induced errors:** hybrid breaks the fewest answers that were right without retrieval (Llama 8.4%, against 10.0% for RAG² and 13.5% for the standard RAG; Mistral 3.2% against 3.7% and 6.5%) and fixes the most for Llama (15.2%); the standard RAG at k = 1 breaks more answers than it fixes for both models.
- **Retrieval changes the answer letter for 30% (Llama) and 14% (Mistral) of the questions** and the explanation moderately (cosine to the no-retrieval explanation 0.92 and 0.955).
- **Cost:** the prompt grows from about 270 to about 6,000 tokens; the output shortens for Llama (449 to 331 tokens) and lengthens for Mistral (503 to 553). The seconds are those of the answer call on the host at that time (Llama with passages was not slower than without), so they are not a controlled latency.
- **Reading the tests:** with 1,272 pairs very small differences reach p < 0.0001; the rank-biserial correlation r (1 = higher for every pair that differs) and the sizes of the differences are what to read. Not measured: judge-based faithfulness and hallucination (paid), context recall (MedQA has no gold passages). Cosine between texts of very different length is a weak signal of agreement.

#### Other approaches that were tried and are not kept (2026-12-19)

These free checks were run on the MedQA validation questions and removed from the repository at the researcher's instruction (code, tests and tables); the numbers below were measured before the removal and cannot be recomputed from the repository now.

- **Where the evidence is lost.** For the 788 MedQA questions with short options, 65% to 70% of the questions whose prompt does not name the right option had no passage naming it anywhere in the saved RAG² search (the string test only sees whether an option is named).
- **More PubMed and PMC.** Searching again with 25%, 50% and 100% of the PubMed and PMC rows left the share of questions whose candidates name the right option unchanged (about -0.6 to +0.4 points per doubling, inside the noise).
- **Clusters.** Routing a query to its nearest topic clusters never beat the global search (Mistral lost 8.1 and 4.2 points naming the right option with 1 and 4 clusters of 2,048; with 16 to 64 clusters it was the same). Topic clusters used to add passages did no better than taking the next passages of the saved pool; clusters of the passages by answer option, used to check an answer, lowered accuracy on the removed cardio set. The 2,048 clusters had a simplified silhouette of 0.07.
- **Option-balanced selection** of the passages from the saved pool raised the share naming the right option by at most +1.4 points (not significant) and raised the wrong options more.
- **Selective answering.** Agreement between the answers of several runs of the same questions predicts whether an answer is right (AUROC 0.78 to 0.86); signals from the passages (the chosen option named, the re-ranker's scores) were weak (0.52 to 0.60). For Llama, taking the closed-book answer when more of two or more cheap extra runs agree with it lifted RAG² from 70.4% to 73.5% (p < 0.0001), for Mistral nothing. These results were exploratory and were not confirmed on the test split.

## 5. The proposed RAG: what each design changes

Each change is one part of the method name, so a run says what it used. Everything else is RAG²: the reasoning is the query, each source is searched on its own, the MedCPT cross-encoder re-ranks against the reasoning, the trained filter, the shared answer prompt, k = 1 to 32. Commands: `.claude/guide.md`; the code: `src/pipelines/proposed.py`, `src/retrieval/retriever.py`.

| Design | Method name | Change against RAG² | On validation |
|---|---|---|---|
| 1 hybrid fusion | `hybrid.baseline` | inside each source MedCPT and BGE-small both search and are fused (0.6 MedCPT, 0.4 BGE, Aziz et al. Eqs. 1-2); needs the BGE index (2.7 h GPU, once) | **the main candidate**: +1.0 point over RAG² on average over the six k and both models (Llama +3.3 and Mistral +0.4 at k = 32) |
| 7 merge | `hybrid.stepdownpool` | the reasoning and six Step-Down sub-queries are each searched by both encoders, fused per query, pooled, then re-ranked against the reasoning; needs the BGE index and a `subqueries` run | level with hybrid at k = 32 (Llama -1.3, Mistral +0.6) |
| 6 adaptive k | `proposed --tau 0.5 --k 10` | keep the passages of the pool whose rescaled cross-encoder score is at least tau | no MedQA run (it was run on the removed cardio subset only) |

Two other designs were tried on the cardio subset and removed on 2026-12-18 because they were not better than RAG²: Step-Down (`medcpt.stepdown`, the lists taken in turn: -0.7 on average) and the removal of near-copies (`+dedupe`: +0.6, not significant, few prompts change). Their runs and comparisons are no longer in the repository.
`medcpt.stepdownpool` (design 2 with the pooled lists, no answer run of its own) is the building block of the merge. Where this differs from the supervisor's method: his Step-Down also searches the question with its options and the question alone, uses one encoder pair for every query, keeps 3 chunks per sub-query and drops chunks below a similarity of 0.5; his fusion in the paper (0.4 and 0.6) is not what his notebook ran (the plain mean of the available scores); the build follows the paper's formula.

## 6. Limits

- 1,272 validation questions: a difference of 1 to 2 points cannot be shown (the smallest difference the exact McNemar test finds with 80% power is about 3 to 4 points); several of the hybrid and merge gains over RAG² are of this size, so they are positive estimates and not proven; the Holm p of the same difference depends on the number of pairs corrected together (hybrid against RAG², Llama, k = 32: 0.032 over nine pairs, 0.056 over twelve).
- The filter was trained on MedQA train questions and keeps 99.75% to 100% of the passages, so it is effectively inactive (the gain comes from the reasoning query, the balanced search and the re-ranking).
- The library is 2,217,616 chunks, 1.9% of the base paper's; the filter's labels use two different replies' perplexities, not the paper's Eq. 4 (open).
- The best k is chosen on the same questions (a little optimistic); the test split has not been run; GPT-4o-mini has no RAG² or proposed runs.
- The cardiovascular subset (the supervisor's) was used on validation from 2026-12-16 and removed with all its results on 2026-12-19; nothing on this page comes from it except where it is named as removed.

## 7. Files

- `results/<system>/<dataset>/<split>/<run>/` with `predictions.jsonl`, `run.json`, `report.json`; systems `no_retrieval`, `standard`, `baseline` (RAG²) and `proposed` (the four of `src/pipelines/`), and `retrieval/subqueries` (the Step-Down sub-query replies of `src/retrieval/subqueries.py`, not scored); a run folder is `<model>_<design>_k<k>` with the model `llama`, `mistral` or `gpt` and the design `standard`, `rag2`, `hybrid`, `merge`, `pool` or `rag2_adaptive` (for example `llama_hybrid_k16`, `mistral_rag2_k4`); a no-retrieval or sub-query run is just the model (`llama`). The filter is part of every design except `standard`.
- `results/comparisons/`: `medqa_levels.json` (the nine pairs of section 1, per model) and `medqa.json` (the other families: each k, the merge, the models); each pair has the difference, its 95% interval, McNemar p and Holm p; made by `python -m src.main compare --family <name>`.
- `results/experiments.jsonl` (one line per run), `results/protocol.json` (the written plan), `results/final_protocol.json` (the test lock).
