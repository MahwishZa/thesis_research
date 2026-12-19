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

#### Where the right option's evidence gets lost (laptop runs of `evidence-funnel`, 2026-12-18)

For the questions with short options (788 of 1,272), the right option is named (a string test) in the passages the answer was given, in the best 32 passages of the saved search, or anywhere in the saved pool (every candidate). A question is lost when no prompt passage names it; the rows below say where it is first named, with the model's answers (right / wrong):

| Run | checkable | prompt names it | best 32 | whole pool | lost | in the best 32 | in the pool, ranked lower | never found |
|---|---|---|---|---|---|---|---|---|
| MedQA, Llama, RAG² k = 16 | 788 | 407 (51.6%) | 461 (58.5%) | 521 (66.1%) | 381 | 54 (34 / 20) | 60 (39 / 21) | 267 (159 / 108) |
| MedQA, Mistral, RAG² k = 16 | 788 | 433 (54.9%) | 491 (62.3%) | 558 (70.8%) | 355 | 58 (48 / 10) | 67 (54 / 13) | 230 (186 / 44) |
| MedQA, Llama, hybrid k = 32 | 788 | 489 (62.1%) | 489 (62.1%) | 541 (68.7%) | 299 | 0 | 52 (25 / 27) | 247 (162 / 85) |
| MedQA, Mistral, hybrid k = 32 | 788 | 497 (63.1%) | 497 (63.1%) | 563 (71.4%) | 291 | 0 | 66 (51 / 15) | 225 (189 / 36) |
| MedQA, Llama, merge k = 32 | 788 | 496 (62.9%) | 497 (63.1%) | 607 (77.0%) | 292 | 1 (0 / 1) | 110 (73 / 37) | 181 (114 / 67) |
| MedQA, Mistral, merge k = 32 | 788 | 506 (64.2%) | 506 (64.2%) | 642 (81.5%) | 282 | 0 | 136 (98 / 38) | 146 (121 / 25) |

Which source names the right option (laptop runs of `evidence-funnel`, 2026-12-19, RAG² k = 16, 788 checkable questions; the saved pool holds 32 candidates per source for every question, 25,216 per source):

| Source | Llama: candidates naming it | Llama: questions it names it for | Llama: only this source | Mistral: candidates naming it | Mistral: questions it names it for | Mistral: only this source |
|---|---|---|---|---|---|---|
| Textbooks | 9.42% | 429 (54.4%) | 46 (5.8%) | 10.82% | 453 (57.5%) | 38 (4.8%) |
| CPG | 8.28% | 401 (50.9%) | 29 (3.7%) | 9.93% | 435 (55.2%) | 40 (5.1%) |
| PubMed | 5.88% | 339 (43.0%) | 19 (2.4%) | 7.17% | 382 (48.5%) | 24 (3.0%) |
| PMC | 3.69% | 259 (32.9%) | 10 (1.3%) | 4.53% | 276 (35.0%) | 8 (1.0%) |

- **PubMed and PMC are the weakest sources and add little:** a PubMed or PMC candidate names the right option half as often as a textbook or CPG one, and only 29 (Llama) and 32 (Mistral) of 788 questions (3.7% and 4.1%) have the right option named by PubMed or PMC alone. The library holds 20 of about 1,300 PubMed files, so a larger PubMed would help more than these shares suggest, but nothing here measures by how much (◻ a guess: under 1 accuracy point, inside the noise). The textbooks and CPG are complete and name it for 51% to 58% of the questions.

- **Wrong answers without evidence in the prompt split two ways.** About a quarter to a third had the right option in the saved pool or the best 32 (RAG² k = 16: Llama 41 of 149, Mistral 23 of 67; hybrid k = 32: Llama 27 of 112, Mistral 15 of 51) and the rest were never found.
- **Little is left for a better selection.** At hybrid k = 32 the prompt names the right option for 62.1% and 63.1% of the checked questions, the whole pool for 68.7% and 71.4%. If every wrong answer whose evidence is in the pool became right, accuracy on these questions would rise by at most +3.4 points (Llama, 27 of 788) and +1.9 (Mistral, 15 of 788); a real selection would gain less. Wrong answers never found are 85 of 788 (10.8%) for Llama and 36 of 788 (4.6%) for Mistral.
- **Reading: the largest remaining limit is that the library often holds no passage naming the right option** (the library is 1.9% of the base paper's, ◻ a likely reason, not tested); ranking and the cut by k are the smaller part, the model reading evidence it was given the smallest on Mistral.

#### Selective answering: can the answers of a run be trusted selectively? (`selective-check`, 2026-12-19, MedQA validation, 1,272 questions)

A selective system answers only when a confidence signal is high. The signals here are made from the other saved runs of the same questions (no model call, nothing trained, the test split untouched): whether the closed-book answer is the same letter, the share of the other k of the same design that give the same letter ("same-design vote"), the share of all 18 other runs of the model that do ("all-runs vote"), and whether the other model's run gives the same letter. The signals and the target of 90% were fixed before the first run. The final run gated here is hybrid at k = 32 (accuracy 73.7% for Llama, 86.6% for Mistral); the same analysis for RAG² at k = 32 (70.4%, 86.2%) gives the same picture.

| Signal | Llama: AUROC [95%] | Llama: AURC | Mistral: AUROC [95%] | Mistral: AURC | Tokens per question to make the signal |
|---|---|---|---|---|---|
| closed-book agrees | 0.685 [0.651, 0.711] | 0.177 | 0.641 [0.608, 0.681] | 0.099 | 722 / 772 (the closed-book run is already needed by RAG²) |
| same-design vote (5 other k) | 0.804 [0.771, 0.828] | 0.118 | 0.780 [0.742, 0.819] | 0.062 | 8,977 / 9,555 |
| all-runs vote (18 other runs + closed-book) | 0.835 [0.809, 0.858] | 0.098 | 0.848 [0.817, 0.880] | 0.041 | 40,811 / 43,146 |
| other model agrees | 0.858 [0.836, 0.879] | 0.101 | 0.695 [0.659, 0.732] | 0.082 | 6,566 / 6,341 |
| (no signal: error of the final run) | | 0.263 | | 0.134 | |
| (oracle: every wrong answer last) | | 0.038 | | 0.010 | |

Operating point: the smallest signal level whose selective accuracy on one half of the questions (even or odd) is at least 90% with at least 30 answers, tested on the other half, both ways pooled:

| Signal | Llama: answered, right [95%] | Mistral: answered, right [95%] |
|---|---|---|
| closed-book agrees | no level reached 90% (all answered where the letters agree: 70% of the questions, 84.0% right) | 86.5% answered, 90.4% right [88.5, 92.0] |
| same-design vote | 57.5% answered, 89.5% right [87.0, 91.5] | 90.7% answered, 90.5% right [88.6, 92.0] |
| all-runs vote | 59.4% answered, 89.7% right [87.3, 91.7] | 92.1% answered, 90.4% right [88.5, 91.9] |
| other model agrees | 72.9% answered, 92.8% right [90.9, 94.3] | 72.9% answered, 92.8% right [90.9, 94.3] |

Voting and arbitration against the final run (the same 1,272 questions, McNemar's exact test; the two tests were made together, Holm p for Llama 0.0048 and 0.018):

| Rule | Llama | Mistral |
|---|---|---|
| Plurality vote of all runs | 77.0%: +3.2 [+1.2, +5.3] points, gained 108, lost 67, p 0.0024 | 86.8%: +0.2 [-1.1, +1.5], gained 36, lost 33, p 0.81 |
| Arbitration: where the closed-book and the final letters differ, take the closed-book letter if strictly more of the other runs give it | 75.8%: +2.0 [+0.4, +3.7], gained 69, lost 43, p 0.018 (148 answers switched) | 86.7%: +0.2 [-0.9, +1.2], gained 22, lost 20, p 0.88 (47 switched) |

- **Agreement between runs carries real information about correctness.** AUROC 0.78 to 0.86 for the vote signals (0.5 is chance); the area under the risk-coverage curve falls from 0.263 to 0.098 (Llama) and from 0.134 to 0.041 (Mistral) with the all-runs vote, against an oracle of 0.038 and 0.010. Answering only where the signal is high gives about 90% accuracy while answering 57% (Llama, same-design vote) to 92% (Mistral) of the questions, and 92.8% for the 73% of questions where the two models agree.
- **It is cross-run consistency, not evidence.** None of these signals looks at the passages. A signal from the evidence itself (does the prompt name the chosen option, the re-ranker's scores) has not been tested; it needs the corpus files on the laptop.
- **The signals cost tokens.** The closed-book signal is free (that run is already made for RAG²) but is the weakest (AUROC 0.64 to 0.69). A vote over all 19 other runs reads about 41,000 tokens per question, six times one hybrid run (about 6,300), so the vote and the arbitration describe what agreement carries; they are not a cheap system.
- **Gains from voting and arbitration appear for Llama, not for Mistral.** Llama at k = 32 gains +3.2 and +2.0 points; Mistral gains +0.2 (not significant). This matches the earlier finding that the weaker model gains more from the design.
- **Exploratory:** four signals, two models and two final runs were looked at on the same validation questions; the half-and-half operating points are the only held-out part inside validation. A rule must be fixed and confirmed once on the test split.

**Cheap voting (`selective-check`, 2026-12-19).** The all-runs vote reads about 41,000 tokens per question. A cheaper family was fixed in advance, without searching over subsets: the closed-book run (already made for RAG²) plus the m cheapest other runs of the same design by their mean tokens (hybrid at k = 1, 2, 4, 8, 16). One search serves every k, so these runs add model calls only, not searches. Hybrid at k = 32 is the final run:

| m (cheapest runs added) | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Tokens per question for the signal | 722 / 772 | 1,612 / 1,733 | 2,666 / 2,886 | 4,066 / 4,402 | 6,171 / 6,643 | 9,699 / 10,327 |
| Llama: AUROC | 0.685 | 0.744 | 0.779 | 0.799 | 0.806 | 0.814 |
| Llama: AUROC gain over closed-book alone [95%] | | +0.059 [+0.041, +0.080] | +0.094 [+0.072, +0.117] | +0.114 [+0.091, +0.140] | +0.122 [+0.096, +0.150] | +0.130 [+0.103, +0.157] |
| Llama: answered, right at the 90% target | none reached | none reached | 52.5%, 90.7% | 49.2%, 92.5% | 55.9%, 89.9% | 53.1%, 90.8% |
| Mistral: AUROC | 0.641 | 0.713 | 0.742 | 0.767 | 0.785 | 0.793 |
| Mistral: answered, right at the 90% target | 86.5%, 90.4% | 80.7%, 92.5% | 89.0%, 90.6% | 85.8%, 91.8% | 90.1%, 90.5% | 89.1%, 90.9% |

Tokens are Llama / Mistral. For comparison, the vote over all 18 other runs has AUROC 0.835 and 0.848 at about 41,000 and 43,000 tokens. Closed-book plus three cheap runs keeps most of that discrimination at a tenth of the cost. Every cheap signal has a clearly higher AUROC than closed-book agreement alone (the interval of the paired difference is above 0 in all 24 cases of the four final runs). Arbitration (where the closed-book and the final letters differ, take the closed-book letter if strictly more of the cheap runs give it) against the final run, McNemar's exact test, tokens per question including the final run and the closed-book run:

| m | tokens (Llama hybrid) | Llama hybrid k = 32 | Llama RAG² k = 32 | Mistral hybrid k = 32 |
|---|---|---|---|---|
| 1 | 7,953 | +0.3 [-1.4, +2.0], p 0.79 | +2.0 [+0.3, +3.6], p 0.022 | -0.7 [-1.9, +0.4], p 0.28 |
| 2 | 9,006 | +0.4 [-1.1, +1.9], p 0.68 | +3.1 [+1.7, +4.5], p < 0.0001 | -0.1 [-1.0, +0.9], p 1.00 |
| 3 | 10,406 | +1.1 [-0.6, +2.8], p 0.24 | +3.5 [+1.9, +5.1], p < 0.0001 | +0.2 [-0.9, +1.4], p 0.78 |
| 4 | 12,511 | +2.2 [+0.6, +3.8], p 0.0078 | +3.5 [+2.1, +5.0], p < 0.0001 | +0.2 [-0.8, +1.3], p 0.76 |
| 5 | 16,040 | +2.3 [+0.7, +3.9], p 0.0076 | +3.5 [+1.9, +5.0], p < 0.0001 | +0.1 [-1.0, +1.2], p 1.00 |

- **For Llama, a few cheap extra calls recover the gain of hybrid for RAG²:** arbitration with closed-book and the two cheapest runs lifts RAG² from 70.4% to 73.5% (+3.1 points, p < 0.0001) for about 1.9 thousand tokens more than the final run and its closed-book run, the same accuracy as hybrid at k = 32 (73.7%). On hybrid itself the gain needs four cheap runs (+2.2, p 0.0078).
- **For Mistral nothing is gained:** the differences lie between -1.0 and +0.2 points, all p of 0.13 or more. Its accuracy is already 86%, and the closed-book and RAG answers rarely disagree in a way the votes can settle.
- **Exploratory:** about 10 rules per final run were looked at on the validation questions, so only the clear ones count (Holm over ten would still leave p of 0.0078 below 0.05). The gains must be confirmed once on the test split with one rule fixed beforehand. Tokens count model calls only; the search is shared by all k.
- **The evidence signals** (does the prompt name the chosen option, the re-ranker's scores; `--evidence`) are built but need the corpus files, so they are run on the laptop; their results are not on this page yet.

**Signals from the passages themselves (`selective-check --evidence`, laptop runs 2026-12-19; the 788 questions with short options; hybrid at k = 32).** Do the passages the answer was given tell whether the answer is right? AUROC (0.5 is chance); the third and fifth columns are the gain over "closed-book agrees" with the 95% interval of the paired difference:

| Signal | Llama: AUROC | Llama: against closed-book | Mistral: AUROC | Mistral: against closed-book |
|---|---|---|---|---|
| closed-book agrees (the free reference) | 0.676 | | 0.668 | |
| chosen option named in some passage | 0.588 | -0.088 [-0.134, -0.038] | 0.581 | -0.087 [-0.159, -0.010] |
| support margin (passages naming the chosen option minus the most any other gets) | 0.595 | -0.081 [-0.137, -0.027] | 0.575 | -0.094 [-0.166, -0.018] |
| chosen option named alone | 0.541 | -0.135 [-0.176, -0.092] | 0.535 | -0.134 [-0.196, -0.071] |
| top re-ranker score | 0.524 | -0.152 [-0.212, -0.085] | 0.539 | -0.130 [-0.209, -0.030] |
| mean re-ranker score | 0.552 | -0.124 [-0.185, -0.060] | 0.558 | -0.111 [-0.194, -0.012] |
| closed-book agrees AND chosen option named | 0.650 | -0.026 [-0.057, +0.005] | 0.652 | -0.017 [-0.063, +0.036] |
| closed-book first, then the support margin | 0.709 | +0.033 [+0.005, +0.058] | 0.697 | +0.028 [-0.012, +0.071] |
| closed-book first, then the top re-ranker score | 0.697 | +0.021 [-0.004, +0.049] | 0.700 | +0.031 [-0.010, +0.075] |
| for comparison: closed-book + 3 cheap runs | 0.802 | +0.126 [+0.094, +0.160] | 0.788 | +0.119 [+0.078, +0.167] |

Inside the questions where the closed-book answer agrees (574 of 788 for Llama, 687 for Mistral), the evidence signals separate right from wrong answers only weakly (AUROC 0.52 to 0.61; the mean re-ranker score is the best, 0.609 and 0.598); inside those where it differs they are at chance (0.47 to 0.56).

- **The passages alone are a poor guide to trust.** Whether the prompt names the chosen option, how much more it names it than another option, and the re-ranker's scores all rank right and wrong answers far worse than free closed-book agreement (the interval of every difference is below 0). Combining closed-book agreement first and the support margin second gains +0.033 for Llama (borderline) and nothing clear for Mistral.
- **What does carry information is agreement between several runs.** Two or three cheap extra runs give an AUROC of 0.74 to 0.80; no signal from the passages comes near it. The string test only sees whether an option is named; a passage can support an option without naming it, and the model often answers right without leaning on its passages (earlier sections).
- **Stopping rule applied (fixed before the run):** no signal from the evidence clearly beats closed-book agreement, so this direction is closed. The signals worth keeping are the agreement ones (closed-book plus a few cheap runs).
- **A bug found in the laptop run:** on Windows the final run counted as one of its own voters (the run name was compared with a path joined by a backslash), which only touches the lines that use all runs of the design, the same-design vote, closed-book + 6 cheapest, the all-runs plurality and arbitration; their numbers on this page come from the corrected sandbox run (18 other runs, 5 of the same design). The evidence signals and the cheap votes with up to five runs are not affected. Fixed in the command and tested.

#### What clustering did in the free checks (laptop runs, 2026-12-18)

- **Option clusters as a verifier (`cluster-check`).** Checked on the removed cardio subset only (Llama, RAG² and hybrid at k = 16): the clusters follow the evidence but keeping the more-voted answer where the closed-book and the run's answers differ lowered accuracy in all eight rows (-3.0 to -6.5 points), so as a verifier this is not viable. It was not rerun on MedQA.
- **Topic clusters of the corpus as an expansion (`cluster-corpus`, `cluster-expansion`; 2,048 clusters of median 1,064 chunks).** The passages of one prompt lie in 6.6 to 7.0 different clusters. 16 passages were added to the run's 16 in three ways; the right option is named in:

| Run (RAG² k = 16) | own 16 | + 16 next of the saved pool | + 16 by feedback, whole library | + 16 by feedback, 4 main clusters | lost questions recovered (pool / library / clusters) |
|---|---|---|---|---|---|
| MedQA, Llama | 51.6% | 58.5% | 55.7% | 56.1% | 54 / 32 / 35 of 381 |
| MedQA, Mistral | 54.9% | 62.3% | 59.8% | 58.9% | 58 / 38 / 31 of 355 |

  The clusters recover about the same as a second search of the whole library (MedQA: +0.4 [-0.5, +1.3] and -0.9 [-1.9, +0.1] points, Holm 0.58 and 0.12) and less than simply taking the next 16 of the saved pool (MedQA: -2.4 [-4.0, -0.8], Holm 0.011 for Llama; -3.4 [-5.2, -1.6], Holm 0.0005 for Mistral). The wrong options are named more often after adding passages as well (control up 4 to 8 points), so the margin does not improve. Reading: on this evidence the topic clusters add nothing beyond a larger k; this tests one setting (2,048 clusters, 4 used, feedback from the run's own passages), not routing by the question or summaries of clusters.
- **Cluster-aware routing (`cluster-route-check`, laptop runs 2026-12-19, RAG² k = 16, 788 checkable questions, 2,048 clusters).** The same search as the saved RAG² pool (global candidates reproduced for 788 of 788 questions; N = all clusters reproduces them exactly), restricted in each source to the chunks of the query's N nearest clusters, with the global candidates filling a source that has too few:

| Nearest clusters N | 1 | 4 | 16 | 64 | global |
|---|---|---|---|---|---|
| Llama: candidates name the right option | 61.3% | 64.5% | 66.5% | 66.4% | 66.1% |
| Llama: margin over the wrong options | +18.1% | +17.8% | +18.0% | +18.0% | +17.7% |
| Llama: against global, gained / lost, Holm | 24 / 62, 0.0002 | 29 / 42, 0.46 | 22 / 19, 1.00 | 13 / 11, 1.00 | |
| Mistral: candidates name the right option | 62.7% | 66.6% | 68.8% | 70.7% | 70.8% |
| Mistral: margin over the wrong options | +18.4% | +18.4% | +19.9% | +22.1% | +22.2% |
| Mistral: against global, gained / lost, Holm | 11 / 75, < 0.0001 | 17 / 50, 0.0002 | 9 / 25, 0.018 | 6 / 7, 1.00 | |
| Share of the global candidates kept (Llama / Mistral) | 34.5% / 36.7% | 45.4% / 48.1% | 67.1% / 69.7% | 86.5% / 88.3% | 100% |
| Queries filled from the global search (Llama / Mistral) | 63.7% / 62.1% | 3.8% / 3.7% | 0.0% | 0.0% | |

  Routing never beat the global search: with few clusters it loses right-option evidence (Mistral: -8.1 points at N = 1, -4.2 at N = 4, -2.0 at N = 16, all significant after Holm; Llama: -4.8 at N = 1, significant), and with 16 to 64 clusters it is the same (Llama +0.4 and +0.3, not significant). The margin over the wrong options did not rise (Mistral falls from +22.2% to +18.4%); Hit@k, MRR and nDCG are equal or lower. This is what an exact search predicts: restricting it to some clusters can only drop chunks that the whole search ranks high, it cannot find evidence the whole search misses. Routing itself takes 0.1 to 0.2 ms per query; the search seconds did not fall (38.5 s global against 42 to 46 s routed for Llama), because this check scores every row and then leaves some out: it is a check of the evidence, not a speed test (a speed gain would need the rows stored by cluster, and the whole search takes under a minute for 788 queries).
- **Quality of the 2,048 clusters (`cluster-quality`, 100,000 sampled chunks).** Simplified silhouette 0.068, Davies-Bouldin 3.45, Calinski-Harabasz 26.8: the clusters are weakly separated, as is usual for dense embeddings (◻). Against the source of the chunk purity is 0.760 (the largest source alone is 44.6%) and NMI 0.154: clusters follow topics, not sources. Against the textbook of a textbook chunk purity is 0.923 (the largest book alone is 24.7%) and NMI 0.621 over 18 books and 6,089 sampled chunks: the clusters group chunks by subject, but with 2,048 clusters each holds about 3 sampled textbook chunks, so purity is inflated (◻ not recomputed on all 133,846 textbook chunks). The central chunks of five clusters are readable topics (drug dosing labels, patient-reported outcomes, heart failure and bypass, coronary intervention and bleeding) and one is not medical (soil sampling, from a PMC article), which shows that PMC holds some articles outside medicine (◻ one cluster only, not counted). Tidy clusters did not give better retrieval.
- **Option-balanced selection from the saved pool (`selection-check`, 16 or 32 passages chosen from the 128 of the saved pool by option clusters, BGE-small).** Share of the checkable questions whose chosen passages name the right option:

| Run | the run's own | best by score, no per-source limit | equal slots per option | at least 2 per option, then by score | same, centres "question + option" | largest difference from the run's own [95%], Holm p |
|---|---|---|---|---|---|---|
| MedQA, Llama, RAG² k = 16 | 51.6% | 53.4% | 54.3% | 54.9% | 54.4% | +3.3 [+1.3, +5.3], 0.0093 |
| MedQA, Mistral, RAG² k = 16 | 54.9% | 55.3% | 55.3% | 56.6% | 55.6% | +1.6 [-0.4, +3.6], 0.68 |
| MedQA, Llama, hybrid k = 32 | 62.1% | 62.1% | 62.4% | 63.5% | 62.4% | +1.4 [+0.5, +2.3], 0.017 |
| MedQA, Mistral, hybrid k = 32 | 63.1% | 63.1% | 63.3% | 63.7% | 63.6% | +0.6 [-0.1, +1.4], 0.90 |
| MedQA, Llama, merge k = 32 | 62.9% | 63.1% | 62.7% | 63.7% | 63.3% | +0.8 [-0.1, +1.6], 0.73 |
| MedQA, Mistral, merge k = 32 | 64.2% | 64.2% | 65.6% | 65.5% | 65.2% | +1.4 [-0.6, +3.4], 0.64 |

  The whole saved pool names it for 66.1% and 70.8% (MedQA RAG²), 68.7% and 71.4% (MedQA hybrid). The best way, at least two passages per option and then by score, adds up to +3.3 points to the share naming the right option (MedQA, Llama, RAG² k = 16; Holm 0.0093) and +1.4 at the main candidate (Llama, hybrid k = 32; Holm 0.017); for Mistral it is at most +1.6 and not significant. The wrong options are named more often as well (MedQA, Llama, RAG² k = 16: from 28.0% to 31.5%), so the margin of the right over the wrong options does not rise (23.7% against 23.4%): the selection does not single out the right option, it spreads the passages. Since the ceiling of any selection from the pool is +3.4 points of accuracy (Llama) and +1.9 (Mistral) at hybrid k = 32, no paid run of this selection is planned.

  **The merge's larger pool is mostly unspecific (laptop runs of `selection-check`, 2026-12-19).** The merge's saved pool holds about 660 to 700 passages per question (seven queries, 32 per source each) and names the right option for 77.0% (Llama) and 81.5% (Mistral) of the checkable questions, against 62.9% and 64.2% in the prompt. But it names the wrong options just as often (66.3% and 70.4% of the questions, for the mean of the three), so the margin of the right option over the wrong ones falls from +24.2% and +25.4% in the prompt to +10.7% and +11.0% in the whole pool: most of the extra "named" is the string test meeting a bigger pile of passages, not evidence that belongs to the question. Choosing 32 from the pool by option clusters changes the share naming the right option by at most +0.8 points (Llama, Holm 0.73) and +1.4 (Mistral, Holm 0.64), none significant, and every option-balanced rule raises the wrong options more (38.8% to 40.4% to 45.8%), so the margin falls. The earlier upper bound of +4.7 and +4.8 accuracy points from a better selection (the wrong answers whose evidence sat lower in the merge pool) is therefore not a realistic target (◻ it assumed every such answer would be fixed).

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
