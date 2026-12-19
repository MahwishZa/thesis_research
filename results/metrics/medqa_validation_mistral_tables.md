# mistral: medqa validation, 1272 questions

No retrieval: 81.4% [79.1, 83.4]  
Standard RAG (k = 1): 80.5% [78.2, 82.6], McNemar p 0.4219 against No retrieval (gained 72, lost 83)  
RAG² (k = 32): 86.2% [84.2, 88.0], McNemar p 0.0000 against No retrieval (gained 108, lost 47)  
Hybrid (k = 32): 86.6% [84.6, 88.3], McNemar p 0.0000 against No retrieval (gained 107, lost 41)  
Merge (k = 32): 87.1% [85.2, 88.8], McNemar p 0.0000 against No retrieval (gained 114, lost 41)

### Table A. Answer quality

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Accuracy | 81.4% [79.2, 83.6] | 80.5% [78.4, 82.7] | 86.2% [84.2, 88.1] | 86.6% [84.6, 88.4] | 87.1% [85.1, 89.0] |
| Answer vs right option, cosine (the supervisor's definition) | 1.000 / 0.938 | 1.000 / 0.933 | 1.000 / 0.954 | 1.000 / 0.954 | 1.000 / 0.957 |
| Answer vs right option, Jaccard | 1.000 / 0.833 | 1.000 / 0.823 | 1.000 / 0.874 | 1.000 / 0.876 | 1.000 / 0.883 |
| Answer vs right option, Jaro-Winkler | 1.000 / 0.922 | 1.000 / 0.918 | 1.000 / 0.941 | 1.000 / 0.942 | 1.000 / 0.946 |
| Explanation vs right option, cosine | 0.672 / 0.670 | 0.677 / 0.673 | 0.677 / 0.673 | 0.677 / 0.674 | 0.680 / 0.675 |
| Explanation vs right option, Jaccard | 0.019 / 0.024 | 0.020 / 0.024 | 0.019 / 0.023 | 0.019 / 0.023 | 0.019 / 0.023 |
| Explanation vs chosen option, cosine | 0.676 / 0.675 | 0.682 / 0.679 | 0.679 / 0.678 | 0.680 / 0.679 | 0.682 / 0.679 |
| Explanation vs chosen option, Jaccard | 0.020 / 0.024 | 0.020 / 0.024 | 0.019 / 0.023 | 0.019 / 0.023 | 0.019 / 0.024 |
| Explanation closest to the right option (selection accuracy) | 43.1% [40.2, 45.8] | 43.0% [40.1, 45.7] | 45.4% [42.5, 48.0] | 45.2% [42.3, 47.8] | 46.9% [44.1, 49.6] |

Paired Wilcoxon tests of Table A (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Accuracy | Standard RAG (k = 1) | No retrieval | 1272 | -0.0086 | -0.07 | 0.3775 | 0.9053 |
| Accuracy | RAG² (k = 32) | No retrieval | 1272 | +0.0480 | +0.39 | < 0.0001 | < 0.0001 |
| Accuracy | Hybrid (k = 32) | No retrieval | 1272 | +0.0519 | +0.45 | < 0.0001 | < 0.0001 |
| Accuracy | Merge (k = 32) | No retrieval | 1272 | +0.0574 | +0.47 | < 0.0001 | < 0.0001 |
| Answer vs right option, cosine (the supervisor's definition) | Standard RAG (k = 1) | No retrieval | 1272 | -0.0050 | -0.11 | 0.2067 | 0.8268 |
| Answer vs right option, cosine (the supervisor's definition) | RAG² (k = 32) | No retrieval | 1272 | +0.0163 | +0.40 | < 0.0001 | < 0.0001 |
| Answer vs right option, cosine (the supervisor's definition) | Hybrid (k = 32) | No retrieval | 1272 | +0.0165 | +0.42 | < 0.0001 | < 0.0001 |
| Answer vs right option, cosine (the supervisor's definition) | Merge (k = 32) | No retrieval | 1272 | +0.0192 | +0.47 | < 0.0001 | < 0.0001 |
| Answer vs right option, Jaccard | Standard RAG (k = 1) | No retrieval | 1272 | -0.0105 | -0.14 | 0.1193 | 0.5967 |
| Answer vs right option, Jaccard | RAG² (k = 32) | No retrieval | 1272 | +0.0412 | +0.36 | < 0.0001 | 0.0006 |
| Answer vs right option, Jaccard | Hybrid (k = 32) | No retrieval | 1272 | +0.0431 | +0.38 | < 0.0001 | 0.0006 |
| Answer vs right option, Jaccard | Merge (k = 32) | No retrieval | 1272 | +0.0501 | +0.43 | < 0.0001 | < 0.0001 |
| Answer vs right option, Jaro-Winkler | Standard RAG (k = 1) | No retrieval | 1272 | -0.0037 | -0.09 | 0.3018 | 0.9053 |
| Answer vs right option, Jaro-Winkler | RAG² (k = 32) | No retrieval | 1272 | +0.0191 | +0.36 | < 0.0001 | 0.0005 |
| Answer vs right option, Jaro-Winkler | Hybrid (k = 32) | No retrieval | 1272 | +0.0197 | +0.41 | < 0.0001 | 0.0001 |
| Answer vs right option, Jaro-Winkler | Merge (k = 32) | No retrieval | 1272 | +0.0242 | +0.46 | < 0.0001 | < 0.0001 |
| Explanation vs right option, cosine | Standard RAG (k = 1) | No retrieval | 1272 | +0.0036 | +0.14 | < 0.0001 | 0.0002 |
| Explanation vs right option, cosine | RAG² (k = 32) | No retrieval | 1272 | +0.0036 | +0.12 | 0.0002 | 0.0022 |
| Explanation vs right option, cosine | Hybrid (k = 32) | No retrieval | 1272 | +0.0045 | +0.15 | < 0.0001 | 0.0001 |
| Explanation vs right option, cosine | Merge (k = 32) | No retrieval | 1272 | +0.0051 | +0.17 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | Standard RAG (k = 1) | No retrieval | 1272 | +0.0005 | +0.18 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | RAG² (k = 32) | No retrieval | 1272 | -0.0006 | -0.14 | < 0.0001 | 0.0003 |
| Explanation vs right option, Jaccard | Hybrid (k = 32) | No retrieval | 1272 | -0.0004 | -0.12 | 0.0003 | 0.0040 |
| Explanation vs right option, Jaccard | Merge (k = 32) | No retrieval | 1272 | -0.0002 | -0.09 | 0.0053 | 0.0427 |
| Explanation vs chosen option, cosine | Standard RAG (k = 1) | No retrieval | 1270 | +0.0035 | +0.13 | < 0.0001 | 0.0014 |
| Explanation vs chosen option, cosine | RAG² (k = 32) | No retrieval | 1271 | +0.0025 | +0.10 | 0.0032 | 0.0288 |
| Explanation vs chosen option, cosine | Hybrid (k = 32) | No retrieval | 1271 | +0.0036 | +0.11 | 0.0006 | 0.0073 |
| Explanation vs chosen option, cosine | Merge (k = 32) | No retrieval | 1271 | +0.0035 | +0.13 | < 0.0001 | 0.0006 |
| Explanation vs chosen option, Jaccard | Standard RAG (k = 1) | No retrieval | 1270 | +0.0003 | +0.13 | < 0.0001 | 0.0009 |
| Explanation vs chosen option, Jaccard | RAG² (k = 32) | No retrieval | 1271 | -0.0006 | -0.15 | < 0.0001 | 0.0001 |
| Explanation vs chosen option, Jaccard | Hybrid (k = 32) | No retrieval | 1271 | -0.0006 | -0.14 | < 0.0001 | 0.0005 |
| Explanation vs chosen option, Jaccard | Merge (k = 32) | No retrieval | 1271 | -0.0004 | -0.10 | 0.0017 | 0.0173 |
| Explanation closest to the right option (selection accuracy) | Standard RAG (k = 1) | No retrieval | 1272 | -0.0008 | -0.00 | 0.9456 | 0.9456 |
| Explanation closest to the right option (selection accuracy) | RAG² (k = 32) | No retrieval | 1272 | +0.0228 | +0.12 | 0.0575 | 0.4027 |
| Explanation closest to the right option (selection accuracy) | Hybrid (k = 32) | No retrieval | 1272 | +0.0212 | +0.12 | 0.0732 | 0.4393 |
| Explanation closest to the right option (selection accuracy) | Merge (k = 32) | No retrieval | 1272 | +0.0385 | +0.21 | 0.0015 | 0.0161 |

### Table B. Context quality (passages given to the answer)

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Passages per question | - | 1.000 / 1.000 | 32.0 / 32.0 | 32.0 / 32.0 | 32.0 / 32.0 |
| Context relevance: question vs passage, cosine, mean | - | 0.726 / 0.721 | 0.712 / 0.711 | 0.723 / 0.721 | 0.712 / 0.710 |
| Context relevance: question vs passage, cosine, best | - | 0.726 / 0.721 | 0.781 / 0.780 | 0.790 / 0.789 | 0.784 / 0.783 |
| Context relevance: question vs passage, Jaccard, mean | - | 0.061 / 0.064 | 0.042 / 0.044 | 0.044 / 0.046 | 0.043 / 0.044 |
| Context relevance: question vs passage, Jaccard, best | - | 0.061 / 0.064 | 0.088 / 0.091 | 0.091 / 0.094 | 0.090 / 0.092 |
| Grounding: explanation vs passage, cosine, mean | - | 0.746 / 0.743 | 0.776 / 0.775 | 0.788 / 0.787 | 0.775 / 0.775 |
| Grounding: explanation vs passage, cosine, best | - | 0.746 / 0.743 | 0.848 / 0.848 | 0.853 / 0.852 | 0.849 / 0.849 |
| Grounding: explanation vs passage, Jaccard, mean | - | 0.068 / 0.076 | 0.086 / 0.086 | 0.087 / 0.088 | 0.084 / 0.086 |
| Grounding: explanation vs passage, Jaccard, best | - | 0.068 / 0.076 | 0.147 / 0.152 | 0.148 / 0.153 | 0.147 / 0.151 |

Paired Wilcoxon tests of Table B (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Passages per question | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -30.9984 | -1.00 | < 0.0001 | < 0.0001 |
| Passages per question | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0008 | +1.00 | 1.0000 | 1.0000 |
| Passages per question | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0008 | +1.00 | 1.0000 | 1.0000 |
| Context relevance: question vs passage, cosine, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | +0.0100 | +0.26 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0105 | +0.96 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | -0.0005 | -0.10 | 0.0014 | 0.0124 |
| Context relevance: question vs passage, cosine, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0596 | -0.93 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0090 | +0.84 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0029 | +0.20 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | +0.0204 | +0.72 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0019 | +0.53 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0003 | +0.04 | 0.2549 | 1.0000 |
| Context relevance: question vs passage, Jaccard, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0267 | -0.79 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0028 | +0.40 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0016 | +0.16 | 0.0001 | 0.0012 |
| Grounding: explanation vs passage, cosine, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0321 | -0.49 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0122 | +0.80 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0005 | +0.02 | 0.5811 | 1.0000 |
| Grounding: explanation vs passage, cosine, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.1049 | -0.99 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0047 | +0.29 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0013 | +0.07 | 0.0419 | 0.2933 |
| Grounding: explanation vs passage, Jaccard, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0108 | -0.40 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0019 | +0.27 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | -0.0007 | -0.08 | 0.0108 | 0.0865 |
| Grounding: explanation vs passage, Jaccard, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0765 | -0.96 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0008 | +0.04 | 0.1876 | 1.0000 |
| Grounding: explanation vs passage, Jaccard, best | Merge (k = 32) | RAG² (k = 32) | 1272 | -0.0009 | -0.02 | 0.6317 | 1.0000 |

### Table C. Consistency with the no-retrieval answer and cost

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Explanation vs no-retrieval explanation, cosine | - | 0.963 / 0.960 | 0.957 / 0.954 | 0.957 / 0.955 | 0.957 / 0.955 |
| Explanation vs no-retrieval explanation, Jaccard | - | 0.528 / 0.530 | 0.466 / 0.467 | 0.465 / 0.467 | 0.467 / 0.469 |
| Same answer letter as no retrieval | - | 85.5% [83.5, 87.5] | 85.5% [83.5, 87.5] | 86.5% [84.5, 88.4] | 86.2% [84.2, 88.1] |
| Answers fixed by retrieval | - | 5.7% [4.5, 7.0] | 8.5% [7.1, 10.1] | 8.4% [7.1, 10.1] | 9.0% [7.5, 10.7] |
| Answers broken by retrieval | - | 6.5% [5.3, 7.9] | 3.7% [2.8, 4.8] | 3.2% [2.3, 4.2] | 3.2% [2.3, 4.2] |
| Tokens in | 258 / 269 | 454 / 466 | 5,950 / 5,953 | 6,016 / 6,019 | 5,867 / 5,881 |
| Tokens out | 490 / 503 | 472 / 485 | 542 / 553 | 536 / 547 | 534 / 547 |
| Seconds (answer call) | 10.9 / 11.7 | 10.6 / 11.5 | 17.6 / 19.5 | 16.8 / 18.2 | 13.5 / 15.9 |

Paired Wilcoxon tests of Table C (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Tokens in | Standard RAG (k = 1) | No retrieval | 1272 | +196.9473 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | RAG² (k = 32) | No retrieval | 1272 | +5684.0487 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | Hybrid (k = 32) | No retrieval | 1272 | +5749.5401 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | Merge (k = 32) | No retrieval | 1272 | +5611.8656 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens out | Standard RAG (k = 1) | No retrieval | 1272 | -18.0118 | -0.21 | < 0.0001 | < 0.0001 |
| Tokens out | RAG² (k = 32) | No retrieval | 1272 | +49.8648 | +0.50 | < 0.0001 | < 0.0001 |
| Tokens out | Hybrid (k = 32) | No retrieval | 1272 | +43.9363 | +0.47 | < 0.0001 | < 0.0001 |
| Tokens out | Merge (k = 32) | No retrieval | 1272 | +43.6926 | +0.46 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Standard RAG (k = 1) | No retrieval | 1272 | -0.2501 | -0.03 | 0.3340 | 0.3340 |
| Seconds (answer call) | RAG² (k = 32) | No retrieval | 1272 | +7.8248 | +0.89 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Hybrid (k = 32) | No retrieval | 1272 | +6.4798 | +0.81 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Merge (k = 32) | No retrieval | 1272 | +4.1673 | +0.48 | < 0.0001 | < 0.0001 |
