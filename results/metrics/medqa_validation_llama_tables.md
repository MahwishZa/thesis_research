# llama: medqa validation, 1272 questions

No retrieval: 67.0% [64.3, 69.5]  
Standard RAG (k = 1): 65.3% [62.7, 67.9], McNemar p 0.2658 against No retrieval (gained 151, lost 172)  
RAG² (k = 32): 70.4% [67.9, 72.9], McNemar p 0.0126 against No retrieval (gained 171, lost 127)  
Hybrid (k = 32): 73.7% [71.3, 76.1], McNemar p 0.0000 against No retrieval (gained 193, lost 107)  
Merge (k = 32): 72.5% [70.0, 74.9], McNemar p 0.0001 against No retrieval (gained 191, lost 121)

### Table A. Answer quality

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Accuracy | 67.0% [64.4, 69.5] | 65.3% [62.7, 67.8] | 70.4% [67.9, 73.0] | 73.7% [71.5, 76.3] | 72.5% [70.0, 74.9] |
| Answer vs right option, cosine (the supervisor's definition) | 1.000 / 0.883 | 1.000 / 0.878 | 1.000 / 0.897 | 1.000 / 0.906 | 1.000 / 0.902 |
| Answer vs right option, Jaccard | 1.000 / 0.705 | 1.000 / 0.692 | 1.000 / 0.738 | 1.000 / 0.767 | 1.000 / 0.757 |
| Answer vs right option, Jaro-Winkler | 1.000 / 0.857 | 1.000 / 0.852 | 1.000 / 0.875 | 1.000 / 0.886 | 1.000 / 0.881 |
| Explanation vs right option, cosine | 0.671 / 0.669 | 0.671 / 0.668 | 0.685 / 0.680 | 0.684 / 0.680 | 0.686 / 0.681 |
| Explanation vs right option, Jaccard | 0.020 / 0.025 | 0.021 / 0.027 | 0.027 / 0.035 | 0.028 / 0.035 | 0.027 / 0.035 |
| Explanation vs chosen option, cosine | 0.680 / 0.679 | 0.681 / 0.680 | 0.694 / 0.691 | 0.695 / 0.692 | 0.699 / 0.692 |
| Explanation vs chosen option, Jaccard | 0.022 / 0.027 | 0.023 / 0.028 | 0.029 / 0.037 | 0.030 / 0.038 | 0.029 / 0.038 |
| Explanation closest to the right option (selection accuracy) | 40.2% [37.6, 42.9] | 39.2% [36.5, 41.7] | 47.8% [45.0, 50.5] | 48.5% [45.7, 51.1] | 47.3% [44.6, 49.9] |

Paired Wilcoxon tests of Table A (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Accuracy | Standard RAG (k = 1) | No retrieval | 1272 | -0.0165 | -0.07 | 0.2428 | 1.0000 |
| Accuracy | RAG² (k = 32) | No retrieval | 1272 | +0.0346 | +0.15 | 0.0108 | 0.0974 |
| Accuracy | Hybrid (k = 32) | No retrieval | 1272 | +0.0676 | +0.29 | < 0.0001 | < 0.0001 |
| Accuracy | Merge (k = 32) | No retrieval | 1272 | +0.0550 | +0.22 | < 0.0001 | 0.0011 |
| Answer vs right option, cosine (the supervisor's definition) | Standard RAG (k = 1) | No retrieval | 1272 | -0.0056 | -0.05 | 0.3889 | 1.0000 |
| Answer vs right option, cosine (the supervisor's definition) | RAG² (k = 32) | No retrieval | 1272 | +0.0139 | +0.17 | 0.0051 | 0.0558 |
| Answer vs right option, cosine (the supervisor's definition) | Hybrid (k = 32) | No retrieval | 1272 | +0.0223 | +0.26 | < 0.0001 | 0.0001 |
| Answer vs right option, cosine (the supervisor's definition) | Merge (k = 32) | No retrieval | 1272 | +0.0181 | +0.20 | 0.0004 | 0.0048 |
| Answer vs right option, Jaccard | Standard RAG (k = 1) | No retrieval | 1272 | -0.0136 | -0.07 | 0.2449 | 1.0000 |
| Answer vs right option, Jaccard | RAG² (k = 32) | No retrieval | 1272 | +0.0330 | +0.15 | 0.0133 | 0.1067 |
| Answer vs right option, Jaccard | Hybrid (k = 32) | No retrieval | 1272 | +0.0620 | +0.30 | < 0.0001 | < 0.0001 |
| Answer vs right option, Jaccard | Merge (k = 32) | No retrieval | 1272 | +0.0511 | +0.23 | 0.0001 | 0.0017 |
| Answer vs right option, Jaro-Winkler | Standard RAG (k = 1) | No retrieval | 1272 | -0.0057 | -0.04 | 0.4537 | 1.0000 |
| Answer vs right option, Jaro-Winkler | RAG² (k = 32) | No retrieval | 1272 | +0.0177 | +0.15 | 0.0089 | 0.0895 |
| Answer vs right option, Jaro-Winkler | Hybrid (k = 32) | No retrieval | 1272 | +0.0289 | +0.26 | < 0.0001 | 0.0002 |
| Answer vs right option, Jaro-Winkler | Merge (k = 32) | No retrieval | 1272 | +0.0239 | +0.21 | 0.0004 | 0.0046 |
| Explanation vs right option, cosine | Standard RAG (k = 1) | No retrieval | 1272 | -0.0008 | -0.02 | 0.4434 | 1.0000 |
| Explanation vs right option, cosine | RAG² (k = 32) | No retrieval | 1272 | +0.0110 | +0.30 | < 0.0001 | < 0.0001 |
| Explanation vs right option, cosine | Hybrid (k = 32) | No retrieval | 1272 | +0.0112 | +0.32 | < 0.0001 | < 0.0001 |
| Explanation vs right option, cosine | Merge (k = 32) | No retrieval | 1272 | +0.0123 | +0.34 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | Standard RAG (k = 1) | No retrieval | 1272 | +0.0017 | +0.26 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | RAG² (k = 32) | No retrieval | 1272 | +0.0098 | +0.71 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | Hybrid (k = 32) | No retrieval | 1272 | +0.0098 | +0.68 | < 0.0001 | < 0.0001 |
| Explanation vs right option, Jaccard | Merge (k = 32) | No retrieval | 1272 | +0.0099 | +0.71 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, cosine | Standard RAG (k = 1) | No retrieval | 1246 | +0.0008 | +0.03 | 0.3685 | 1.0000 |
| Explanation vs chosen option, cosine | RAG² (k = 32) | No retrieval | 1250 | +0.0118 | +0.29 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, cosine | Hybrid (k = 32) | No retrieval | 1246 | +0.0126 | +0.31 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, cosine | Merge (k = 32) | No retrieval | 1243 | +0.0124 | +0.32 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, Jaccard | Standard RAG (k = 1) | No retrieval | 1246 | +0.0018 | +0.23 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, Jaccard | RAG² (k = 32) | No retrieval | 1250 | +0.0105 | +0.72 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, Jaccard | Hybrid (k = 32) | No retrieval | 1246 | +0.0109 | +0.73 | < 0.0001 | < 0.0001 |
| Explanation vs chosen option, Jaccard | Merge (k = 32) | No retrieval | 1243 | +0.0109 | +0.72 | < 0.0001 | < 0.0001 |
| Explanation closest to the right option (selection accuracy) | Standard RAG (k = 1) | No retrieval | 1272 | -0.0102 | -0.05 | 0.4399 | 1.0000 |
| Explanation closest to the right option (selection accuracy) | RAG² (k = 32) | No retrieval | 1272 | +0.0763 | +0.33 | < 0.0001 | < 0.0001 |
| Explanation closest to the right option (selection accuracy) | Hybrid (k = 32) | No retrieval | 1272 | +0.0833 | +0.37 | < 0.0001 | < 0.0001 |
| Explanation closest to the right option (selection accuracy) | Merge (k = 32) | No retrieval | 1272 | +0.0715 | +0.29 | < 0.0001 | < 0.0001 |

### Table B. Context quality (passages given to the answer)

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Passages per question | - | 1.000 / 1.000 | 32.0 / 31.9 | 32.0 / 31.9 | 32.0 / 31.9 |
| Context relevance: question vs passage, cosine, mean | - | 0.726 / 0.721 | 0.710 / 0.707 | 0.723 / 0.721 | 0.715 / 0.713 |
| Context relevance: question vs passage, cosine, best | - | 0.726 / 0.721 | 0.781 / 0.780 | 0.791 / 0.790 | 0.787 / 0.786 |
| Context relevance: question vs passage, Jaccard, mean | - | 0.061 / 0.064 | 0.042 / 0.043 | 0.044 / 0.045 | 0.043 / 0.044 |
| Context relevance: question vs passage, Jaccard, best | - | 0.061 / 0.064 | 0.088 / 0.090 | 0.090 / 0.093 | 0.090 / 0.093 |
| Grounding: explanation vs passage, cosine, mean | - | 0.744 / 0.741 | 0.763 / 0.760 | 0.778 / 0.775 | 0.770 / 0.768 |
| Grounding: explanation vs passage, cosine, best | - | 0.744 / 0.741 | 0.840 / 0.839 | 0.847 / 0.847 | 0.846 / 0.845 |
| Grounding: explanation vs passage, Jaccard, mean | - | 0.065 / 0.074 | 0.073 / 0.074 | 0.076 / 0.077 | 0.075 / 0.077 |
| Grounding: explanation vs passage, Jaccard, best | - | 0.065 / 0.074 | 0.132 / 0.139 | 0.136 / 0.145 | 0.138 / 0.147 |

Paired Wilcoxon tests of Table B (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Passages per question | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -30.9182 | -1.00 | < 0.0001 | < 0.0001 |
| Passages per question | Hybrid (k = 32) | RAG² (k = 32) | 1272 | -0.0016 | -0.09 | 0.7353 | 0.7541 |
| Passages per question | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0063 | +0.18 | 0.3771 | 0.7541 |
| Context relevance: question vs passage, cosine, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | +0.0135 | +0.33 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0134 | +0.97 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0062 | +0.46 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0589 | -0.93 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0104 | +0.86 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, cosine, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0067 | +0.50 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | +0.0211 | +0.74 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0019 | +0.52 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0010 | +0.21 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0257 | -0.78 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0032 | +0.41 | < 0.0001 | < 0.0001 |
| Context relevance: question vs passage, Jaccard, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0030 | +0.28 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0195 | -0.28 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0147 | +0.68 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0077 | +0.35 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0988 | -0.97 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0080 | +0.31 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, cosine, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0054 | +0.19 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, mean | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | +0.0005 | -0.12 | 0.0001 | 0.0004 |
| Grounding: explanation vs passage, Jaccard, mean | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0035 | +0.33 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, mean | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0034 | +0.30 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, best | Standard RAG (k = 1) | RAG² (k = 32) | 1272 | -0.0649 | -0.92 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, best | Hybrid (k = 32) | RAG² (k = 32) | 1272 | +0.0058 | +0.16 | < 0.0001 | < 0.0001 |
| Grounding: explanation vs passage, Jaccard, best | Merge (k = 32) | RAG² (k = 32) | 1272 | +0.0079 | +0.20 | < 0.0001 | < 0.0001 |

### Table C. Consistency with the no-retrieval answer and cost

| Measure (cell: median / mean) | No retrieval | Standard RAG (k = 1) | RAG² (k = 32) | Hybrid (k = 32) | Merge (k = 32) |
|---|---|---|---|---|---|
| Explanation vs no-retrieval explanation, cosine | - | 0.940 / 0.934 | 0.926 / 0.920 | 0.927 / 0.921 | 0.927 / 0.920 |
| Explanation vs no-retrieval explanation, Jaccard | - | 0.434 / 0.436 | 0.372 / 0.371 | 0.370 / 0.368 | 0.367 / 0.366 |
| Same answer letter as no retrieval | - | 66.5% [63.9, 69.0] | 69.6% [67.1, 71.9] | 69.7% [67.2, 72.2] | 68.1% [65.5, 70.5] |
| Answers fixed by retrieval | - | 11.9% [10.1, 13.8] | 13.4% [11.6, 15.3] | 15.2% [13.3, 17.1] | 15.0% [13.1, 16.9] |
| Answers broken by retrieval | - | 13.5% [11.6, 15.5] | 10.0% [8.3, 11.7] | 8.4% [7.1, 10.1] | 9.5% [7.9, 11.3] |
| Tokens in | 263 / 273 | 459 / 471 | 5,908 / 5,918 | 6,013 / 6,008 | 5,920 / 5,918 |
| Tokens out | 434 / 449 | 403 / 409 | 316 / 331 | 311 / 332 | 314 / 342 |
| Seconds (answer call) | 3.995 / 4.186 | 5.415 / 5.701 | 3.505 / 3.721 | 3.215 / 3.716 | 4.415 / 4.815 |

Paired Wilcoxon tests of Table C (each system against its reference: No retrieval for the answer measures, RAG² (k = 32) for the passage measures); difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.

| Measure | System | Reference | Pairs | Difference | r | p | Holm p |
|---|---|---|---|---|---|---|---|
| Tokens in | Standard RAG (k = 1) | No retrieval | 1272 | +198.5841 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | RAG² (k = 32) | No retrieval | 1272 | +5645.3648 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | Hybrid (k = 32) | No retrieval | 1272 | +5735.5495 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens in | Merge (k = 32) | No retrieval | 1272 | +5645.2728 | +1.00 | < 0.0001 | < 0.0001 |
| Tokens out | Standard RAG (k = 1) | No retrieval | 1272 | -40.2358 | -0.36 | < 0.0001 | < 0.0001 |
| Tokens out | RAG² (k = 32) | No retrieval | 1272 | -118.5338 | -0.83 | < 0.0001 | < 0.0001 |
| Tokens out | Hybrid (k = 32) | No retrieval | 1272 | -116.7752 | -0.84 | < 0.0001 | < 0.0001 |
| Tokens out | Merge (k = 32) | No retrieval | 1272 | -107.0825 | -0.81 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Standard RAG (k = 1) | No retrieval | 1272 | +1.5143 | +0.78 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | RAG² (k = 32) | No retrieval | 1272 | -0.4656 | -0.42 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Hybrid (k = 32) | No retrieval | 1272 | -0.4703 | -0.46 | < 0.0001 | < 0.0001 |
| Seconds (answer call) | Merge (k = 32) | No retrieval | 1272 | +0.6291 | +0.26 | < 0.0001 | < 0.0001 |
