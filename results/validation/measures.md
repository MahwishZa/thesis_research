# llama: measures on medqa validation (1272 questions)

## Does retrieval help or hurt? (A minus B, in points unless stated)

| A vs B | accuracy A / B | difference | Cohen's h | McNemar p | Holm p | fixed / broken | help rate | harm rate |
|---|---|---|---|---|---|---|---|---|
| Standard RAG (k = 32) vs No retrieval | 63.8 / 65.8 | -2.0 | -0.04 | 0.1814 | 0.3627 | 162 / 188 | 37.2% [32.8, 41.9] | 22.5% [19.8, 25.4] |
| Proposed RAG (k = 32) vs No retrieval | 72.4 / 65.8 | +6.6 | +0.14 | 0.0000 | 0.0000 | 189 / 105 | 43.4% [38.9, 48.1] | 12.5% [10.5, 15.0] |
| Proposed RAG with sub-queries (k = 32) vs No retrieval | 70.7 / 65.8 | +4.9 | +0.10 | 0.0001 | 0.0002 | 148 / 86 | 34.0% [29.7, 38.6] | 10.3% [8.4, 12.5] |
| Proposed RAG (k = 32) vs Standard RAG (k = 32) | 72.4 / 63.8 | +8.6 | +0.19 | 0.0000 | 0.0000 | 225 / 115 | 48.8% [44.3, 53.4] | 14.2% [11.9, 16.8] |
| Proposed RAG with sub-queries (k = 32) vs Standard RAG (k = 32) | 70.7 / 63.8 | +6.9 | +0.15 | 0.0000 | 0.0000 | 203 / 115 | 44.0% [39.6, 48.6] | 14.2% [11.9, 16.8] |
| Proposed RAG with sub-queries (k = 32) vs Proposed RAG (k = 32) | 70.7 / 72.4 | -1.7 | -0.04 | 0.1840 | 0.3627 | 114 / 136 | 32.5% [27.8, 37.5] | 14.8% [12.6, 17.2] |

## Is it worth the cost? (every model call is counted: the answer, the closed-book reasoning and the sub-queries)

| System | accuracy | dollars per 1,000 questions | of it, reasoning and sub-query calls | dollars per 1,000 correct answers |
|---|---|---|---|---|
| No retrieval | 65.8% | 0.024 | 0.000 | 0.04 |
| Standard RAG (k = 32) | 63.8% | 0.128 | 0.000 | 0.20 |
| Proposed RAG (k = 32) | 72.4% | 0.144 | 0.024 | 0.20 |
| Proposed RAG with sub-queries (k = 32) | 70.7% | 0.168 | 0.048 | 0.24 |

# mistral: measures on medqa validation (1272 questions)

## Does retrieval help or hurt? (A minus B, in points unless stated)

| A vs B | accuracy A / B | difference | Cohen's h | McNemar p | Holm p | fixed / broken | help rate | harm rate |
|---|---|---|---|---|---|---|---|---|
| Standard RAG (k = 32) vs No retrieval | 81.1 / 82.9 | -1.7 | -0.05 | 0.0945 | 0.1889 | 68 / 90 | 31.2% [25.4, 37.6] | 8.5% [7.0, 10.4] |
| Proposed RAG (k = 32) vs No retrieval | 86.9 / 82.9 | +4.1 | +0.11 | 0.0000 | 0.0001 | 99 / 47 | 45.4% [38.9, 52.0] | 4.5% [3.4, 5.9] |
| Proposed RAG with sub-queries (k = 32) vs No retrieval | 86.0 / 82.9 | +3.1 | +0.09 | 0.0004 | 0.0012 | 82 / 42 | 37.6% [31.5, 44.2] | 4.0% [3.0, 5.3] |
| Proposed RAG (k = 32) vs Standard RAG (k = 32) | 86.9 / 81.1 | +5.8 | +0.16 | 0.0000 | 0.0000 | 116 / 42 | 48.3% [42.1, 54.6] | 4.1% [3.0, 5.5] |
| Proposed RAG with sub-queries (k = 32) vs Standard RAG (k = 32) | 86.0 / 81.1 | +4.9 | +0.13 | 0.0000 | 0.0000 | 110 / 48 | 45.8% [39.6, 52.2] | 4.7% [3.5, 6.1] |
| Proposed RAG with sub-queries (k = 32) vs Proposed RAG (k = 32) | 86.0 / 86.9 | -0.9 | -0.03 | 0.3112 | 0.3112 | 53 / 65 | 31.9% [25.3, 39.4] | 5.9% [4.6, 7.4] |

## Is it worth the cost? (every model call is counted: the answer, the closed-book reasoning and the sub-queries)

| System | accuracy | dollars per 1,000 questions | of it, reasoning and sub-query calls | dollars per 1,000 correct answers |
|---|---|---|---|---|
| No retrieval | 82.9% | 0.096 | 0.000 | 0.12 |
| Standard RAG (k = 32) | 81.1% | 0.423 | 0.000 | 0.52 |
| Proposed RAG (k = 32) | 86.9% | 0.505 | 0.096 | 0.58 |
| Proposed RAG with sub-queries (k = 32) | 86.0% | 0.567 | 0.158 | 0.66 |
