# llama: measures on medqa test (1273 questions)

## Does retrieval help or hurt? (A minus B, in points unless stated)

| A vs B | accuracy A / B | difference | Cohen's h | McNemar p | Holm p | fixed / broken | help rate | harm rate |
|---|---|---|---|---|---|---|---|---|
| Standard RAG (k = 32) vs No retrieval | 64.4 / 63.2 | +1.2 | +0.02 | 0.4662 | 0.4662 | 192 / 177 | 41.0% [36.7, 45.5] | 22.0% [19.3, 25.0] |
| Proposed RAG (k = 32) vs No retrieval | 70.4 / 63.2 | +7.1 | +0.15 | 0.0000 | 0.0000 | 190 / 99 | 40.6% [36.2, 45.1] | 12.3% [10.2, 14.7] |
| Proposed RAG (k = 32) vs Standard RAG (k = 32) | 70.4 / 64.4 | +6.0 | +0.13 | 0.0000 | 0.0001 | 207 / 131 | 45.7% [41.2, 50.3] | 16.0% [13.6, 18.6] |

## Is it worth the cost? (every model call is counted: the answer, the closed-book reasoning and the sub-queries)

| System | accuracy | dollars per 1,000 questions | of it, reasoning and sub-query calls | dollars per 1,000 correct answers |
|---|---|---|---|---|
| No retrieval | 63.2% | 0.025 | 0.000 | 0.04 |
| Standard RAG (k = 32) | 64.4% | 0.128 | 0.000 | 0.20 |
| Proposed RAG (k = 32) | 70.4% | 0.144 | 0.025 | 0.20 |

# mistral: measures on medqa test (1273 questions)

## Does retrieval help or hurt? (A minus B, in points unless stated)

| A vs B | accuracy A / B | difference | Cohen's h | McNemar p | Holm p | fixed / broken | help rate | harm rate |
|---|---|---|---|---|---|---|---|---|
| Standard RAG (k = 16) vs No retrieval | 79.7 / 80.4 | -0.7 | -0.02 | 0.5607 | 0.5607 | 90 / 99 | 36.1% [30.4, 42.3] | 9.7% [8.0, 11.6] |
| Proposed RAG (k = 16) vs No retrieval | 84.5 / 80.4 | +4.1 | +0.11 | 0.0000 | 0.0001 | 105 / 53 | 42.2% [36.2, 48.4] | 5.2% [4.0, 6.7] |
| Proposed RAG (k = 16) vs Standard RAG (k = 16) | 84.5 / 79.7 | +4.8 | +0.13 | 0.0000 | 0.0000 | 124 / 63 | 48.1% [42.0, 54.1] | 6.2% [4.9, 7.9] |

## Is it worth the cost? (every model call is counted: the answer, the closed-book reasoning and the sub-queries)

| System | accuracy | dollars per 1,000 questions | of it, reasoning and sub-query calls | dollars per 1,000 correct answers |
|---|---|---|---|---|
| No retrieval | 80.4% | 0.097 | 0.000 | 0.12 |
| Standard RAG (k = 16) | 79.7% | 0.264 | 0.000 | 0.33 |
| Proposed RAG (k = 16) | 84.5% | 0.355 | 0.097 | 0.42 |
