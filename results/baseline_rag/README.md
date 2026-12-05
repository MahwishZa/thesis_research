# Baseline RAG results

MedQA validation split (1,272 questions), Llama-3.1-8B-Instruct, prompt `rag_baseline_v1` (the closed-book prompt with the retrieved passages added), the question text as the query, k = 5 passages from the pooled corpus (textbooks, clinical guidelines, a PubMed slice). Every number is copied from the `report.json` of its run folder; the runs are listed in `results/experiments.jsonl`. The test split has not been run for any RAG system. Answers are read with the study's one rule, v2 (see `results/llm_only/README.md`).

Retrieval methods: `bm25` (words), `medcpt` and `bge` (BGE-large; meaning), and fusions of them: `.rank` is reciprocal rank fusion and `.score` is min-max score fusion of each method's top 100 (equal weights, nothing tuned). Best first; always answering the most frequent letter scores 27.7%.

| Run | Accuracy | 95% interval (Wilson) | Readable answers | Cut off at the token limit | Folder |
|---|---|---|---|---|---|
| llama-3.1-8b-instruct__bge-k5 | 67.5% | [64.9, 70.0] | 1,250 / 1,272 | 21 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bge-k5/` |
| llama-3.1-8b-instruct__bm25+medcpt+bge.rank-k5 | 66.4% | [63.8, 69.0] | 1,249 / 1,272 | 23 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+medcpt+bge.rank-k5/` |
| llama-3.1-8b-instruct__bm25+bge.score-k5 | 65.6% | [62.9, 68.1] | 1,251 / 1,272 | 23 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+bge.score-k5/` |
| llama-3.1-8b-instruct__bm25-k5 | 65.4% | [62.7, 68.0] | 1,246 / 1,272 | 26 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25-k5/` |
| llama-3.1-8b-instruct__bm25+medcpt.rank-k5 | 64.3% | [61.6, 66.9] | 1,245 / 1,272 | 27 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+medcpt.rank-k5/` |
| llama-3.1-8b-instruct__medcpt+bge.rank-k5 | 64.3% | [61.6, 66.9] | 1,246 / 1,272 | 23 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__medcpt+bge.rank-k5/` |
| llama-3.1-8b-instruct__medcpt+bge.score-k5 | 64.3% | [61.6, 66.9] | 1,240 / 1,272 | 32 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__medcpt+bge.score-k5/` |
| llama-3.1-8b-instruct__bm25+medcpt+bge.score-k5 | 64.2% | [61.6, 66.8] | 1,250 / 1,272 | 24 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+medcpt+bge.score-k5/` |
| llama-3.1-8b-instruct__bm25+bge.rank-k5 | 63.8% | [61.2, 66.4] | 1,250 / 1,272 | 22 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+bge.rank-k5/` |
| llama-3.1-8b-instruct__medcpt-k5 | 63.0% | [60.3, 65.6] | 1,250 / 1,272 | 23 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__medcpt-k5/` |
| llama-3.1-8b-instruct__bm25+medcpt.score-k5 | 62.4% | [59.7, 65.0] | 1,248 / 1,272 | 23 | `results/baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25+medcpt.score-k5/` |

Paired comparison (`results/comparisons/retrieval_grid_validation.json`; exact McNemar test, Holm over the 9 pairs, each system against MedCPT alone, the base paper's retriever, fixed before the results were seen):

| System (A) minus MedCPT alone (B) | Difference | Only A right | Only B right | p (McNemar) | p (Holm) |
|---|---|---|---|---|---|
| bge minus medcpt | +4.6 points | 188 | 130 | 0.0014 | 0.0122 |
| medcpt+bge.rank minus medcpt | +1.3 points | 175 | 158 | 0.3806 | 1.0000 |
| medcpt+bge.score minus medcpt | +1.3 points | 186 | 169 | 0.3958 | 1.0000 |
| bm25+bge.rank minus medcpt | +0.9 points | 181 | 170 | 0.5936 | 1.0000 |
| bm25+bge.score minus medcpt | +2.6 points | 180 | 147 | 0.0766 | 0.5364 |
| bm25+medcpt.rank minus medcpt | +1.3 points | 169 | 152 | 0.3719 | 1.0000 |
| bm25+medcpt.score minus medcpt | -0.5 points | 166 | 173 | 0.7446 | 1.0000 |
| bm25+medcpt+bge.rank minus medcpt | +3.5 points | 186 | 142 | 0.0175 | 0.1396 |
| bm25+medcpt+bge.score minus medcpt | +1.3 points | 179 | 163 | 0.4173 | 1.0000 |

Only BGE alone is significantly better than MedCPT alone after the Holm correction. BGE alone also has the highest accuracy of the 11 runs; it was not tested against the other systems.
