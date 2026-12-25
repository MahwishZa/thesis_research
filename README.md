# Reasoning-Guided Retrieval-Augmented Generation for Medical Question Answering

## Overview

Existing retrieval-augmented generation (RAG) methods usually retrieve passages with the user's question and give them to a large language model (LLM) before it answers. This is often insufficient for medical questions that describe a patient, because they rarely name the disease, so the question alone may not lead to useful passages. This research investigates whether reasoning-guided RAG, which retrieves passages with the model's own reasoning instead of the question, addresses this limitation. Two experiments on the MedQA benchmark, each with two LLMs, are used: a comparison with no retrieval, a standard RAG and a control with unrelated passages, and an ablation study that measures what the reasoning and the other parts of the system add.

## Contributions

1. **A reasoning-guided RAG system** for medical multiple-choice questions. It combines the model's reasoning with balanced retrieval from four medical sources, two encoders and a re-ranker, without training any component.
2. **A significant improvement in accuracy** over no retrieval and over a standard RAG on the MedQA test questions, with both LLMs.
3. **A measurement of what each part adds.** The reasoning gives a significant gain with both LLMs. Balanced retrieval with re-ranking gives a small gain that is not significant, and the second encoder gives no measurable gain.
4. **A control with unrelated passages**, which shows whether the content of the passages matters or only the added text.

## Repository structure

```text
reasoning-guided-medical-rag/
├── README.md
├── requirements.txt              Python packages
├── data/
│   ├── datasheet.md              library, question splits and preparation steps
│   └── processed/                MedQA questions and reports on the library
├── src/
│   ├── main.py                   starts every command
│   ├── data/                     prepares the MedQA questions
│   ├── models/                   language models and encoders
│   ├── retrieval/                builds the library and retrieves passages
│   ├── pipelines/                no retrieval, standard RAG and reasoning-guided RAG
│   └── evaluation/               scores, statistical tests and comparisons
├── results/
│   ├── results.md                main results in three tables
│   ├── validation/               saved runs on the validation split
│   └── test/                     saved runs on the test split
└── tests/                        checks of the code, the data and the results
```
