# Reasoning-Guided Retrieval-Augmented Generation for Medical Question Answering

## Overview

Existing retrieval-augmented generation (RAG) methods usually search a document library with the user's question and pass the retrieved text to a large language model. This is often insufficient for clinical questions, because a patient case describes symptoms and findings but rarely names the disease or treatment that would lead to the right text. The question is then a weak search query, and poorly matched passages can turn correct answers into wrong ones. This research investigates whether searching with the model's own reasoning, combined with balanced search over four medical sources, fusion of two encoders and re-ranking, addresses this limitation without training any model. The proposed system is compared with no retrieval, a standard RAG and a random-passage control on MedQA questions with two language models, and ablation experiments measure what its components contribute.

### Objectives

1. To implement and validate the proposed system using predefined evaluation metrics for retrieval and generation performance.
2. To determine the extent to which the proposed system improves retrieval and generation performance compared with relevant models and existing work.
