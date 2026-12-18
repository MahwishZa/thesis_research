"""The Step-Down sub-queries of the proposed RAG: one model rewrites each question into six short searches, each about one clinical clue. They are
the supervisor's idea (Aziz et al. 2026, Section 3.4, after Sakar and Emekci 2025) and are searched next to the model's own reasoning by
`retrieve --method medcpt.stepdownpool --subqueries <this run's predictions.jsonl>`.

The prompt is the supervisor's, word for word (his notebook Hybrid_BGE+MEDCPT.ipynb, function generate_stepdown_queries, prompt name
stepdown_v2_cardio): it shows the question and its options and asks for a JSON list of short queries, "including important option terms when
useful". Differences from his run, all forced by this study's setting: the model is the one that answers (Llama or Mistral, not GPT-4o-mini); his
system line is put at the start of the one user message the client sends; the answer limit is the study's 2,048 tokens, not 180 (the reply is short
anyway); the question and the options are printed as the study prints them ("A. text" lines, as his notebook does).

Command: python -m src.main subqueries --model llama-3.1-8b-instruct --dataset medqa --dry-run   (free; then --allow-paid)
Results: results/retrieval/subqueries/<dataset>/<split>/<model>/ (llama, mistral or gpt) with predictions.jsonl (the reply, and in "pred" the list of sub-queries it was read as when the
run was made, null when the reply held none) and run.json. A stopped run resumes where it stopped. The run machinery is in src/runner.py.
The sub-queries are read from the saved replies again whenever a search is made or checked (`parse_subqueries`, src/retrieval/retriever.py), so a better
reading of the replies (the first one missed Llama's numbered lists and {"query": ...} objects, 190 of 201 replies) needs no new call.
Cost (◻): about 400 tokens in and 120 out per question, so about $0.1 for the 1,272 MedQA validation questions with either model."""
import argparse
import hashlib
import os

from src.data.preprocessing import load_questions
from src.models.model import SHORT
from src.retrieval.retriever import N_SUBQUERIES, parse_subqueries
from src.runner import add_run_options, check_limit, run_folder, run_settings, start_run
from src.utils import get_logger, read_jsonl

SYSTEM = "subqueries"
PROMPT_NAME = "stepdown_v2_cardio"
SYSTEM_LINE = "You generate concise medical retrieval queries for cardiovascular Step-Down RAG."
PROMPT = """Convert the following cardiovascular/medical MCQ into {n} concise retrieval search queries.

Rules:
- Do not answer the question.
- Each query should target one clinical clue: disease, mechanism, diagnosis, treatment, symptoms/signs, investigation, complication, or drug.
- Include important option terms when useful.
- Keep each query short and medically specific.
- Return only a JSON list of strings.

Question:
{question}

Options:
{options}
"""


def stepdown_prompt(q):
    options = "\n".join(f"{letter}. {text}" for letter, text in q["options"].items())
    return SYSTEM_LINE + "\n\n" + PROMPT.format(n=N_SUBQUERIES, question=q["question"].strip(), options=options)


def prompt_sha256():
    return hashlib.sha256((SYSTEM_LINE + PROMPT).encode("utf-8")).hexdigest()


def subqueries_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main subqueries", description="The Step-Down sub-queries: one model rewrites each question "
                                 "into short searches (the supervisor's prompt); they are searched next to the model's reasoning (retrieve --method medcpt.stepdownpool).")
    add_run_options(ap, "validation for every choice (default); train only for a format check; test only for configurations frozen in results/final_protocol.json")
    a = ap.parse_args(argv)
    check_limit(a)
    log, questions = get_logger(SYSTEM), load_questions(a.data, a.dataset, a.split)
    settings = run_settings(SYSTEM, a, PROMPT_NAME, prompt_sha256(), n_subqueries=N_SUBQUERIES)
    out_dir = run_folder(a.results, os.path.join("retrieval", SYSTEM), a.dataset, a.split, SHORT[a.model])      # next to the code that makes them: src/retrieval/
    start_run(a, log, questions, settings, out_dir, stepdown_prompt, a.model, parse=parse_subqueries)
    if not a.dry_run:
        saved = read_jsonl(os.path.join(out_dir, "predictions.jsonl"))
        without = sum(1 for r in saved if not r.get("pred"))
        log.info(f"{len(saved) - without} of {len(saved)} questions got sub-queries; {without} got none (their search uses the reasoning alone)")
    return 0
