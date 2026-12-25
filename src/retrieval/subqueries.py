"""The Step-Down sub-queries of the proposed RAG: one model steps the question, or better its own reasoning, down into short searches."""

import argparse
import hashlib
import os

from src.data.preprocessing import load_questions
from src.models.model import SHORT
from src.retrieval.retriever import load_reasoning, N_SUBQUERIES, parse_subqueries, reasoning_of, run_model
from src.names import SUBQUERIES, run_path
from src.runs import add_run_options, check_limit, run_folder, run_settings, start_run
from src.utils import file_sha256, get_logger, read_jsonl


# The Step-Down sub-queries of the proposed RAG: one model rewrites its input into six short searches, each about one clinical clue. Step-Down is the
# supervisor's idea (Aziz et al. 2026, Section 3.4, after Sakar and Emekci 2025), fused with the reasoning of RAG²: `--reasoning <no-retrieval predictions>` (default: the model's saved run) adds the model's own
# closed-book reasoning to the supervisor's prompt, so that the sub-queries step DOWN the reasoning (the clues and hypotheses it uses) into short searches. The reasoning
# is the first query, the sub-queries written from it follow, and `retrieve --search proposed-with-subqueries --model <model> --subqueries <this run's predictions.jsonl>`
# searches them together; the run records the closed-book run it was written from, and `retrieve` refuses sub-queries written from other reasoning. (The supervisor's form,
# sub-queries from the question alone, was removed on 2026-12-20 at her instruction, with its two runs.)
#
# The prompt is the supervisor's (his notebook Hybrid_BGE+MEDCPT.ipynb, function generate_stepdown_queries) with the reasoning added and "cardiovascular" dropped.
# Differences from his run, all forced by this study's setting: the model is the one that answers (Llama or Mistral, not GPT-4o-mini); his
# system line is put at the start of the one user message the client sends; the answer limit is the study's 2,048 tokens, not 180 (the reply is short
# anyway); the question and the options are printed as the study prints them ("A. text" lines, as his notebook does).
#
# Command: python -m src.main subqueries --model llama --dry-run   (free; then --allow-paid)
# Results: results/<split>/<model>/subqueries/ with predictions.jsonl (the reply, and in "pred" the list of sub-queries it was read as when the
# run was made, null when the reply held none) and run.json. A stopped run resumes where it stopped. The run machinery is in src/runs.py.
# The sub-queries are read from the saved replies again whenever a search is made or checked (`parse_subqueries`, src/retrieval/retriever.py), so a better
# reading of the replies (the first one missed Llama's numbered lists and {"query": ...} objects, 190 of 201 replies) needs no new call.
# Cost (◻): about 400 tokens in and 120 out per question, so about $0.1 for the 1,272 MedQA validation questions with either model.

SYSTEM = "subqueries"
REASONING_NAME = "stepdown_rationale_v1"
REASONING_SYSTEM_LINE = "You generate concise medical retrieval queries for Step-Down RAG."
REASONING_PROMPT = """Below are a medical multiple-choice question and the step-by-step reasoning that was written for it. Step the reasoning down into {n} concise retrieval search queries.

Rules:
- Do not answer the question.
- Each query should target one clinical clue or hypothesis that the reasoning uses: disease, mechanism, diagnosis, treatment, symptoms/signs, investigation, complication, or drug.
- Include important option terms when useful.
- Keep each query short and medically specific.
- Return only a JSON list of strings.

Question:
{question}

Options:
{options}

Reasoning:
{reasoning}
"""


def stepdown_prompt(q, reasoning):
    """The prompt for a question: the model's own `reasoning` (a closed-book reply without its answer line) is stepped down into sub-queries."""
    options = "\n".join(f"{letter}. {text}" for letter, text in q["options"].items())
    return REASONING_SYSTEM_LINE + "\n\n" + REASONING_PROMPT.format(n=N_SUBQUERIES, question=q["question"].strip(), options=options, reasoning=reasoning.strip())


def prompt_sha256():
    return hashlib.sha256((REASONING_SYSTEM_LINE + REASONING_PROMPT).encode("utf-8")).hexdigest()


def subqueries_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main subqueries", description="The Step-Down sub-queries: one model steps its own closed-book reasoning down into "
                                 "short searches (the proposed RAG). They are searched next to the reasoning (retrieve --search proposed-with-subqueries).")
    add_run_options(ap, "validation for every choice (default); train only for a format check; test only for configurations frozen in results/protocol.json")
    ap.add_argument("--reasoning", "--rationales", dest="reasoning", help="the predictions.jsonl of a finished no-retrieval run of the same model (default: that model's saved run): its reasoning is added to the prompt, so that the "
                    "sub-queries step the reasoning down")
    a = ap.parse_args(argv)
    check_limit(a)
    a.reasoning = a.reasoning or reasoning_of(a.model, a.split, a.results)
    log, questions = get_logger(SYSTEM), load_questions(a.data, a.dataset, a.split)
    if run_model(a.reasoning, "no_retrieval") != a.model:
        raise SystemExit(f"{a.reasoning} was written by {run_model(a.reasoning, 'no_retrieval')}, not by {a.model}: a model steps down its own reasoning")
    reasoning = dict(zip((q["id"] for q in questions), load_reasoning(a.reasoning, questions), strict=True))
    settings = run_settings(SYSTEM, a, REASONING_NAME, prompt_sha256(), n_subqueries=N_SUBQUERIES, rationales_sha256=file_sha256(a.reasoning))
    out_dir = run_folder(a.results, a.split, run_path(SHORT[a.model], SUBQUERIES))
    start_run(a, log, questions, settings, out_dir, lambda q: stepdown_prompt(q, reasoning[q["id"]]), a.model, parse=parse_subqueries)
    if not a.dry_run:
        saved = read_jsonl(os.path.join(out_dir, "predictions.jsonl"))
        without = sum(1 for r in saved if not r.get("pred"))
        log.info(f"{len(saved) - without} of {len(saved)} questions got sub-queries; {without} got none (their search uses the reasoning alone)")
    return 0
