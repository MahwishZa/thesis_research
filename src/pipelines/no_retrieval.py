"""No retrieval: every question of one evaluation set asked once of one model with the prompt of the base paper (src/runner.py), the answer
letter read with the one answer rule, every answer saved as it arrives (a stopped run resumes where it stopped).

Command: python -m src.main no_retrieval --model llama-3.1-8b-instruct --split validation --allow-paid   (--dry-run first: free)
Results: results/no_retrieval/<dataset>/<split>/<model>/ (llama, mistral or gpt) with predictions.jsonl (every answer) and run.json (settings, progress).
The run machinery (resume, fingerprint, test lock, experiment record) is in src/runner.py."""
import argparse

from src.data.preprocessing import load_questions
from src.models.model import SHORT
from src.runner import (NO_RETRIEVAL_NAME, add_run_options, check_limit, no_retrieval_prompt, no_retrieval_sha256, run_folder, run_settings,
                        start_run)
from src.utils import get_logger

SYSTEM = "no_retrieval"


def no_retrieval_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main no_retrieval", description="No retrieval: one model answers every "
                                 "question of one set with the base paper's prompt.")
    add_run_options(ap, "validation for every choice (default); train only to check the answer format and to make the filter's training "
                        "data (never to evaluate); test only for configurations frozen in results/final_protocol.json")
    a = ap.parse_args(argv)
    check_limit(a)
    questions = load_questions(a.data, a.dataset, a.split)
    settings = run_settings(SYSTEM, a, NO_RETRIEVAL_NAME, no_retrieval_sha256())
    out_dir = run_folder(a.results, SYSTEM, a.dataset, a.split, SHORT[a.model])
    return start_run(a, get_logger(SYSTEM), questions, settings, out_dir, no_retrieval_prompt, a.model)
