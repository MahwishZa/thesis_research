"""The no-retrieval system: the model answers from its own knowledge."""

import argparse

from src.data.preprocessing import load_questions
from src.models.model import SHORT
from src.names import NO_RETRIEVAL as FOLDER, run_path
from src.runs import PROMPT_NAME, add_run_options, answer_prompt, check_limit, prompt_sha256, read_text_answer, run_folder, run_settings, start_run
from src.utils import get_logger


# No retrieval: every question of one evaluation set asked once of one model with the prompt of the base paper (src/runs.py), the answer
# letter read with the one answer rule, every answer saved as it arrives (a stopped run resumes where it stopped).
#
# Command: python -m src.main no_retrieval --model llama --dry-run   (free; then --allow-paid)
# Results: results/<split>/<model>/no-retrieval/ with predictions.jsonl (every answer) and run.json (settings, progress).
# The run machinery (resume, fingerprint, test lock, experiment record) is in src/runs.py.

NO_RETRIEVAL = "no_retrieval"


def no_retrieval_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main no_retrieval", description="No retrieval: one model answers every "
                                 "question of one set with the base paper's prompt.")
    add_run_options(ap, "validation for every choice (default); train only to check the answer format "
                        "(never to evaluate); test only for configurations frozen in results/protocol.json")
    a = ap.parse_args(argv)
    check_limit(a)
    questions = load_questions(a.data, a.dataset, a.split)
    settings = run_settings(NO_RETRIEVAL, a, PROMPT_NAME, prompt_sha256(), answer="text")
    out_dir = run_folder(a.results, a.split, run_path(SHORT[a.model], FOLDER))
    return start_run(a, get_logger(NO_RETRIEVAL), questions, settings, out_dir, answer_prompt, a.model, read=read_text_answer)
