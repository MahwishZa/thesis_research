"""E1, no retrieval: every question of one evaluation set asked once of one model with the prompt of the base paper (src/runner.py), the answer
letter read with the one answer rule, every answer saved as it arrives (a stopped run resumes where it stopped).

Command: python -m src.main no_retrieval --model llama-3.1-8b-instruct --split validation --allow-paid   (--dry-run first: free)
Results: results/no_retrieval/<dataset>/<split>/<model>/ with predictions.jsonl (every answer) and run.json (settings, progress).
The run machinery (resume, fingerprint, test lock, experiment record) is in src/runner.py."""
import argparse
import os

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.models.model import MODELS, open_paid_client
from src.runner import (NO_RETRIEVAL_NAME, check_test_lock, config_sha256, no_retrieval_prompt, no_retrieval_sha256, run,
                        run_folder)
from src.utils import get_logger, text_sha256

SYSTEM = "no_retrieval"


def no_retrieval_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main no_retrieval", description="E1, no retrieval: one model answers every "
                                 "question of one set with the base paper's prompt.")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"],
                    help="validation for every choice (default); train only to check the answer format and to make the filter's training "
                         "data (never to evaluate); test only for configurations frozen in results/final_protocol.json")
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (default 1)")
    ap.add_argument("--limit", type=int, help="train or validation only: ask no more than this many questions in all (a short, cheap check; the same command without it finishes the run)")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the first two prompts; no call, no key needed")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")
    a = ap.parse_args(argv)
    log = get_logger(SYSTEM)
    if a.limit is not None and (a.limit < 1 or a.split == "test"):
        raise SystemExit("--limit must be at least 1 and is not for the test split: the test split is run whole, once")
    questions = load_questions(a.data, a.dataset, a.split)
    qpath = question_file(a.data, a.dataset, a.split)
    settings = {"system": SYSTEM, "dataset": a.dataset, "split": a.split, "questions": qpath.replace("\\", "/"),
                "questions_sha256": text_sha256(qpath), "model": a.model, "model_settings": MODELS[a.model], "prompt": NO_RETRIEVAL_NAME,
                "prompt_sha256": no_retrieval_sha256()}
    out_dir = run_folder(a.results, SYSTEM, a.dataset, a.split, a.model)
    if a.dry_run:
        log.info(f"config_sha256 {config_sha256(settings)} ({a.split} split, {len(questions)} questions, {a.model})")
        if a.split != "test":                       # test questions are never shown before the final run
            for q in questions[:2]:
                log.info(f"--- {q['id']}\n{no_retrieval_prompt(q)}")
        return 0
    if a.split == "test":
        check_test_lock(a.results, settings, out_dir)
    client = open_paid_client(a.model, a.allow_paid, a.env_file, log)
    run(questions, client.ask, out_dir, settings, workers=a.workers, log=log, registry=os.path.join(a.results, "experiments.jsonl"), make_prompt=no_retrieval_prompt, limit=a.limit)
    return 0
