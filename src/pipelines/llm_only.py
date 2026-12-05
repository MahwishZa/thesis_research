"""The closed-book (LLM-only) system: every question of one evaluation set asked once of one model, with the prompt of the base
paper, the answer letter read with one fixed rule, every answer saved as it arrives (a stopped run resumes where it stopped).

Prompt: the chain-of-thought prompt of the base paper (RAG², Sohn et al., NAACL 2025, Section 3.3, after Kim et al. 2024), word for
word, with the question and its options in place of [initial_query]. The paper gives no answer format, so one line is added at
the end that asks for a last line "Answer: <letter>"; it is the only change, and it lets one rule read every answer.

Command: python -m src.main llm-only --model llama-3.1-8b-instruct --dataset medqa --allow-paid
Results: results/llm_only/<dataset>/<model>/ with predictions.jsonl (every answer) and run.json (settings, progress)."""
import argparse
import datetime
import hashlib
import json
import os
import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.utils import get_logger, load_env, read_jsonl, text_sha256, write_json
from src.models.model import MODELS, ApiError, Client, Refused

PAPER_PROMPT = ("The following are multiple choice questions about medical knowledge. Solve them in a step-by-step fashion, "
                "starting by summarizing the available information. Output your explanation and single option from the given "
                "options as the final answer. Here is the question: {question}")
ANSWER_FORMAT = "\n\nEnd your reply with one last line of the form \"Answer: <letter>\"."
PROMPT_NAME = "rag2_cot_v1"           # the paper's prompt + ANSWER_FORMAT
ANSWER_LINE = re.compile(r"(?m)^[\s*#>_]*(?i:(?:final\s+)?answer)\s*\**\s*[:\uff1a]\s*\**\s*\(?([A-Z])\b")
ANSWER_PHRASE = re.compile(r"(?i:\banswer\s+is)\s*[:\uff1a]?\s*\**\s*\(?([A-Z])\b")


def format_question(q):
    """The question and its options, one option per line: "A. text"."""
    return q["question"] + "\n" + "\n".join(f"{letter}. {text}" for letter, text in q["options"].items())


def llm_only_prompt(q):
    return PAPER_PROMPT.format(question=format_question(q)) + ANSWER_FORMAT


def prompt_sha256():
    return hashlib.sha256((PAPER_PROMPT + ANSWER_FORMAT).encode("utf-8")).hexdigest()


ANSWER_ANYWHERE = re.compile(r"(?i)\banswer\s*[:\uff1a]\s*\**\s*\(?([A-Z])\b")


def parse_answer(text, letters):
    """The chosen letter, read with the study's one answer rule: the letter of the LAST "Answer: X" line; when the reply has no such line,
    the letter of the last "the answer is X" phrase; when it has neither, the letter after the last "Answer:" anywhere in the reply (for
    "Final answer: Answer: B"). None (an invalid answer, counted as wrong) when that letter is not an option."""
    for pattern in (ANSWER_LINE, ANSWER_PHRASE, ANSWER_ANYWHERE):
        found = pattern.findall(text or "")
        if found:
            return found[-1] if found[-1] in letters else None
    return None


def run(questions, ask, out_dir, settings, workers=1, log=None):
    """Asks every question not yet answered in out_dir/predictions.jsonl. `ask(text)` returns the reply dict of src.models.model.
    Returns the number of answers now saved. An API error stops the run after the answers already on their way are saved."""
    log = log or get_logger("run")
    pred_path, info_path = os.path.join(out_dir, "predictions.jsonl"), os.path.join(out_dir, "run.json")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as f:
            before = json.load(f)["settings"]
        changed = [k for k in settings if before.get(k) != settings[k]]
        if changed:
            raise SystemExit(f"{out_dir} holds a run with other settings ({', '.join(changed)}): finish it as it was, or delete the folder")
    done = {r["id"] for r in read_jsonl(pred_path)} if os.path.exists(pred_path) else set()
    todo = [q for q in questions if q["id"] not in done]
    log.info(f"{settings['model']} on {settings['dataset']}: {len(questions)} questions, {len(done)} already answered, {len(todo)} to ask")
    write_json(info_path, {"settings": settings, "status": "running", "answered": len(done), "of": len(questions)})
    failure, pending, queue = None, {}, iter(todo)

    def one(q):
        start = time.time()
        try:
            reply = ask(llm_only_prompt(q))
        except Refused as e:
            reply = {"text": "", "finish_reason": f"refused by host: {str(e)[:200]}"}
        return reply, time.time() - start

    try:
        with open(pred_path, "a", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            def fill():
                while failure is None and len(pending) < max(1, workers):
                    q = next(queue, None)
                    if q is None:
                        return
                    pending[pool.submit(one, q)] = q
            fill()
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    q = pending.pop(future)
                    try:
                        reply, seconds = future.result()
                    except ApiError as e:
                        failure = failure or e
                        continue
                    pred = parse_answer(reply["text"], list(q["options"]))
                    record = {"id": q["id"], "pred": pred, "valid": pred is not None, "raw_output": reply["text"],
                              "finish_reason": reply.get("finish_reason"), "served_by": reply.get("served_by"),
                              "tokens_in": reply.get("tokens_in"), "tokens_out": reply.get("tokens_out"), "seconds": round(seconds, 2),
                              "model": settings["model"], "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    done.add(q["id"])
                    if len(done) % 50 == 0 or len(done) == len(questions):
                        log.info(f"{len(done)}/{len(questions)} answered")
                fill()
    finally:
        complete = len(done) == len(questions)
        write_json(info_path, {"settings": settings, "status": "complete" if complete else "stopped", "answered": len(done),
                               "of": len(questions)})
    if failure:
        raise SystemExit(f"stopped after {len(done)}/{len(questions)}: {failure}; run the same command again to continue")
    return len(done)


def run_folder(results, system, dataset, model):
    return os.path.join(results, system, dataset, model)


def llm_only_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main llm-only", description="The closed-book system: one model answers every "
                                 "question of one set with the base paper's prompt.")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS), help="the evaluated set (default: medqa, its test split)")
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (default 1)")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the first two prompts; no call, no key needed")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")
    a = ap.parse_args(argv)
    log = get_logger("llm-only")
    questions = load_questions(a.data, a.dataset)
    if a.dry_run:
        for q in questions[:2]:
            log.info(f"--- {q['id']}\n{llm_only_prompt(q)}")
        return 0
    if not a.allow_paid:
        raise SystemExit(f"{a.model} costs credit. Nothing was sent. Add --allow-paid only if you mean to pay.")
    unusable = load_env(a.env_file)
    if unusable:
        log.warning(f"{a.env_file}: lines {unusable} are not NAME=value and were skipped")
    qpath = question_file(a.data, a.dataset)
    settings = {"system": "llm_only", "dataset": a.dataset, "questions": qpath.replace("\\", "/"), "questions_sha256": text_sha256(qpath),
                "model": a.model, "model_settings": MODELS[a.model], "prompt": PROMPT_NAME, "prompt_sha256": prompt_sha256()}
    client = Client(a.model, log)
    run(questions, client.ask, run_folder(a.results, "llm_only", a.dataset, a.model), settings, workers=a.workers, log=log)
    return 0
