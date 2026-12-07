"""The closed-book (LLM-only) system: every question of one evaluation set asked once of one model, with the prompt of the base
paper, the answer letter read with one fixed rule, every answer saved as it arrives (a stopped run resumes where it stopped).

Prompt: the chain-of-thought prompt of the base paper (RAG², Sohn et al., NAACL 2025, Section 3.3, after Kim et al. 2024), word for
word, with the question and its options in place of [initial_query]. The paper gives no answer format, so one line is added at
the end that asks for a last line "Answer: <letter>"; it is the only change, and it lets one rule read every answer.

Command: python -m src.main llm-only --model llama-3.1-8b-instruct --split validation --allow-paid
Results: results/llm_only/<dataset>/<split>/<model>/ with predictions.jsonl (every answer) and run.json (settings, progress).

Evaluation protocol (approved by the researcher, 2026-12-03): every choice is made on the validation split; the test split is
locked. A test run needs its exact configuration fingerprint (config_sha256 of its settings, shown by --dry-run) listed in
results/final_protocol.json, and a completed test run is never run again (a stopped one resumes). Every run, complete or stopped,
is appended to results/experiments.jsonl, so every result can be reported, not only the good ones."""
import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.utils import get_logger, load_env, read_json, read_jsonl, repair_jsonl, text_sha256, write_json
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


ANSWER_RULES = {"standard": parse_answer}
STUDY_RULE = "standard"      # the answer rule of the whole study; to change it, add a rule above and change this name, then read every run again


def config_sha256(settings):
    """The fingerprint of a run's configuration (its settings, keys sorted)."""
    return hashlib.sha256(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def code_commit():
    """The Git commit of the code (with "+changes" when files differ from it), or None outside a Git checkout."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=False).stdout.strip()
        return commit + ("+changes" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def check_test_lock(results, settings, out_dir):
    """Stops a test-split run unless its configuration is frozen in results/final_protocol.json and it has not been completed."""
    path = os.path.join(results, "final_protocol.json")
    if not os.path.isfile(path):
        raise SystemExit("the test split is locked: freeze the final configurations in results/final_protocol.json first "
                         "(their config_sha256 values come from --dry-run)")
    frozen = {r.get("config_sha256") for r in read_json(path).get("runs", [])}
    if config_sha256(settings) not in frozen:
        raise SystemExit(f"the test split is locked: config {config_sha256(settings)[:12]}... is not in {path}")
    info = os.path.join(out_dir, "run.json")
    if os.path.isfile(info):
        if read_json(info).get("status") == "complete":
            raise SystemExit(f"{out_dir}: this test run is complete; a test run is done once")


def record_run(registry, settings, out_dir, status, answered, total):
    """Appends one line for this run to the experiment record (results/experiments.jsonl)."""
    if not registry:
        return
    entry = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "system": settings.get("system"),
             "dataset": settings.get("dataset"), "split": settings.get("split"), "model": settings.get("model"),
             "config_sha256": config_sha256(settings), "folder": out_dir.replace("\\", "/"), "status": status, "answered": answered,
             "of": total, "code_commit": code_commit()}
    os.makedirs(os.path.dirname(os.path.abspath(registry)), exist_ok=True)
    with open(registry, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run(questions, ask, out_dir, settings, workers=1, log=None, registry=None, make_prompt=None, extra=None, limit=None, parse=None):
    """Asks every question not yet answered in out_dir/predictions.jsonl. `ask(text)` returns the reply dict of src.models.model.
    `make_prompt(q)` builds the prompt (default: the closed-book prompt); `extra(q)` gives fields added to the question's saved record;
    `parse(text, letters)` reads the answer letter (default: the study's rule, ANSWER_RULES[STUDY_RULE]).
    With `limit`, no more than that many answers are saved in all (a short check of the settings): the run is then "stopped" and the same
    command without `limit` finishes it, asking only the rest. Returns the number of answers now saved. An API error stops the run after
    the answers already on their way are saved."""
    log = log or get_logger("run")
    make_prompt = make_prompt or llm_only_prompt
    pred_path, info_path = os.path.join(out_dir, "predictions.jsonl"), os.path.join(out_dir, "run.json")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(info_path):
        before = read_json(info_path)["settings"]
        changed = [k for k in settings if before.get(k) != settings[k]]
        if changed:
            raise SystemExit(f"{out_dir} holds a run with other settings ({', '.join(changed)}): finish it as it was, or delete the folder")
    cut = repair_jsonl(pred_path)
    if cut:
        log.warning(f"{pred_path}: {cut} bytes of a half-written last line were cut off; that question is asked again")
    done = {r["id"] for r in read_jsonl(pred_path)} if os.path.exists(pred_path) else set()
    todo = [q for q in questions if q["id"] not in done]
    if limit is not None:
        todo = todo[:max(0, limit - len(done))]
    log.info(f"{settings['model']} on {settings['dataset']}: {len(questions)} questions, {len(done)} already answered, {len(todo)} to ask")
    write_json(info_path, {"settings": settings, "status": "running", "answered": len(done), "of": len(questions)})
    failure, pending, queue = None, {}, iter(todo)

    def one(q):
        start = time.time()
        try:
            reply = ask(make_prompt(q))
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
                    pred = (parse or ANSWER_RULES[STUDY_RULE])(reply["text"], list(q["options"]))
                    record = {"id": q["id"], "pred": pred, "valid": pred is not None, "raw_output": reply["text"],
                              "finish_reason": reply.get("finish_reason"), "served_by": reply.get("served_by"),
                              "tokens_in": reply.get("tokens_in"), "tokens_out": reply.get("tokens_out"), "seconds": round(seconds, 2),
                              "model": settings["model"], "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                    record.update(extra(q) if extra else {})
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    done.add(q["id"])
                    if len(done) % 50 == 0 or len(done) == len(questions):
                        log.info(f"{len(done)}/{len(questions)} answered")
                fill()
    finally:
        complete = len(done) == len(questions)
        write_json(info_path, {"settings": settings, "status": "complete" if complete else "stopped", "answered": len(done),
                               "of": len(questions), "config_sha256": config_sha256(settings), "code_commit": code_commit(),
                               "answer_rule_at_run": STUDY_RULE if parse is None else "custom"})
        record_run(registry, settings, out_dir, "complete" if complete else "stopped", len(done), len(questions))
    if failure:
        raise SystemExit(f"stopped after {len(done)}/{len(questions)}: {failure}; run the same command again to continue")
    return len(done)


def run_folder(results, system, dataset, split, model):
    return os.path.join(results, system, dataset, split, model)


def llm_only_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main llm-only", description="The closed-book system: one model answers every "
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
    log = get_logger("llm-only")
    if a.limit is not None and (a.limit < 1 or a.split == "test"):
        raise SystemExit("--limit must be at least 1 and is not for the test split: the test split is run whole, once")
    questions = load_questions(a.data, a.dataset, a.split)
    qpath = question_file(a.data, a.dataset, a.split)
    settings = {"system": "llm_only", "dataset": a.dataset, "split": a.split, "questions": qpath.replace("\\", "/"),
                "questions_sha256": text_sha256(qpath), "model": a.model, "model_settings": MODELS[a.model], "prompt": PROMPT_NAME,
                "prompt_sha256": prompt_sha256()}
    out_dir = run_folder(a.results, "llm_only", a.dataset, a.split, a.model)
    if a.dry_run:
        log.info(f"config_sha256 {config_sha256(settings)} ({a.split} split, {len(questions)} questions, {a.model})")
        if a.split != "test":                       # test questions are never shown before the final run
            for q in questions[:2]:
                log.info(f"--- {q['id']}\n{llm_only_prompt(q)}")
        return 0
    if a.split == "test":
        check_test_lock(a.results, settings, out_dir)
    if not a.allow_paid:
        raise SystemExit(f"{a.model} costs credit. Nothing was sent. Add --allow-paid only if you mean to pay.")
    unusable = load_env(a.env_file)
    if unusable:
        log.warning(f"{a.env_file}: lines {unusable} are not NAME=value and were skipped")
    client = Client(a.model, log)
    run(questions, client.ask, out_dir, settings, workers=a.workers, log=log, registry=os.path.join(a.results, "experiments.jsonl"), limit=a.limit)
    return 0
