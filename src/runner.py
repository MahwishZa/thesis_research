"""The run machinery every system shares (no_retrieval, standard, baseline, proposed and the filter's labelling): the one answer rule, the run
fingerprint, the test lock, the experiment record, `run` (which asks every question not yet answered and saves each answer as it arrives, so a
stopped run resumes where it stopped and never asks a saved question again) and `rag_main`, the command line of every retrieval system.

Evaluation protocol (approved by the researcher, 2026-12-03): every choice is made on the validation split; the test split is locked. A test run
needs its exact configuration fingerprint (config_sha256 of its settings, shown by --dry-run) listed in results/final_protocol.json, and a
completed test run is never run again (a stopped one resumes). Every run, complete or stopped, is appended to results/experiments.jsonl, so every
result can be reported, not only the good ones.

Retrieval is not done here: the passages come from the files made by `python -m src.main retrieve` (read and checked by `load_hits` in
src/retrieval/retriever.py). The prompts are at the top of this file. The systems differ ONLY in how the passages were found (the `--method`); each has its own command, its own results
folder and accepts only its own methods (src/pipelines/standard.py, src/pipelines/baseline.py)."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
import re
import subprocess
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.models.model import MODELS, SHORT, ApiError, Refused, open_paid_client
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import is_filtered, load_hits, parse_method, strip_filter
from src.utils import get_logger, read_json, read_jsonl, repair_jsonl, text_sha256, time_left, write_json


# ---- the two prompts of the study. Their names and hashes are part of every run's fingerprint, so a changed word changes the fingerprint and
# no finished run is mixed up with a run made with other words.
# no_retrieval_prompt: the chain-of-thought prompt of the base paper (RAG², Sohn et al., NAACL 2025, Section 3.3, after Kim et al. 2024) word for
# word, with the question and its options in place of [initial_query]; the paper gives no answer format, so one line is added at the end that asks
# for a last line "Answer: <letter>" (the only change; it lets one rule read every answer).
# passages_prompt (the researcher's design, 2026-12-04; the base paper gives no RAG prompt ◻): the same prompt with one block before "Here is the
# question:" that lists the passages as [1], [2], ... best first. The same template serves the standard RAG, the base-paper RAG² and the proposed
# method, so only the passages differ; its name `rag_baseline_v1` stays because it is inside every fingerprint. A question left with no passage
# (the filter judged every one unhelpful) gets the no-retrieval prompt.
PAPER_PROMPT = ("The following are multiple choice questions about medical knowledge. Solve them in a step-by-step fashion, "
                "starting by summarizing the available information. Output your explanation and single option from the given "
                "options as the final answer. Here is the question: {question}")
ANSWER_FORMAT = "\n\nEnd your reply with one last line of the form \"Answer: <letter>\"."
DOCUMENTS = "Here are some retrieved documents; they may or may not be relevant:\n{documents}\n\n"
RAG_PROMPT = PAPER_PROMPT.replace("Here is the question:", DOCUMENTS + "Here is the question:")
NO_RETRIEVAL_NAME = "rag2_cot_v1"       # the paper's prompt + ANSWER_FORMAT
PASSAGES_NAME = "rag_baseline_v1"       # the passages template + ANSWER_FORMAT


def format_question(q):
    """The question and its options, one option per line: "A. text"."""
    return q["question"] + "\n" + "\n".join(f"{letter}. {text}" for letter, text in q["options"].items())


def no_retrieval_prompt(q):
    return PAPER_PROMPT.format(question=format_question(q)) + ANSWER_FORMAT


def passages_prompt(q, passages):
    """The prompt for a question and its passages (texts, best first); no passage: the no-retrieval prompt."""
    if not passages:
        return no_retrieval_prompt(q)
    documents = "\n".join(f"[{i}] {text}" for i, text in enumerate(passages, 1))
    return RAG_PROMPT.format(documents=documents, question=format_question(q)) + ANSWER_FORMAT


def no_retrieval_sha256():
    return hashlib.sha256((PAPER_PROMPT + ANSWER_FORMAT).encode("utf-8")).hexdigest()


def passages_sha256():
    return hashlib.sha256((RAG_PROMPT + ANSWER_FORMAT).encode("utf-8")).hexdigest()



ANSWER_LINE = re.compile(r"(?m)^[\s*#>_]*(?i:(?:final\s+)?answer)\s*\**\s*[:\uff1a]\s*\**\s*\(?([A-Z])\b")

ANSWER_PHRASE = re.compile(r"(?i:\banswer\s+is)\s*[:\uff1a]?\s*\**\s*\(?([A-Z])\b")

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

def saved_answers(out_dir, questions, settings):
    """(how many of `questions` already have a saved answer in out_dir, why `run` would stop instead of going on or None): what `run` would find,
    looked at without asking anything (for a dry run that shows the real number of calls)."""
    info_path, pred_path = os.path.join(out_dir, "run.json"), os.path.join(out_dir, "predictions.jsonl")
    if not os.path.exists(info_path):
        return 0, None
    before = read_json(info_path)["settings"]
    changed = [k for k in settings if before.get(k) != settings[k]]
    if changed:
        return 0, f"{out_dir} holds a run with other settings ({', '.join(changed)}): the real command would stop"
    done = {r["id"] for r in read_jsonl(pred_path)} if os.path.exists(pred_path) else set()
    return sum(q["id"] in done for q in questions), None


LOCK_FILE, LOCK_SECONDS = ".run.lock", 600     # a run keeps this file fresh with every answer: a second command on the same folder stops (two windows once wrote one folder)


def run(questions, ask, out_dir, settings, workers=1, log=None, registry=None, make_prompt=None, extra=None, limit=None, parse=None):
    """Asks every question not yet answered in out_dir/predictions.jsonl. `ask(text)` returns the reply dict of src.models.model.
    `make_prompt(q)` builds the prompt; `extra(q)` gives fields added to the question's saved record;
    `parse(text, letters)` reads the answer letter (default: the study's rule, ANSWER_RULES[STUDY_RULE]).
    With `limit`, no more than that many answers are saved in all (a short check of the settings): the run is then "stopped" and the same
    command without `limit` finishes it, asking only the rest. Returns the number of answers now saved. An API error stops the run after
    the answers already on their way are saved."""
    log = log or get_logger("run")
    if make_prompt is None:
        raise ValueError("run needs make_prompt: the function that builds each question's prompt")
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
    if not todo and len(done) == len(questions) and os.path.exists(info_path) and read_json(info_path).get("status") == "complete":
        log.info(f"{out_dir}: already complete ({len(done)} answers); nothing is asked, and its run.json and the experiment record are left as they are")
        return len(done)
    if limit is not None:
        todo = todo[:max(0, limit - len(done))]
    lock = os.path.join(out_dir, LOCK_FILE)
    if os.path.exists(lock) and time.time() - os.path.getmtime(lock) < LOCK_SECONDS:
        raise SystemExit(f"{out_dir} is being written by another run (its {LOCK_FILE} was touched less than {LOCK_SECONDS // 60} minutes ago): "
                         f"wait for it, or delete {LOCK_FILE} if that run was killed")
    with open(lock, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"{os.getpid()}\n")
    log.info(f"{settings['model']} on {settings['dataset']}: {len(questions)} questions, {len(done)} already answered, {len(todo)} to ask")
    write_json(info_path, {"settings": settings, "status": "running", "answered": len(done), "of": len(questions)})
    failure, pending, queue = None, {}, iter(todo)
    before, started = len(done), time.perf_counter()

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
                              **{k: reply[k] for k in ("logprob_sum", "logprob_tokens") if k in reply},
                              "model": settings["model"], "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                    record.update(extra(q) if extra else {})
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    f.flush()
                    os.utime(lock)
                    done.add(q["id"])
                    if len(done) % 50 == 0 or len(done) == len(questions):
                        log.info(f"{len(done)}/{len(questions)} answered{time_left(len(done) - before, len(todo), time.perf_counter() - started)}")
                fill()
    finally:
        with contextlib.suppress(OSError):
            os.remove(lock)
        complete = len(done) == len(questions)
        write_json(info_path, {"settings": settings, "status": "complete" if complete else "stopped", "answered": len(done),
                               "of": len(questions), "config_sha256": config_sha256(settings), "code_commit": code_commit(),
                               "answer_rule_at_run": STUDY_RULE if parse is None else "custom"})
        record_run(registry, settings, out_dir, "complete" if complete else "stopped", len(done), len(questions))
    if failure:
        raise SystemExit(f"stopped after {len(done)}/{len(questions)}: {failure}; run the same command again to continue")
    return len(done)

def run_folder(results, system, dataset, split, name):
    return os.path.join(results, system, dataset, split, name)


DESIGNS = {"medcpt": "standard", "medcpt.rat": "rationale", "medcpt.bal": "balanced", "medcpt.baseline": "rag2",
           "medcpt.stepdownpool": "pool", "hybrid.baseline": "hybrid", "hybrid.stepdownpool": "merge"}
WITH_FILTER = {"rag2", "pool", "hybrid", "merge"}         # the designs that include the RAG² filter: "_nofilter" marks the ablation without it


def design_name(method):
    """The one word that names a search in the name of a run folder: standard, rag2, hybrid, merge, pool, rationale or balanced (medcpt, medcpt.baseline,
    hybrid.baseline, hybrid.stepdownpool ...). The filter is part of rag2, pool, hybrid and merge
    (an ablation without it adds "_nofilter"); for the others "_filter" marks the search after the filter. The method itself keeps its name in the run's settings."""
    parse_method(method)                                    # a name that is no method stops here
    word = DESIGNS[strip_filter(method)]
    if word in WITH_FILTER:
        word += "" if is_filtered(method) else "_nofilter"
    elif is_filtered(method):
        word += "_filter"
    return word


def run_name(model, method, k, tau=None):
    """The folder name of a run of a retrieval system: <model>_<design>[_adaptive]_k<k>, e.g. llama_hybrid_k16, mistral_rag2_k4, llama_rag2_adaptive_k10
    (--tau 0.5 is "adaptive", another tau is written after it)."""
    adaptive = "" if tau is None else "_adaptive" + ("" if tau == 0.5 else f"{tau:g}")
    return f"{SHORT[model]}_{design_name(method)}{adaptive}_k{k}"


def add_run_options(ap, split_help):
    """The options every command that asks a model about a question set has (no retrieval, the sub-queries, the retrieval systems)."""
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"], help=split_help)
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (default 1)")
    ap.add_argument("--limit", type=int, help="ask no more than this many questions in all (a short, cheap check of the settings; the same command "
                    "without it finishes the run); train or validation only")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the settings, the size of the prompts and the first two prompts; no call, no key")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")


def check_limit(a):
    if a.limit is not None and (a.limit < 1 or a.split == "test"):
        raise SystemExit("--limit must be at least 1 and is not for the test split: the test split is run whole, once")


def run_settings(system, a, prompt_name, prompt_sha256, **more):
    """The settings of a run, whose fingerprint is its identity: the system, the question file (and its hash), the model, the prompt, and `more`."""
    path = question_file(a.data, a.dataset, a.split)
    return {"system": system, "dataset": a.dataset, "split": a.split, "questions": path.replace("\\", "/"), "questions_sha256": text_sha256(path),
            "model": a.model, "model_settings": MODELS[a.model], "prompt": prompt_name, "prompt_sha256": prompt_sha256, **more}


def start_run(a, log, questions, settings, out_dir, make_prompt, label, extra=None, parse=None):
    """The end of every command that asks a model: a dry run shows the fingerprint, the size of the prompts and the first two (never of the test
    split) and asks nothing; otherwise the test lock is checked, the paid client opened (it needs --allow-paid and a key) and the run made."""
    if a.dry_run:
        asked = questions[:a.limit]
        words = sum(len(make_prompt(q).split()) for q in asked)
        log.info(f"config_sha256 {config_sha256(settings)} ({a.split} split, {len(asked)} questions, {label}); "
                 f"the prompts hold {words:,} words in all (about {words * 1.4:,.0f} tokens in ◻), run folder {out_dir}")
        if a.split != "test":
            for q in asked[:2]:
                log.info(f"--- {q['id']}\n{make_prompt(q)}")
        return 0
    if a.split == "test":
        check_test_lock(a.results, settings, out_dir)
    client = open_paid_client(a.model, a.allow_paid, a.env_file, log)
    run(questions, client.ask, out_dir, settings, workers=a.workers, log=log, registry=os.path.join(a.results, "experiments.jsonl"),
        make_prompt=make_prompt, extra=extra, limit=a.limit, parse=parse)
    return 0


def rag_main(argv, system, command, description, method_help, default_method, check_method, default_k, allow_tau=False):
    """The run command of one retrieval-augmented system: `system` names its results folder and its settings, `check_method(method)` stops the
    command when the method belongs to another system (it is called with `adaptive=True` when --tau is given), `default_k` is the k used when
    --k is not given, `allow_tau` adds the option --tau (only the proposed RAG has it)."""
    ap = argparse.ArgumentParser(prog=f"python -m src.main {command}", description=description)
    add_run_options(ap, "validation for every choice (default); train only to check the answer format (with --limit and a search made "
                        "with --limit; never to evaluate); test only for configurations frozen in results/final_protocol.json")
    ap.add_argument("--method", default=default_method, help=method_help)
    ap.add_argument("--k", type=int, default=default_k, help=f"passages per question (default {default_k})")
    if allow_tau:
        ap.add_argument("--tau", type=float, help="keep, of the k best passages, those whose cross-encoder score rescaled to 0-1 inside the question is at least "
                        "tau (the supervisor's similarity threshold, 0.5): a different number of passages for each question, k is the most (a pooled search "
                        "re-ranked by the cross-encoder only); the run folder is named ..._adaptive_k<k>")
    a = ap.parse_args(argv)
    tau = getattr(a, "tau", None)
    if tau is not None and not 0 < tau <= 1:
        raise SystemExit("--tau must be above 0 and at most 1 (1 keeps only the best passage)")
    if tau is None:
        check_method(a.method)
    else:
        check_method(a.method, adaptive=True)
    if a.k < 1:
        raise SystemExit("--k must be at least 1")
    check_limit(a)
    log = get_logger(command)
    questions = load_questions(a.data, a.dataset, a.split)
    hits, retrieval = load_hits(a.data, a.dataset, a.method, a.split, a.k, a.limit, a.results, model=a.model, tau=tau)
    texts = load_passages(a.data, {i for ids in hits.values() for i in ids})
    settings = run_settings(system, a, PASSAGES_NAME, passages_sha256(), retrieval=retrieval)
    out_dir = run_folder(a.results, system, a.dataset, a.split, run_name(a.model, a.method, a.k, tau))
    return start_run(a, log, questions, settings, out_dir, lambda q: passages_prompt(q, [texts[i] for i in hits[q["id"]]]),
                     f"{a.model}, {a.method} k={a.k}" + ("" if tau is None else f", adaptive (tau {tau:g})"), extra=lambda q: {"context_ids": hits[q["id"]]})
