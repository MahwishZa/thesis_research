"""The run machinery every system shares (no_retrieval, standard, proposed and the sub-queries): the one answer rule, the run
fingerprint, the test lock, the experiment record, `run` (which asks every question not yet answered and saves each answer as it arrives, so a
stopped run resumes where it stopped and never asks a saved question again) and `rag_main`, the command line of every retrieval system.

Evaluation protocol (approved by the researcher, 2026-12-03): every choice is made on the validation split; the test split is locked. A test run
needs its exact configuration fingerprint (config_sha256 of its settings, shown by --dry-run) listed in results/protocol.json, and a
completed test run is never run again (a stopped one resumes). Every run, complete or stopped, is appended to results/experiments.jsonl, so every
result can be reported, not only the good ones.

Retrieval is not done here: the passages come from the files made by `python -m src.main retrieve` (read and checked by `load_hits` in
src/retrieval/retriever.py). The prompts are at the top of this file. The systems differ ONLY in how the passages were found (the `--search`); each has
its own command, its own results folder and accepts only its own searches (src/pipelines/)."""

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
from src.models.model import ApiError, MODELS, PRICES, Refused, SHORT, open_paid_client
from src.retrieval.corpus import load_passages
from src.names import PLAIN, RANDOM, full_model, plain_search, recorded_search, run_path
from src.retrieval.retriever import load_hits, parse_method
from src.utils import get_logger, locked, read_json, read_jsonl, repair_jsonl, text_sha256, time_left, write_json


PROTOCOL = "protocol.json"          # results/protocol.json: the written plan of the study and the test lock


# ===== the run loop ==============================

# ---- the two prompts of the study. Their names and hashes are part of every run's fingerprint, so a changed word changes the fingerprint and
# no finished run is mixed up with a run made with other words.
# Without passages: the chain-of-thought prompt of the base paper (RAG², Sohn et al., NAACL 2025, Section 3.3, after Kim et al. 2024) word for word, with the
# question and its options in place of [initial_query]. The paper gives no answer format, so one line is added at the end that asks for a last line
# "Answer: <letter>. <the text of that option>" (the researcher, 2026-12-19). The letter decides the score; the written text is only a check that the letter and
# the words agree.
# With passages (the researcher's design, 2026-12-04; the base paper gives no RAG prompt ◻): the same prompt with one block before "Here is the question:" that
# lists the passages as [1], [2], ... best first. Every retrieval system uses it, so only the passages differ. A question left with no passage (a score
# cut-off removed every one) gets the prompt without passages.
PAPER_PROMPT = ("The following are multiple choice questions about medical knowledge. Solve them in a step-by-step fashion, "
                "starting by summarizing the available information. Output your explanation and single option from the given "
                "options as the final answer. Here is the question: {question}")
DOCUMENTS = "Here are some retrieved documents; they may or may not be relevant:\n{documents}\n\n"
RAG_PROMPT = PAPER_PROMPT.replace("Here is the question:", DOCUMENTS + "Here is the question:")
ANSWER_FORMAT = "\n\nEnd your reply with one last line of the form \"Answer: <letter>. <the text of that option>\"."
PROMPT_NAME, PASSAGES_PROMPT_NAME = "letter_text_v1", "letter_text_rag_v2"          # inside every fingerprint: never renamed


def format_question(q):
    """The question and its options, one option per line: "A. text"."""
    return q["question"] + "\n" + "\n".join(f"{letter}. {text}" for letter, text in q["options"].items())


def answer_prompt(q, passages=None):
    """The prompt for a question, with its passages (texts, best first) when it has any."""
    if not passages:
        return PAPER_PROMPT.format(question=format_question(q)) + ANSWER_FORMAT
    documents = "\n".join(f"[{i}] {text}" for i, text in enumerate(passages, 1))
    return RAG_PROMPT.format(documents=documents, question=format_question(q)) + ANSWER_FORMAT


def prompt_sha256(with_passages=False):
    return hashlib.sha256(((RAG_PROMPT if with_passages else PAPER_PROMPT) + ANSWER_FORMAT).encode("utf-8")).hexdigest()


LINE_END = r"\s*\**\s*[:\uff1a]\s*\**\s*(.*?)\s*$"
ANSWER_TEXT = re.compile(r"(?mi)^[\s*#>_]*(?:final\s+)?answer" + LINE_END)
NOTHING = ("", "none", "n/a", "-")


def clean_line(text):
    """A reply line without its markdown stars, quotes and closing full stop."""
    return re.sub(r"\s+", " ", (text or "").strip().strip("*_`\"'\u201c\u201d").strip()).rstrip(".").strip()


def alnum(text):
    return "".join(c for c in (text or "").lower() if c.isalnum())


def read_text_answer(text, q):
    """The fields of a text reply: the option text written after the letter (`written_option`) and whether it is the text of the chosen option (`letter_text_agree`; None when
    there is no letter or no text). The letter itself is read by the study's rule."""
    answers = [clean_line(m) for m in ANSWER_TEXT.findall(text or "")]
    answers = [x for x in answers if x.lower() not in NOTHING and re.search(r"\w", x)]
    line = answers[-1][:300] if answers else None
    letter = parse_answer(text, list(q["options"]))
    written = "" if not line or re.fullmatch(r"\(?[A-Za-z]\)?", line) else re.sub(r"^\(?[A-Za-z]\)?[.):\-\s]+", "", line).strip()
    return {"written_option": written or None, "letter_text_agree": None if not (letter and written) else alnum(written) == alnum(q["options"][letter])}


ANSWER_LINE = re.compile(r"(?m)^[\s*#>_]*(?i:(?:final\s+)?answer)\s*\**\s*[:\uff1a]\s*\**\s*\(?([A-Z])\b")
ANSWER_PHRASE = re.compile(r"(?i:\banswer\s+is)\s*[:\uff1a]?\s*\**\s*\(?([A-Z])\b")
ANSWER_ANYWHERE = re.compile(r"(?i)\banswer\s*[:\uff1a]\s*\**\s*\(?([A-Z])\b")
STUDY_RULE = "standard"      # the name of the one answer rule (parse_answer) in run.json, report.json and the comparisons


def parse_answer(text, letters):
    """The chosen letter, read with the study's one answer rule: the letter of the LAST "Answer: X" line; when the reply has no such line,
    the letter of the last "the answer is X" phrase; when it has neither, the letter after the last "Answer:" anywhere in the reply (for
    "Final answer: Answer: B"). None (an invalid answer, counted as wrong) when that letter is not an option."""
    for pattern in (ANSWER_LINE, ANSWER_PHRASE, ANSWER_ANYWHERE):
        found = pattern.findall(text or "")
        if found:
            return found[-1] if found[-1] in letters else None
    return None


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
    """Stops a test-split run unless its configuration is frozen in results/protocol.json (test, runs) and it has not been completed."""
    path = os.path.join(results, PROTOCOL)
    if not os.path.isfile(path):
        raise SystemExit("the test split is locked: freeze the final configurations in results/protocol.json first "
                         "(their config_sha256 values come from --dry-run)")
    frozen = {r.get("config_sha256") for r in read_json(path).get("test", {}).get("runs", [])}
    if config_sha256(settings) not in frozen:
        raise SystemExit(f"the test split is locked: config {config_sha256(settings)[:12]}... is not in {path}")
    info = os.path.join(out_dir, "run.json")
    if os.path.isfile(info) and read_json(info).get("status") == "complete":
        raise SystemExit(f"{out_dir}: this test run is complete; a test run is done once")


def freeze(results, settings):
    """Adds a configuration to the test part of results/protocol.json, so that it may be run once on the test split. Each system (the name of its search) has one frozen
    configuration per model: a second one, for example another number of passages, would let the test split choose between them."""
    if settings["split"] != "test":
        raise SystemExit("--freeze is for the test split only")
    path = os.path.join(results, PROTOCOL)
    protocol = read_json(path)
    plan = protocol["test"]
    entry = {**{key: settings[key] for key in ("system", "dataset", "split", "model", "model_settings", "questions_sha256")}, "config_sha256": config_sha256(settings)}
    entry["search"] = "random-passages" if settings.get("control") else plain_search((settings.get("retrieval") or {}).get("method", "no-retrieval"))
    same = [r for r in plan["runs"] if (r["system"], r["model"], r.get("search")) == (entry["system"], entry["model"], entry["search"])]
    if same and same != [entry]:
        raise SystemExit(f"{path} already has another configuration of {entry['search']} with {entry['model']}: only one may see the test split")
    if not same:
        plan["runs"].append(entry)
        write_json(path, protocol)


def record_run(registry, settings, out_dir, status, answered, total):
    """Appends one line for this run to the experiment record (results/experiments.jsonl)."""
    if not registry:
        return
    entry = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "system": settings.get("system"),
             "dataset": settings.get("dataset"), "split": settings.get("split"), "model": settings.get("model"),
             "config_sha256": config_sha256(settings), "folder": out_dir.replace("\\", "/"), "status": status, "answered": answered,
             "of": total, "code_commit": code_commit()}
    os.makedirs(os.path.dirname(os.path.abspath(registry)), exist_ok=True)
    repair_jsonl(registry)          # a half-written last line (a power cut) would otherwise swallow this record
    with open(registry, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def run(questions, ask, out_dir, settings, workers=1, log=None, registry=None, make_prompt=None, extra=None, limit=None, parse=None, read=None):
    """Asks every question not yet answered in out_dir/predictions.jsonl. `ask(text)` returns the reply dict of src.models.model.
    `make_prompt(q)` builds the prompt; `extra(q)` gives fields added to the question's saved record;
    `parse(text, letters)` reads the answer letter (default: the study's rule, parse_answer). `read(text, q)` gives more fields of the reply (written_option, letter_text_agree).
    With `limit`, no more than that many answers are saved in all (a short check of the settings): the run is then "stopped" and the same
    command without `limit` finishes it, asking only the rest. Returns the number of answers now saved. An API error stops the run after
    the answers already on their way are saved; so does Ctrl+C or any other error."""
    log = log or get_logger("run")
    if make_prompt is None:
        raise ValueError("run needs make_prompt: the function that builds each question's prompt")
    with locked(out_dir):               # before the answers are read or repaired: another run may be writing them at this moment
        return ask_missing(questions, ask, out_dir, settings, workers, log, registry, make_prompt, extra, limit, parse, read)


def ask_missing(questions, ask, out_dir, settings, workers, log, registry, make_prompt, extra, limit, parse, read):
    """The work of `run` once the folder is locked."""
    pred_path, info_path = os.path.join(out_dir, "predictions.jsonl"), os.path.join(out_dir, "run.json")
    if os.path.exists(info_path):
        before = read_json(info_path)["settings"]
        changed = [k for k in {**settings, **before} if before.get(k) != settings.get(k)]
        if changed:
            raise SystemExit(f"{out_dir} holds a run with other settings ({', '.join(changed)}): finish it as it was, or delete the folder")
    elif os.path.isfile(pred_path) and os.path.getsize(pred_path):       # run.json is written before the first answer, so this folder lost it: whose answers are these?
        raise SystemExit(f"{pred_path} has answers but {info_path} is missing, so their settings are not known: restore run.json from Git, or move the folder away")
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
            def save(q, reply, seconds):
                fields = read(reply["text"], q) if read else {}
                pred = (parse or parse_answer)(reply["text"], list(q["options"]))
                record = {"id": q["id"], "pred": pred, "valid": pred is not None, "raw_output": reply["text"],
                          "finish_reason": reply.get("finish_reason"), "served_by": reply.get("served_by"),
                          "tokens_in": reply.get("tokens_in"), "tokens_out": reply.get("tokens_out"), "seconds": round(seconds, 2),
                          "model": settings["model"], "time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
                record.update(fields)
                record.update(extra(q) if extra else {})
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                done.add(q["id"])

            def fill():
                while failure is None and len(pending) < max(1, workers):
                    q = next(queue, None)
                    if q is None:
                        return
                    pending[pool.submit(one, q)] = q
            try:
                fill()
                while pending:
                    finished, _ = wait(pending, timeout=1, return_when=FIRST_COMPLETED)       # a wait without a limit cannot be stopped with Ctrl+C on Windows
                    for future in finished:
                        q = pending.pop(future)
                        try:
                            save(q, *future.result())
                        except ApiError as e:
                            failure = failure or e
                            continue
                        if len(done) % 50 == 0 or len(done) == len(questions):
                            log.info(f"{len(done)}/{len(questions)} answered{time_left(len(done) - before, len(todo), time.perf_counter() - started)}")
                    fill()
            except BaseException:                      # Ctrl+C or a fault: the calls already sent are paid for, so their answers are awaited and saved
                if pending:
                    log.warning(f"stopping: waiting for {len(pending)} answers already on their way")
                for future, q in pending.items():
                    with contextlib.suppress(Exception):
                        save(q, *future.result())
                raise
    finally:
        complete = len(done) == len(questions)
        write_json(info_path, {"settings": settings, "status": "complete" if complete else "stopped", "answered": len(done),
                               "of": len(questions), "config_sha256": config_sha256(settings), "code_commit": code_commit(),
                               "answer_rule_at_run": STUDY_RULE if parse is None else "custom"})
        record_run(registry, settings, out_dir, "complete" if complete else "stopped", len(done), len(questions))
    if failure:
        raise SystemExit(f"stopped after {len(done)}/{len(questions)}: {failure}; run the same command again to continue")
    return len(done)


def run_folder(results, split, name):
    """results/<split>/<name>, where <name> starts with the model (src/names.py): MedQA is the only question set, so its name is in the settings of a run, not in its path."""
    return os.path.join(results, split, name)


def design_name(method):
    """The plain name of a search, which also names its folder (src/names.py lists them all)."""
    parse_method(method)                                    # a name that is no search stops here
    return PLAIN[method]


def other_question_hits(questions, hits):
    """{question id: the passage ids found for ANOTHER question} (the random-passage control, the noise control of the RGB benchmark): each question takes the passages of the next
    question, in the order given, whose passages have no chunk in common with its own. The same k, the same kind of passages, none of them about this question."""
    ids = [q["id"] for q in questions if q["id"] in hits]
    out = {}
    for i, own in enumerate(ids):
        for step in range(1, len(ids)):
            other = ids[(i + step) % len(ids)]
            if not set(hits[other]) & set(hits[own]):
                out[own] = hits[other]
                break
        else:
            raise SystemExit(f"{own}: no other question has passages that differ from its own (the control needs at least two questions with different passages)")
    return out


def run_name(model, method, k, min_score=None, control=False):
    """The folder of a run of a retrieval system inside results/<split>, e.g. llama/proposed/32-passages or llama/proposed-cutoff-6/32-passages."""
    return run_path(SHORT[model], RANDOM[0] if control else design_name(method), k, min_score)


def add_run_options(ap, split_help):
    """The options every command that asks a model about a question set has (no retrieval, the sub-queries, the retrieval systems)."""
    ap.add_argument("--model", required=True, type=full_model, choices=sorted(MODELS), metavar="{llama,mistral,gpt}")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"], help=split_help)
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (default 1)")
    ap.add_argument("--limit", type=int, help="ask no more than this many questions in all (a short, cheap check of the settings; the same command "
                    "without it finishes the run); train or validation only")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the fingerprint, the size of the prompts, the estimated cost and the start of the first prompt; no call, no key")
    ap.add_argument("--freeze", action="store_true", help="with --split test --dry-run: write this configuration into results/protocol.json, which allows its one test run")
    ap.add_argument("--full-prompt", action="store_true", help="with --dry-run: print the whole first prompt, every passage in full")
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


TOKENS_PER_WORD, REPLY_TOKENS, COST_MARGIN = 1.4, 400, 1.5       # ◻ for the estimate only: 1.4 is within 1% of the finished runs with 32 passages; their replies had about 380 tokens
SHOWN_CHARACTERS = 160                     # of each line of a prompt in a dry run


def estimated_cost(model, words, questions):
    """(prompt tokens, dollars) expected for a run, from the words of its prompts and the listed prices."""
    tokens, (price_in, price_out) = words * TOKENS_PER_WORD, PRICES[model]
    return tokens, (tokens * price_in + questions * REPLY_TOKENS * price_out) / 1e6


def shortened(prompt):
    """A prompt with each of its lines cut, so that a dry run fits on the screen."""
    return "\n".join(line if len(line) <= SHOWN_CHARACTERS else line[:SHOWN_CHARACTERS] + " ..." for line in prompt.split("\n"))


def start_run(a, log, questions, settings, out_dir, make_prompt, label, extra=None, parse=None, read=None):
    """The end of every command that asks a model: a dry run shows the fingerprint, the size and estimated cost of the prompts and the first one (never of the test
    split) and asks nothing; otherwise the test lock is checked, the paid client opened (it needs --allow-paid and a key) and the run made."""
    if a.dry_run:
        asked = questions[:a.limit]
        tokens, cost = estimated_cost(a.model, sum(len(make_prompt(q).split()) for q in asked), len(asked))
        log.info(f"config_sha256 {config_sha256(settings)} ({a.split} split, {len(asked)} questions, {label}); run folder {out_dir}")
        log.info(f"estimated cost ${cost:.2f}, with a margin of {COST_MARGIN:g} ${cost * COST_MARGIN:.2f} (about {tokens:,.0f} tokens in ◻; prices of 2026-12-04, `models` shows today's)")
        if a.split != "test" and asked:
            prompt = make_prompt(asked[0])
            log.info(f"the first prompt{'' if a.full_prompt else ', its long lines cut (--full-prompt shows all of it)'}, {asked[0]['id']}:\n{prompt if a.full_prompt else shortened(prompt)}")
        if a.freeze:
            freeze(a.results, settings)
            log.info(f"frozen in {os.path.join(a.results, PROTOCOL)}: this configuration may be run once on the test split")
        return 0
    if a.freeze:
        raise SystemExit("--freeze goes with --dry-run and --split test")
    if a.split == "test":
        check_test_lock(a.results, settings, out_dir)
    client = open_paid_client(a.model, a.allow_paid, a.env_file, log)
    run(questions, client.ask, out_dir, settings, workers=a.workers, log=log, registry=os.path.join(a.results, "experiments.jsonl"),
        make_prompt=make_prompt, extra=extra, limit=a.limit, parse=parse, read=read)
    return 0


def rag_main(argv, system, command, description, method_help, default_method, check_method, default_k, allow_min_score=False, allow_control=False):
    """The run command of one retrieval-augmented system: `system` names its results folder and its settings, `check_method(method)` stops the
    command when the method belongs to another system, `default_k` is the k used when
    --k is not given; `allow_min_score` adds the option --min-score (only the proposed RAG has it)."""
    ap = argparse.ArgumentParser(prog=f"python -m src.main {command}", description=description)
    add_run_options(ap, "validation for every choice (default); train only to check the answer format (with --limit and a search made "
                        "with --limit; never to evaluate); test only for configurations frozen in results/protocol.json")
    ap.add_argument("--search", "--method", dest="method", type=recorded_search, default=default_method, metavar="NAME", help=method_help)
    ap.add_argument("--k", type=int, default=default_k, help=f"passages per question (default {default_k})")
    if allow_min_score:
        ap.add_argument("--min-score", type=float, help="keep, of the k best passages, those whose raw cross-encoder score is at least this value (the absolute cut-off: a question whose "
                        "passages are all weak keeps none and is answered as with no retrieval); choose it from the score percentiles that `retrieve` logs; the run folder is named ..._min<value>_k<k>")
    if allow_control:
        ap.add_argument("--control", action="store_true", help="the random-passage control: each question gets the passages found for another question (same k); the run folder is "
                        "named <model>_control_k<k>. It shows whether a gain comes from relevant passages or only from a longer prompt")
    a = ap.parse_args(argv)
    control = getattr(a, "control", False)
    min_score = getattr(a, "min_score", None)
    check_method(a.method)
    if a.k < 1:
        raise SystemExit("--k must be at least 1")
    check_limit(a)
    log = get_logger(command)
    questions = load_questions(a.data, a.dataset, a.split)
    hits, retrieval = load_hits(a.data, a.dataset, a.method, a.split, a.k, a.limit, a.results, model=a.model, min_score=min_score)
    if control:
        hits = other_question_hits(questions, hits)
    texts = load_passages(a.data, {i for ids in hits.values() for i in ids})
    settings = run_settings(system, a, PASSAGES_PROMPT_NAME, prompt_sha256(True), retrieval=retrieval, answer="text",
                            **({"control": "the passages of another question"} if control else {}))
    out_dir = run_folder(a.results, a.split, run_name(a.model, a.method, a.k, min_score, control))
    label = (f"{a.model}, {plain_search(a.method)}, {a.k} passages" + (" of another question (the control)" if control else "")
             + ("" if min_score is None else f", score of at least {min_score:g}"))
    return start_run(a, log, questions, settings, out_dir, lambda q: answer_prompt(q, [texts[i] for i in hits[q["id"]]]), label,
                     extra=lambda q: {"context_ids": hits[q["id"]]}, read=read_text_answer)
