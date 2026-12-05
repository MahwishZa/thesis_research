"""One look at the whole pipeline: every committed or built file checked against the fingerprint its report holds, and every run.

  python -m src.main status [--quick]

  ok       the file is there and its SHA-256 is the one in the report
  TODO     not built yet, or a run that stopped (the same command resumes it)
  PROBLEM  a file is missing, changed since its report, or made from an older input (stale): the line says what to run
  --quick  does not hash the large index files (2 GB), only checks that they are there

The exit code is 1 when there is a PROBLEM, so it can guard a script. It reads only; it writes nothing and never calls a model."""
import argparse
import glob
import json
import os

from src.data.preprocessing import MEDQA_SPLITS, question_file
from src.retrieval.corpus import SOURCES
from src.retrieval.retriever import search_problem
from src.utils import file_sha256, get_logger

INDEXES = ("medcpt", "bge", "bm25")


def load(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_state(path, expected, hash_it=True):
    """"ok", or why not: "missing", "changed" (other bytes than the report records)."""
    if not os.path.isfile(path):
        return "missing"
    return "ok" if not hash_it or file_sha256(path) == expected else "changed"


def ends_with_newline(path):
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) == b"\n"


def check_pipeline(data="data", results="results", quick=False):
    """[(level, stage, detail)] with level "ok", "TODO" or "PROBLEM"."""
    rows = []

    def add(level, stage, detail):
        rows.append((level, stage, detail))

    medqa = load(os.path.join(data, "processed", "medqa", "report.json"))
    questions = {}
    for split in MEDQA_SPLITS:
        path = question_file(data, "medqa", split)
        if medqa is None:
            questions[split] = None
            add("PROBLEM", f"medqa {split}", "no report; run prepare-medqa")
            continue
        state = file_state(path, medqa["splits"][split]["sha256"])
        questions[split] = file_sha256(path) if state == "ok" else None
        add("ok" if state == "ok" else "PROBLEM", f"medqa {split}",
            f"{medqa['splits'][split]['written']} questions" if state == "ok" else f"{state}; run prepare-medqa")
    corpus = load(os.path.join(data, "processed", "corpus", "report.json")) or {}
    for source in SOURCES:
        if source not in corpus:
            add("TODO", f"corpus {source}", f"not built; run build-corpus --source {source}")
            continue
        state = file_state(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), corpus[source]["sha256"])
        add("ok" if state == "ok" else "PROBLEM", f"corpus {source}", f"{corpus[source]['chunks']:,} chunks" if state == "ok"
            else f"{state}; run build-corpus --source {source}")
    corpus_sha = {s: corpus[s]["sha256"] for s in SOURCES if s in corpus}
    leak = load(os.path.join(data, "processed", "corpus", "leakage.json"))
    if leak is None:
        add("TODO", "leakage check", "not run; run check-leakage")
    else:
        current = leak["corpus"] == corpus_sha and all(leak["question_files"].get(s) == questions[s] for s in MEDQA_SPLITS)
        add("ok" if current else "PROBLEM", "leakage check", "current" if current else "made from other files; run check-leakage")
    index = load(os.path.join(data, "processed", "index", "report.json")) or {}
    for name in INDEXES:
        if name not in index:
            add("TODO", f"index {name}", f"not built; run build-index --encoder {name}")
            continue
        states = [file_state(os.path.join(data, f["file"]), f["sha256"],
                             hash_it=not (quick and f["file"].endswith((".npy", ".bin")))) for f in index[name]["files"].values()]
        bad = [s for s in states if s != "ok"]
        older = {s: i["sha256"] for s, i in index[name]["corpus"].items()} != {s: corpus_sha.get(s) for s in index[name]["corpus"]}
        add("PROBLEM" if bad or older else "ok", f"index {name}",
            f"{index[name]['rows']:,} rows" if not (bad or older) else f"{bad[0] if bad else 'made from an older corpus'}; run build-index --encoder {name} --restart")
    for meta_path in sorted(glob.glob(os.path.join(data, "processed", "retrieval", "*", "*.json"))):
        method, split = os.path.basename(os.path.dirname(meta_path)), os.path.basename(meta_path)[:-5]
        meta = load(meta_path)
        try:
            problem = search_problem(data, method, split, meta, index, questions.get(split))
        except SystemExit:
            problem = "not a method of this code"
        level = "PROBLEM" if problem else "TODO" if meta["limit"] else "ok"
        add(level, f"search {method} {split}",
            f"{problem}; run retrieve --method {method} --split {split}" if problem
            else f"only the first {meta['limit']} questions (--limit); run retrieve without --limit" if meta["limit"]
            else f"top {meta['k']} for {meta['questions']} questions")
    for info_path in sorted(glob.glob(os.path.join(results, "*", "*", "*", "*", "run.json"))):
        info, folder = load(info_path), os.path.dirname(info_path)
        label = "/".join(folder.replace("\\", "/").split("/")[-4:])
        predictions = os.path.join(folder, "predictions.jsonl")
        torn = os.path.isfile(predictions) and os.path.getsize(predictions) > 0 and not ends_with_newline(predictions)
        level = "PROBLEM" if torn else "ok" if info["status"] == "complete" else "TODO"
        add(level, f"run {label}", f"{info['status']}, {info['answered']}/{info['of']} answered"
            + ("; half-written last line: the same command repairs it and resumes" if torn else "; run the same command to resume" if level == "TODO" else ""))
    return rows


def status_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main status", description="Every pipeline file against its report, and every run "
                                 "(read-only; exit code 1 when something is wrong).")
    ap.add_argument("--quick", action="store_true", help="do not hash the large index files")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    log = get_logger("status")
    rows = check_pipeline(a.data, a.results, a.quick)
    for level, stage, detail in rows:
        log.info(f"{level:8s} {stage:34s} {detail}")
    problems = sum(1 for level, _, _ in rows if level == "PROBLEM")
    log.info(f"{len(rows)} checks: {problems} problems, {sum(1 for level, _, _ in rows if level == 'TODO')} to do")
    return 1 if problems else 0
