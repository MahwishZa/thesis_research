"""The standard RAG system (the baseline of the researcher's method): the passages found for a question are put into the prompt
and one model answers. Same questions, answer rule, resume, spending guard and run record as the closed-book system.

Retrieval is not done here: it is read from the files made by `python -m src.main retrieve` (data/processed/retrieval/<method>/
<split>.jsonl), checked first: they must be a full search of this split's current question file with the current committed index.
Only the first k hits of each question are used (the protocol: k = 5, one check of k = 3); a question with fewer hits (BM25 returns only
chunks that share a word with it) is given the ones there are.

Prompt (the researcher's design, 2026-12-04; the base paper gives no RAG prompt for this system ◻): the closed-book prompt of the
base paper word for word, with one block inserted before "Here is the question:" that lists the passages as [1], [2], ... best
first (the chunk text only), then the same last-line "Answer: <letter>" request. The same prompt for every model.

Command: python -m src.main baseline-rag --model llama-3.1-8b-instruct --method medcpt --k 5 --dry-run   (free; then --allow-paid)
Results: results/baseline_rag/medqa/<split>/<model>__<method>-k<k>/ with predictions.jsonl (each answer also names the chunks
it was given: context_ids) and run.json. The validation split (default) is for every choice. The test split is locked as in the
closed-book system: it is searched whole with retrieve --split test, a run needs its config_sha256 (shown by --dry-run, which never
shows test questions) listed in results/final_protocol.json, and a completed test run is never run again."""
import argparse
import hashlib
import json
import os

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.models.model import MODELS, Client
from src.pipelines.llm_only import ANSWER_FORMAT, PAPER_PROMPT, check_test_lock, config_sha256, format_question, run, run_folder
from src.retrieval.corpus import SOURCES, corpus_inputs, read_chunks
from src.retrieval.retriever import committed_index, index_report, parse_method, search_problem
from src.utils import file_sha256, get_logger, load_env, read_jsonl, text_sha256

PROMPT_NAME = "rag_baseline_v1"
DOCUMENTS = "Here are some retrieved documents; they may or may not be relevant:\n{documents}\n\n"
RAG_PROMPT = PAPER_PROMPT.replace("Here is the question:", DOCUMENTS + "Here is the question:")


def baseline_prompt(q, passages):
    """The prompt for a question and its passages (texts, best first)."""
    documents = "\n".join(f"[{i}] {text}" for i, text in enumerate(passages, 1))
    return RAG_PROMPT.format(documents=documents, question=format_question(q)) + ANSWER_FORMAT


def prompt_sha256():
    return hashlib.sha256((RAG_PROMPT + ANSWER_FORMAT).encode("utf-8")).hexdigest()


def load_hits(data, method, split, k):
    """({question id: first k chunk ids}, retrieval settings) from a retrieve run, which must be complete and current."""
    folder = os.path.join(data, "processed", "retrieval", method)
    hits_path, meta_path = os.path.join(folder, f"{split}.jsonl"), os.path.join(folder, f"{split}.json")
    if not (os.path.isfile(hits_path) and os.path.isfile(meta_path)):
        raise SystemExit(f"no search results in {folder}: run python -m src.main retrieve --method {method} --split {split} first")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    components, _ = parse_method(method)
    for c in components:
        committed_index(data, c)                       # every index the search used is still the committed one
    if meta["limit"] is not None:
        raise SystemExit(f"{meta_path} is a partial search (--limit {meta['limit']}); run retrieve again without --limit")
    problem = search_problem(data, method, split, meta, index_report(data), file_sha256(question_file(data, "medqa", split)))
    if problem:
        raise SystemExit(f"{meta_path} is not current ({problem}); run retrieve again")
    if k > meta["k"]:
        raise SystemExit(f"--k {k} is more than the {meta['k']} hits kept by retrieve; run retrieve with --k {k} or more")
    hits = {r["id"]: [h["id"] for h in r["hits"]][:k] for r in read_jsonl(hits_path)}
    questions = {q["id"] for q in load_questions(data, "medqa", split)}
    if set(hits) != questions:
        raise SystemExit(f"{hits_path} does not hold the hits of each of the {len(questions)} questions")
    return hits, {"method": method, "k": k, "hits_sha256": file_sha256(hits_path), "index_files": meta["index_files"]}


def load_passages(data, wanted):
    """{chunk id: text} for the ids wanted, read from the corpus files (checked against the corpus report first)."""
    corpus_inputs(data, SOURCES)
    texts = {chunk["id"]: chunk["text"] for _, chunk in read_chunks(data, SOURCES) if chunk["id"] in wanted}
    missing = wanted - set(texts)
    if missing:
        raise SystemExit(f"{len(missing)} retrieved chunks are not in the corpus files (e.g. {sorted(missing)[0]})")
    return texts


def baseline_rag_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main baseline-rag", description="The standard RAG system: retrieved passages "
                                 "and the question go to one model.")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--method", required=True, help="which search results (made by retrieve) to use: bm25, medcpt, bge or a fusion "
                    "such as medcpt+bge.rank")
    ap.add_argument("--split", default="validation", choices=["validation", "test"],
                    help="validation for every choice (default); test only for configurations frozen in results/final_protocol.json")
    ap.add_argument("--k", type=int, default=5, help="passages per question (default 5)")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--workers", type=int, default=1, help="questions asked at the same time (default 1)")
    ap.add_argument("--limit", type=int, help="validation only: ask no more than this many questions in all (a short, cheap check of the settings; the same command without it finishes the run)")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the settings, the size of the prompts and the first two prompts; no call, no key")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1):
        raise SystemExit("--k and --limit must be at least 1")
    log, split = get_logger("baseline-rag"), a.split
    if a.limit is not None and split == "test":
        raise SystemExit("--limit is for the validation split only: the test split is run whole, once")
    questions = load_questions(a.data, a.dataset, split)
    hits, retrieval = load_hits(a.data, a.method, split, a.k)
    texts = load_passages(a.data, {i for ids in hits.values() for i in ids})
    qpath = question_file(a.data, a.dataset, split)
    settings = {"system": "baseline_rag", "dataset": a.dataset, "split": split, "questions": qpath.replace("\\", "/"),
                "questions_sha256": text_sha256(qpath), "model": a.model, "model_settings": MODELS[a.model], "prompt": PROMPT_NAME,
                "prompt_sha256": prompt_sha256(), "retrieval": retrieval}

    def make_prompt(q):
        return baseline_prompt(q, [texts[i] for i in hits[q["id"]]])

    out_dir = run_folder(a.results, "baseline_rag", a.dataset, split, f"{a.model}__{a.method}-k{a.k}")
    if a.dry_run:
        words = sum(len(make_prompt(q).split()) for q in questions)
        log.info(f"config_sha256 {config_sha256(settings)} ({split} split, {len(questions)} questions, {a.model}, {a.method} k={a.k}); "
                 f"the prompts hold {words:,} words in all (about {words * 1.4:,.0f} tokens in ◻), run folder {out_dir}")
        if split != "test":                          # test questions are never shown before the final run
            for q in questions[:2]:
                log.info(f"--- {q['id']}\n{make_prompt(q)}")
        return 0
    if split == "test":
        check_test_lock(a.results, settings, out_dir)
    if not a.allow_paid:
        raise SystemExit(f"{a.model} costs credit. Nothing was sent. Add --allow-paid only if you mean to pay.")
    unusable = load_env(a.env_file)
    if unusable:
        log.warning(f"{a.env_file}: lines {unusable} are not NAME=value and were skipped")
    client = Client(a.model, log)
    run(questions, client.ask, out_dir, settings, workers=a.workers, log=log, registry=os.path.join(a.results, "experiments.jsonl"),
        make_prompt=make_prompt, extra=lambda q: {"context_ids": hits[q["id"]]}, limit=a.limit)
    return 0
