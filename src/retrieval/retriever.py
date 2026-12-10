"""Search over the corpus index with MedCPT, the retriever of the base paper (RAG², Sohn et al., NAACL 2025): the top chunks for a
question, or for the model's own reasoning.

  python -m src.main retrieve --method <method> [--split validation|train|test] [--k 10] [--limit N]
  <method>: medcpt                the question searches the whole index (one pooled search): the standard RAG of experiment 2
            medcpt.rat            the model's closed-book reasoning searches the whole index (with --rationales)
            medcpt.bal            the question searches every source on its own, k hits each, one hit from each source in turn
            medcpt.baseline       the paper's retrieval step (with --rationales): reasoning query, every source searched on its own for
                                  k hits, the pooled candidates re-ranked by the MedCPT cross-encoder against the ORIGINAL question,
                                  the k best kept

  data/processed/retrieval/<method>/<split>.jsonl   per question: id and its hits [{id, score}] best first   (git-ignored; a search made from a
                                                    model's own reasoning is kept per model: <method>/<model>/<split>.jsonl)
  data/processed/retrieval/<method>/<split>.json    what they are made from: the question file, the index files, k, the query rule

A search by reasoning ("medcpt.rat", "medcpt.baseline") searches with the model's closed-book reply instead of the question (the paper's
rationale-guided retrieval: the question is not added, because both together exceed the retriever's length): --rationales gives the
predictions.jsonl of a finished closed-book run of the same questions, each reply is used without its answer line(s) ("Answer: C",
"Final answer ..."), and the saved search records the SHA-256 of that file, so it is stale when the closed-book run changes.
Queries are cut at 512 tokens by the MedCPT query encoder, as in the authors' retriever (retriever/query_encode.py).

Balanced retrieval (Sec. 3.4 of the paper and the authors' retriever README): every source of the index is searched on its own and the
sources contribute equal numbers. Deviation from the authors' code: they group PubMed's 38 embedding files into four searches of k hits
each (about 40 PubMed candidates) to save memory; here every source is one search.

The query is the question text alone (as MedRAG's code does; the options are not searched). Every choice is made on train and
validation; the locked test split is searched whole (no --limit), once, only for the retrieval setup already chosen. Before a search, the
index files are checked against the SHA-256 values of data/processed/index/report.json, so a search always uses the committed index.
MedCPT: the query encoder's [CLS] vector against every chunk vector by inner product, exactly (no approximate index). Ties go to the
lower row, so a search is the same every time."""
import argparse
import hashlib
import json
import os
import re
import glob
import time
from collections import Counter

from src.data.preprocessing import load_questions, question_file
from src.models.embeddings import MedCPT, MedCPTCrossEncoder
from src.retrieval.corpus import load_passages
from src.utils import file_sha256, get_logger, read_json, read_jsonl, repair_jsonl, write_json, write_jsonl

QUERY_ENCODERS = {"medcpt": lambda: MedCPT("query")}
RERANKERS = {"medcpt": MedCPTCrossEncoder}
SPLITS = ("validation", "train", "test")
RATIONALE, BALANCED, BASELINE = "rat", "bal", "baseline"
MODES = (RATIONALE, BALANCED, BASELINE)
FILTERED = "+filter"          # a search whose passages were also judged by the RAG² filter (made by filter-apply, never by retrieve)
ANSWER_LINE = re.compile(r"^\W*(final\s+)?answer\b.*$", re.IGNORECASE | re.MULTILINE)


def is_filtered(name):
    return name.endswith(FILTERED)


def parse_method(name):
    """(components, mode): (["medcpt"], None) for "medcpt", (["medcpt"], "rat") for "medcpt.rat"; a trailing "+filter" (the search after the
    RAG² filter) is read as its base method."""
    name = name[:-len(FILTERED)] if is_filtered(name) else name
    if name == "medcpt":
        return ["medcpt"], None
    base, dot, mode = name.partition(".")
    if base == "medcpt" and dot and mode in MODES:
        return ["medcpt"], mode
    raise SystemExit(f"{name!r} is not a method: use medcpt, medcpt.{RATIONALE} (the model's reasoning as the query), "
                     f"medcpt.{BALANCED} (equal numbers from each source) or medcpt.{BASELINE} (the paper's whole retrieval step)")


def search_files(index_report, method):
    """{file name: SHA-256} of the index files a search uses."""
    parse_method(method)
    return {n: f["sha256"] for n, f in index_report["medcpt"]["files"].items()}


def find_by_hash(sha, results="results"):
    """The predictions.jsonl under results/ with this SHA-256, or None. A search records the closed-book run it was made from by path and by
    hash; the path breaks when a folder is renamed, the hash does not, so a renamed or moved run is still found by its content."""
    if sha:
        for path in sorted(glob.glob(os.path.join(results, "*", "*", "*", "*", "predictions.jsonl"))):
            if file_sha256(path) == sha:
                return path
    return None


def search_folder(data, method, model=None):
    """Where a saved search lives: data/processed/retrieval/<method>, and for a search made from a model's own reasoning (medcpt.rat and
    medcpt.baseline, also after the filter) data/processed/retrieval/<method>/<model>. The base paper lets the SAME model write the reasoning and
    answer, so each model has its own saved search and one never replaces or stands in for another's."""
    folder = os.path.join(data, "processed", "retrieval", method)
    if parse_method(method)[1] in (RATIONALE, BASELINE):
        if not model:
            raise SystemExit(f"{method} is made from one model's own reasoning: say which model (its search is kept in {folder}/<model>)")
        folder = os.path.join(folder, model)
    return folder


def run_model(replies):
    """The model that wrote the replies in `replies` (a closed-book predictions.jsonl): the "model" in the run.json beside it."""
    info = os.path.join(os.path.dirname(replies), "run.json")
    if not os.path.isfile(info):
        raise SystemExit(f"{info} is not there: the replies must come from a finished no_retrieval run, so that the search is kept for the model that wrote them")
    return read_json(info)["settings"]["model"]


def search_problem(method, meta, index_report, question_sha, results="results"):
    """Why a saved search is not current (text), or None: other questions, another index, or other rationales."""
    if meta["question_file_sha256"] != question_sha:
        return "made from other questions"
    try:
        files = search_files(index_report, method)
    except KeyError:
        return "an index it needs is not built"
    if meta["index_files"] != files:
        return "made with another index"
    if parse_method(method)[1] in (RATIONALE, BASELINE):
        source = meta.get("rationales") or {}
        in_place = os.path.isfile(source.get("file", "")) and file_sha256(source["file"]) == source.get("sha256")
        if not in_place and not find_by_hash(source.get("sha256"), results):
            return "made from other rationales (the closed-book run changed or is gone)"
    if is_filtered(method):
        searched = meta.get("source_search") or {}
        if not os.path.isfile(searched.get("file", "")) or file_sha256(searched["file"]) != searched.get("sha256"):
            return "made from a search that changed or is gone"
        weights = (meta.get("filter") or {}).get("weights") or {}
        if not os.path.isfile(weights.get("file", "")) or file_sha256(weights["file"]) != weights.get("sha256"):
            return "made with a filter that changed or is gone"
    return None


def rerank(question, pool_hits, reranker, passages, k, batch_size=32):
    """[(chunk id, cross-encoder score)], the k best of the pool [(id, score)] by the reranker's score; ties keep the pool order."""
    ids = [c for c, _ in pool_hits]
    scores = []
    for i in range(0, len(ids), batch_size):
        scores += reranker.score(question, [passages[c] for c in ids[i:i + batch_size]])
    if len(scores) != len(ids):
        raise SystemExit(f"the re-ranker returned {len(scores)} scores for {len(ids)} passages")
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [(ids[i], scores[i]) for i in order[:k]]


def rerank_all(questions, candidates, reranker, passages, k, batch_size, checkpoint, fingerprint, log):
    """The k best of each question's candidates by `rerank` (against the ORIGINAL question). Every finished question is appended to the file
    `checkpoint` at once, so a run that stops (a crash, Ctrl+C, no memory) goes on from there when the same command is run again; a checkpoint of
    another search (other `fingerprint`) is thrown away, never mixed in."""
    repair_jsonl(checkpoint)
    done = {}
    saved = read_jsonl(checkpoint) if os.path.isfile(checkpoint) else []
    if saved and saved[0].get("fingerprint") == fingerprint:
        done = {r["id"]: [(i, s) for i, s in r["hits"]] for r in saved[1:]}
        if done:
            log.info(f"going on: {len(done)} of {len(questions)} questions were re-ranked before the stop")
    else:
        write_jsonl(checkpoint, [{"fingerprint": fingerprint}])
    hits, started = [], time.perf_counter()
    with open(checkpoint, "a", encoding="utf-8", newline="\n") as f:
        for number, (q, cand) in enumerate(zip(questions, candidates, strict=True), 1):
            if q["id"] in done:
                hits.append(done[q["id"]])
                continue
            hits.append(rerank(q["question"], cand, reranker, passages, k, batch_size))
            f.write(json.dumps({"id": q["id"], "hits": hits[-1]}) + "\n")
            f.flush()
            if number % 100 == 0 or number == len(questions):
                log.info(f"{number}/{len(questions)} questions re-ranked in {time.perf_counter() - started:.0f} s")
    return hits


def rationale_query(text):
    """The model's reply without its answer line(s): what is left is the reasoning, the query of a "rat" search."""
    return ANSWER_LINE.sub("", text or "").strip()


def load_rationales(path, questions):
    """The reasoning of each question (in the order given) from a closed-book run's predictions.jsonl; every question needs one."""
    replies = {r["id"]: r.get("raw_output") for r in read_jsonl(path)}
    queries = [rationale_query(replies.get(q["id"])) for q in questions]
    empty = [q["id"] for q, text in zip(questions, queries, strict=True) if not text]
    if empty:
        raise SystemExit(f"{path} has no reasoning for {len(empty)} questions (e.g. {empty[0]}): it must be a finished run of these questions")
    return queries


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def dense_search(matrix_path, vectors, k, block=100_000, start=0, stop=None, max_queries=1000):
    """(rows, scores): arrays (queries, k) of the k chunks with the largest inner product for each query vector, best first
    (ties: the lower row), among the rows start to stop (default all; the rows returned are numbered in the whole matrix). The
    float16 matrix is read in blocks, so it is never in memory whole, and at most `max_queries` queries are scored together, so the
    memory of a block (queries x block float32 numbers, about 0.4 GB for 1,000) does not grow with the number of questions."""
    import numpy as np
    queries = vectors.shape[0]
    if queries > max_queries:
        parts = [dense_search(matrix_path, vectors[i:i + max_queries], k, block, start, stop, max_queries) for i in range(0, queries, max_queries)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    matrix = np.load(matrix_path, mmap_mode="r")
    best_scores, best_rows = np.full((queries, 0), -np.inf, np.float32), np.zeros((queries, 0), np.int64)
    stop = matrix.shape[0] if stop is None else stop
    for first in range(start, stop, block):
        part = np.asarray(matrix[first:min(first + block, stop)], dtype=np.float32)
        scores = vectors @ part.T
        take = min(k, scores.shape[1])
        rows = np.argpartition(-scores, take - 1, axis=1)[:, :take]
        chosen = np.take_along_axis(scores, rows, 1)
        edge = chosen.min(axis=1, keepdims=True)
        for q in np.nonzero((scores >= edge).sum(axis=1) > (chosen >= edge).sum(axis=1))[0]:     # a tie at the k-th place:
            rows[q] = np.argsort(-scores[q], kind="stable")[:take]                                 # keep the lower rows
        cand_scores = np.concatenate([best_scores, np.take_along_axis(scores, rows, 1)], axis=1)
        cand_rows = np.concatenate([best_rows, rows + first], axis=1)
        order = np.lexsort((cand_rows, -cand_scores), axis=1)[:, :k]
        best_scores, best_rows = np.take_along_axis(cand_scores, order, 1), np.take_along_axis(cand_rows, order, 1)
    del matrix
    return best_rows, best_scores


def interleave(lists, k):
    """The first k hits taking one from each list in turn (list 1 rank 1, list 2 rank 1, ..., list 1 rank 2, ...): equal numbers from
    every list, give or take one."""
    out = []
    for rank in range(max((len(x) for x in lists), default=0)):
        out += [x[rank] for x in lists if rank < len(x)]
    return out[:k]


def encode_queries(texts, encoder, batch_size=32):
    """float32 array (len(texts), dim) of the query vectors; the encoder returns little-endian float16 bytes."""
    import numpy as np
    blocks = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        raw = encoder.encode(batch)
        if len(raw) != len(batch) * encoder.dim * 2:
            raise SystemExit(f"the query encoder returned {len(raw)} bytes for {len(batch)} questions")
        blocks.append(np.frombuffer(raw, dtype="<f2").reshape(len(batch), encoder.dim).astype(np.float32))
    return np.concatenate(blocks) if blocks else np.zeros((0, encoder.dim), np.float32)


def committed_index(data, method):
    """(folder, report section) of an index whose files match the SHA-256 values of data/processed/index/report.json."""
    report_path = os.path.join(data, "processed", "index", "report.json")
    if not os.path.isfile(report_path):
        raise SystemExit(f"{report_path} is not there: run python -m src.main build-index --encoder {method} first")
    report = read_json(report_path)
    if method not in report:
        raise SystemExit(f"{report_path} has no {method} section: run python -m src.main build-index --encoder {method}")
    folder = os.path.join(data, "processed", "index", method)
    for name, entry in report[method]["files"].items():
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or file_sha256(path) != entry["sha256"]:
            raise SystemExit(f"{path} is missing or differs from {report_path}; rebuild it with build-index --encoder {method}")
    return folder, report[method]


def index_report(data):
    path = os.path.join(data, "processed", "index", "report.json")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is not there: run python -m src.main build-index first")
    return read_json(path)


def retrieve_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main retrieve", description="Top chunks per question by MedCPT: the question or the model's "
                                 "reasoning as the query, one pooled search or one search per source (data/processed/retrieval/<method>/<split>.jsonl; a search "
                                 "from a model's reasoning is kept per model: <method>/<model>/<split>.jsonl); free, no model call.")
    ap.add_argument("--method", required=True, help="medcpt (the question, one pooled search), medcpt.rat (the reasoning, with --rationales), "
                    "medcpt.bal (the question, equal numbers from each source) or medcpt.baseline (the paper's retrieval step, with --rationales)")
    ap.add_argument("--split", default="validation", choices=SPLITS, help="validation (default) for every choice; test is searched whole, once, for the frozen retrieval setup")
    ap.add_argument("--k", type=int, default=10, help="chunks kept per question (default 10; for medcpt.bal and medcpt.baseline also the hits taken from each source)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check; the files then say so)")
    ap.add_argument("--batch-size", type=int, default=32, help="questions encoded together")
    ap.add_argument("--rationales", help="for medcpt.rat and medcpt.baseline: the predictions.jsonl of a finished closed-book run whose replies are the queries")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1) or a.batch_size < 1:
        raise SystemExit("--k, --limit and --batch-size must be at least 1")
    if a.split == "test" and a.limit is not None:
        raise SystemExit("--limit is not for the test split: it is searched whole, once")
    if is_filtered(a.method):
        raise SystemExit(f"{a.method} is made by filter-apply from the search of {a.method[:-len(FILTERED)]}, not by retrieve")
    _, mode = parse_method(a.method)
    if (mode in (RATIONALE, BASELINE)) != (a.rationales is not None):
        raise SystemExit(f"--rationales goes with a rationale method (medcpt.{RATIONALE} or medcpt.{BASELINE}), and only with it")
    log = get_logger("retrieve")
    model = run_model(a.rationales) if mode in (RATIONALE, BASELINE) else None            # the model whose reasoning is the query
    questions = load_questions(a.data, "medqa", a.split)[:a.limit]
    question_sha = file_sha256(os.path.join(a.data, "processed", "medqa", f"{a.split}.jsonl"))
    texts, meta = [q["question"] for q in questions], {}
    if mode in (RATIONALE, BASELINE):
        texts = load_rationales(a.rationales, questions)
        meta = {"rationales": {"file": a.rationales, "sha256": file_sha256(a.rationales),
                               "rule": "the closed-book reply without its answer lines"}}
    folder, section = committed_index(a.data, "medcpt")
    ids = read_ids(os.path.join(folder, "ids.txt"))
    matrix = os.path.join(folder, "embeddings.npy")
    encoder = QUERY_ENCODERS["medcpt"]()
    vectors = encode_queries(texts, encoder, a.batch_size)
    meta = {**meta, "query_encoder": encoder.describe()}
    if mode in (BALANCED, BASELINE):
        per_source = {}
        for source, (low, high) in section["row_ranges"].items():           # every source is searched on its own, k hits each
            rows, scores = dense_search(matrix, vectors, a.k, start=low, stop=high)
            per_source[source] = [[(ids[int(r)], float(s)) for r, s in zip(row, score, strict=True)]
                                  for row, score in zip(rows, scores, strict=True)]
        pools = [[per_source[source][i] for source in per_source] for i in range(len(questions))]
        meta["balanced"] = {"sources": list(per_source), "hits_per_source": a.k}
        if mode == BALANCED:
            hits = [interleave(lists, a.k) for lists in pools]
        else:
            reranker = RERANKERS["medcpt"]()
            candidates = [[hit for hits_of_source in lists for hit in hits_of_source] for lists in pools]
            passages = load_passages(a.data, {c for cand in candidates for c, _ in cand})
            checkpoint = os.path.join(search_folder(a.data, a.method, model), f"{a.split}.partial.jsonl")
            fingerprint = hashlib.sha256(json.dumps({"method": a.method, "split": a.split, "k": a.k, "limit": a.limit, "questions": question_sha,
                                                     "queries": file_sha256(a.rationales), "index": section["files"], "encoder": meta["query_encoder"],
                                                     "reranker": reranker.describe()}, sort_keys=True).encode("utf-8")).hexdigest()
            hits = rerank_all(questions, candidates, reranker, passages, a.k, a.batch_size, checkpoint, fingerprint, log)
            meta["rerank"] = {"candidates_per_question": len(candidates[0]) if candidates else 0, "reranker": reranker.describe(),
                              "query": "the original question text", "passage": "the chunk text"}
    else:
        rows, scores = dense_search(matrix, vectors, a.k)
        hits = [[(ids[int(r)], float(s)) for r, s in zip(row, score, strict=True)] for row, score in zip(rows, scores, strict=True)]
    files = {n: f["sha256"] for n, f in section["files"].items()}
    sources = dict(Counter(i.split("-")[0] for h in hits for i, _ in h))      # chunk ids start with their source
    out = search_folder(a.data, a.method, model)
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"),
                [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6)} for i, s in h]} for q, h in zip(questions, hits, strict=True)])
    write_json(os.path.join(out, f"{a.split}.json"),
               {"method": a.method, "split": a.split, "k": a.k, "questions": len(questions), "limit": a.limit,
                "query": "the closed-book reply without its answer lines" if mode in (RATIONALE, BASELINE) else "the question text alone",
                "hits_by_source": sources, "index_files": files, "question_file_sha256": question_sha,
                **({"model": model} if model else {}), **meta})
    if mode == BASELINE and os.path.isfile(checkpoint):
        os.remove(checkpoint)                                                   # the search is saved: the checkpoint is not needed any more
    log.info(f"{a.method}: top {a.k} for {len(questions)} {a.split} questions -> {out}; hits by source {sources}")
    return 0


def load_hits(data, method, split, k, limit=None, results="results", model=None):
    """({question id: first k chunk ids}, retrieval settings) from a retrieve run, which must be current and hold the hits of every
    question that will be asked: all of them, or (with `limit`, a check on the first N questions) at least the first N. `model` names whose
    search to read when the search is made from a model's own reasoning (see search_folder)."""
    folder = search_folder(data, method, model)
    hits_path, meta_path = os.path.join(folder, f"{split}.jsonl"), os.path.join(folder, f"{split}.json")
    if not (os.path.isfile(hits_path) and os.path.isfile(meta_path)):
        raise SystemExit(f"no search results in {folder}: run python -m src.main retrieve --method {method} --split {split} first"
                         + (" with --rationales set to that model's no_retrieval predictions.jsonl" if model else ""))
    meta = read_json(meta_path)
    components, _ = parse_method(method)
    for c in components:
        committed_index(data, c)                       # every index the search used is still the committed one
    if meta["limit"] is not None and (limit is None or meta["limit"] < limit):
        raise SystemExit(f"{meta_path} is a partial search (--limit {meta['limit']}) and does not cover the questions to ask; "
                         f"run retrieve again with --limit {limit} or more" if limit else
                         f"{meta_path} is a partial search (--limit {meta['limit']}); run retrieve again without --limit")
    problem = search_problem(method, meta, index_report(data), file_sha256(question_file(data, "medqa", split)), results)
    if problem:
        raise SystemExit(f"{meta_path} is not current ({problem}); run retrieve again")
    if k > meta["k"]:
        raise SystemExit(f"--k {k} is more than the {meta['k']} hits kept by retrieve; run retrieve with --k {k} or more")
    hits = {r["id"]: [h["id"] for h in r["hits"][:k] if h.get("helpful", not is_filtered(method))] for r in read_jsonl(hits_path)}
    searched = {q["id"] for q in load_questions(data, "medqa", split)[:meta["limit"]]}      # the questions the search was made for
    if set(hits) != searched:
        raise SystemExit(f"{hits_path} does not hold the hits of each of the {len(searched)} questions")
    return hits, {"method": method, "k": k, "hits_sha256": file_sha256(hits_path), "index_files": meta["index_files"]}
