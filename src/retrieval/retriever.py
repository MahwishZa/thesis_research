"""Search over the passage library (MedCPT, and BGE-small for the proposed RAG): the best passages for each question.

  python -m src.main retrieve --search <name> [--model llama|mistral] [--split validation|train|test] [--k 32] [--limit N]

  standard                     the question and its options, one search over the whole library: the standard RAG
  reasoning-query              the model's reasoning, one search over the whole library
  proposed                     the reasoning; four sources searched on their own by two encoders whose scores are fused; the candidates re-ranked against the same reasoning
  proposed-without-reasoning   as proposed, but the question and its options search and re-rank instead of the reasoning: shows what the reasoning adds
  proposed-without-fusion      as proposed, with MedCPT alone (the retrieval steps of RAG², Sohn et al., NAACL 2025)
  proposed-with-subqueries     as proposed, with six sub-queries written from the reasoning (--subqueries); a variant that was not adopted
  subqueries-without-fusion    the same sub-queries with MedCPT alone; no reported system uses it

A finished search is not made again (its answers would no longer match the runs made from it); --again makes it anew.
A search made from the reasoning needs --model (whose reasoning) and is kept for each model. The older names inside the saved files (medcpt.opt, hybrid.baseline, ...) are listed in src/names.py.

  data/processed/retrieval/<dataset>/<method folder>/<split>.jsonl   per question: id and its hits [{id, score}] best first   (git-ignored; a search made from a
                                                    model's own reasoning is kept per model: <method>/<model>/<split>.jsonl)
  data/processed/retrieval/<dataset>/<method>/<split>.json    what they are made from: the question file, the index files, k, the query rule

A search by reasoning searches with the model's closed-book reply instead of the question (the paper's
reasoning-guided retrieval: the question is not added, because both together exceed the retriever's length): --model (or --reasoning) gives the
predictions.jsonl of a finished closed-book run of the same questions, each reply is used without its answer line(s) ("Answer: C",
"Final answer ..."), and the saved search records the SHA-256 of that file, so it is stale when the closed-book run changes.
Queries are cut at 512 tokens by the MedCPT query encoder, as in the authors' retriever (retriever/query_encode.py).

Balanced sources (Sec. 3.4 of the RAG² paper and the authors' retriever README): every source of the index is searched on its own and gives
the same number of candidates.

The query of the standard RAG is the question and its options, because the reasoning query was also written with the options in view. Every choice is made on train and
validation; the locked test split is searched whole (no --limit), once, only for the retrieval setup already chosen. Before a search, the
index files are checked against the SHA-256 values of data/processed/index/report.json, so a search always uses the committed index.
MedCPT: the query encoder's [CLS] vector against every chunk vector by inner product, exactly (no approximate index). Ties go to the
lower row, so a search is the same every time."""

import argparse
import glob
import hashlib
import json
import os
import re
import time
from collections import Counter

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.names import RECORDED, full_model, plain_search, recorded_search, NO_RETRIEVAL, run_path
from src.models.model import SHORT
from src.models.embeddings import BGESmall, MedCPT, MedCPTCrossEncoder
from src.retrieval.corpus import load_passages
from src.utils import file_sha256, get_logger, locked, read_json, read_jsonl, repair_jsonl, time_left, write_json, write_jsonl


QUERY_ENCODERS = {"medcpt": lambda: MedCPT("query"), "bge": lambda: BGESmall("query")}
RERANKERS = {"medcpt": MedCPTCrossEncoder}
SPLITS = ("validation", "train", "test")
# the second half of a recorded name (src/names.py): medcpt.<mode> searches with MedCPT alone, hybrid.<mode> with MedCPT and BGE-small fused
STANDARD_QUERY = "opt"           # the question and its options, one search over the whole library
REASONING_QUERY = "rat"          # the model's reasoning, one search over the whole library
FULL_PIPELINE = "baseline"       # the reasoning, each source on its own, re-ranked against the reasoning
WITHOUT_REASONING = "ordinary"   # as FULL_PIPELINE, with the question and its options as the query
WITH_SUBQUERIES = "stepdown"     # as FULL_PIPELINE, with the sub-queries written from the reasoning searched next to it
REASONING = (REASONING_QUERY, FULL_PIPELINE, WITH_SUBQUERIES)            # searches made from a model's own reasoning: one search per model
RERANKED = (FULL_PIPELINE, WITH_SUBQUERIES, WITHOUT_REASONING)           # searches that keep every re-ranked candidate (the hits at each k are chosen from them, see select)
QUESTION_AND_OPTIONS = "question and options"                            # what WITHOUT_REASONING re-ranks against, as its saved search records it
FOLDER_MODES = {STANDARD_QUERY: "options", REASONING_QUERY: "rationale", FULL_PIPELINE: "rag2"}


def method_folder(method):
    """The word of a search in the folder of its saved files: medcpt.opt -> options, medcpt.rat -> rationale, medcpt.baseline -> rag2, "hybrid_" before a search with
    two encoders. The recorded name itself never changes: it is part of every run's fingerprint."""
    head, _, mode = method.partition(".")
    return ("hybrid_" if head == "hybrid" else "") + FOLDER_MODES.get(mode, mode)


METHOD_OF_FOLDER = {method_folder(m): m for m in RECORDED.values()}
ANSWER_LINE = re.compile(r"^\W*(final\s+)?answer\b.*$", re.IGNORECASE | re.MULTILINE)


def parse_method(name):
    """(components, mode) of a recorded name: (["medcpt"], "rat") for "medcpt.rat", (["medcpt", "bge"], "baseline") for "hybrid.baseline"."""
    if name not in METHOD_OF_FOLDER.values():
        raise SystemExit(f"{name!r} is not a search. The searches are: {', '.join(RECORDED)}")
    head, _, mode = name.partition(".")
    return (["medcpt", "bge"] if head == "hybrid" else ["medcpt"]), mode


def search_files(index_report, method):
    """{file name: SHA-256} of the index files a search uses."""
    components, _ = parse_method(method)
    if components == ["medcpt"]:
        return {n: f["sha256"] for n, f in index_report["medcpt"]["files"].items()}
    return {f"{c}/{n}": f["sha256"] for c in components for n, f in index_report[c]["files"].items()}


def find_by_hash(sha, results="results"):
    """The predictions.jsonl under results/ with this SHA-256, or None. A search records the closed-book run (or the sub-queries run) it was made from
    by path and by hash; the path breaks when a folder is renamed or moved, the hash does not, so a renamed or moved run is still found by its content."""
    if sha:
        for path in sorted(glob.glob(os.path.join(results, "**", "predictions.jsonl"), recursive=True)):
            if file_sha256(path) == sha:
                return path
    return None


def search_folder(data, dataset, method, model=None):
    """Where a saved search lives: data/processed/retrieval/<dataset>/<method>, and for a search made from a model's own reasoning data/processed/retrieval/<dataset>/<method>/<model>. The base paper lets the SAME model write the reasoning and
    answer, so each model has its own saved search and one never replaces or stands in for another's."""
    folder = os.path.join(data, "processed", "retrieval", dataset, method_folder(method))
    if parse_method(method)[1] in REASONING:
        if not model:
            raise SystemExit(f"{method} is made from one model's own reasoning: say which model (its search is kept in {folder}/<model>)")
        folder = os.path.join(folder, model)
    return folder


def reasoning_of(model, split, results="results"):
    """The replies of a model's finished no-retrieval run: its reasoning."""
    path = os.path.join(results, split, run_path(SHORT[model], NO_RETRIEVAL), "predictions.jsonl")
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is not there: run python -m src.main no_retrieval --model {SHORT[model]} --split {split} first")
    return path


def run_model(replies, system=None):
    """The model that wrote the replies in `replies` (a closed-book predictions.jsonl): the "model" in the run.json beside it. With `system` the run must be of that system
    (the reasoning must come from a no_retrieval run: the replies of a RAG run were written with passages in the prompt, and the sub-queries from a subqueries run)."""
    info = os.path.join(os.path.dirname(replies), "run.json")
    if not os.path.isfile(info):
        raise SystemExit(f"{info} is not there: the replies must come from a finished no_retrieval run, so that the search is kept for the model that wrote them")
    settings = read_json(info)["settings"]
    if system and settings.get("system") != system:
        raise SystemExit(f"{replies} is from a {settings.get('system')} run, not a {system} run")
    return settings["model"]


def search_problem(method, meta, index_report, question_sha, results="results"):
    """Why a saved search is not current (text), or None: other questions, another index, or other reasoning."""
    if meta["question_file_sha256"] != question_sha:
        return "made from other questions"
    try:
        files = search_files(index_report, method)
    except KeyError:
        return "an index it needs is not built"
    if meta["index_files"] != files:
        return "made with another index"
    if parse_method(method)[1] in REASONING:
        source = meta.get("rationales") or {}
        in_place = os.path.isfile(source.get("file", "")) and file_sha256(source["file"]) == source.get("sha256")
        found_reasoning = source["file"] if in_place else find_by_hash(source.get("sha256"), results)
        if not found_reasoning:
            return "made from other reasoning (the closed-book run changed or is gone)"
    if parse_method(method)[1] == WITH_SUBQUERIES:
        queries = meta.get("subqueries") or {}
        in_place = os.path.isfile(queries.get("file", "")) and file_sha256(queries["file"]) == queries.get("sha256")
        path = queries["file"] if in_place else find_by_hash(queries.get("sha256"), results)
        if not path:
            return "made from other sub-queries (the subqueries run changed or is gone)"
        if "counts" not in queries:
            return "made before the sub-queries were read again at every use (it did not record how many each question had)"
        now = subquery_lists(path)
        if any(len(now.get(i, [])) != n for i, n in queries["counts"].items()):
            return "made with another reading of the sub-queries (the rule that reads the saved replies changed)"
    mode = parse_method(method)[1]
    if mode in RERANKED and (meta.get("rerank") or {}).get("against") not in ((QUESTION_AND_OPTIONS,) if mode == WITHOUT_REASONING else ("rationale", "retrieving query")):
        return "not re-ranked against the text it was searched with"
    return None


def rerank(question, pool_hits, reranker, passages, k, batch_size=32, query_of=None):
    """[(chunk id, cross-encoder score)], the k best of the pool [(id, score)] by the reranker's score (all of them, best first, when k is
    None); ties keep the pool order. Every chunk is scored against `question`, or against its own text `query_of[chunk id]` when that is given (a chunk
    is then judged by the query that found it)."""
    ids = [c for c, _ in pool_hits]
    texts = [(query_of or {}).get(c, question) for c in ids]
    scores = [None] * len(ids)
    for text in dict.fromkeys(texts):                                   # one query at a time, its chunks in batches
        mine = [i for i, t in enumerate(texts) if t == text]
        for j in range(0, len(mine), batch_size):
            batch = mine[j:j + batch_size]
            got = reranker.score(text, [passages[ids[i]] for i in batch])
            if len(got) != len(batch):
                raise SystemExit(f"the re-ranker returned {len(got)} scores for {len(batch)} passages")
            for i, score in zip(batch, got, strict=True):
                scores[i] = score
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [(ids[i], scores[i]) for i in order[:k]]


def rerank_all(questions, candidates, reranker, passages, k, batch_size, checkpoint, fingerprint, log, queries=None, query_of=None):
    """The k best of each question's candidates by `rerank` (against the question's text, or against `queries`, one text per question, e.g. the
    rationales, or, with `query_of`, one {chunk id: text} per question, against the text that found each chunk; all of them, best first, when k is None). Every finished question is appended to the file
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
    hits, started, fresh = [], time.perf_counter(), 0
    todo = sum(1 for q in questions if q["id"] not in done)
    with open(checkpoint, "a", encoding="utf-8", newline="\n") as f:
        for number, (q, cand, text, own) in enumerate(zip(questions, candidates, queries or [q["question"] for q in questions], query_of or [None] * len(questions), strict=True), 1):
            if q["id"] in done:
                hits.append(done[q["id"]])
                continue
            hits.append(rerank(text, cand, reranker, passages, k, batch_size, own))
            f.write(json.dumps({"id": q["id"], "hits": hits[-1]}) + "\n")
            f.flush()
            fresh += 1
            if number % 100 == 0 or number == len(questions):
                seconds = time.perf_counter() - started
                log.info(f"{number}/{len(questions)} questions re-ranked in {seconds:.0f} s{time_left(fresh, todo, seconds)}")
    return hits


def options_query(question):
    """The question and its options, one option per line ("A. text"), as the answer prompt shows them: the query of medcpt.opt."""
    return "\n".join([question["question"], *(f"{letter}. {text}" for letter, text in question["options"].items())])


def reasoning_only(text):
    """The model's reply without its answer line(s): what is left is the reasoning, the query of a "rat" search."""
    return ANSWER_LINE.sub("", text or "").strip()


def load_reasoning(path, questions):
    """The reasoning of each question (in the order given) from a closed-book run's predictions.jsonl; every question needs a reply. A reply that holds no reasoning (only an
    answer line, or a refusal) is replaced by the question and its options, the query of the standard RAG (rule fixed on 2026-12-24, before the test split was run; no
    validation reply needed it)."""
    replies = {r["id"]: r.get("raw_output") for r in read_jsonl(path)}
    missing = [q["id"] for q in questions if q["id"] not in replies]
    if missing:
        raise SystemExit(f"{path} has no reply for {len(missing)} questions (e.g. {missing[0]}): it must be a finished run of these questions")
    return [reasoning_only(replies[q["id"]]) or options_query(q) for q in questions]


N_SUBQUERIES = 6                    # the supervisor's hybrid configuration (his Table 5)
LISTED = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022])\s+(.*\S)\s*$")                             # a numbered or bulleted line
LABEL_ONLY = re.compile(r"^\*\*[^*]+\*\*\s*[:\-\u2013]?\s*$")                                  # a line that holds only a **label**
QUOTED = re.compile(r'"([^"\n]{3,})"|\u201c([^\u201d\n]{3,})\u201d')                   # a text in quotation marks


def clean_queries(items):
    """The strings of `items` stripped, empty ones and repeats (ignoring case) left out, at most N_SUBQUERIES."""
    out, seen = [], set()
    for item in items:
        text = " ".join(str(item).split())
        if text and text.lower() not in seen:
            seen.add(text.lower())
            out.append(text)
    return out[:N_SUBQUERIES]


def parse_subqueries(text, letters=None):          # `letters` is unused: the runner calls every answer rule as parse(text, letters)
    """The sub-queries in a model's reply, or None when it holds none. First the JSON list the prompt asks for: the first "[" of the reply starts
    it (a code fence or a sentence before it does not matter, nor what follows it); its items are strings, or objects whose first string is the
    query (Llama writes {"query": "..."}). When the reply holds no usable JSON list, a numbered or bulleted list of at least two lines is read:
    the text in quotation marks of each line, else the line without its number and its **label**:, or, when the line holds only the label, the next line (without backticks). At most N_SUBQUERIES, repeats left out."""
    text = text or ""
    queries = []
    start = text.find("[")
    if start >= 0:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[start:])
        except ValueError:
            value = None
        if isinstance(value, list):
            queries = clean_queries(next((v for v in item.values() if isinstance(v, str)), "") if isinstance(item, dict) else item
                                    for item in value if isinstance(item, (str, dict)))
    if not queries:
        lines, rows = [], text.splitlines()
        for i, row in enumerate(rows):
            listed = LISTED.match(row)
            if not listed:
                continue
            rest = listed.group(1)
            if LABEL_ONLY.match(rest):                  # "1. **Disease**" with the query on the next line, often in backticks
                following = next((r.strip() for r in rows[i + 1:] if r.strip()), "")
                lines.append("" if LISTED.match(following) else following.strip("` "))
                continue
            quoted = QUOTED.search(rest)
            lines.append(next(g for g in quoted.groups() if g) if quoted else re.sub(r"^\*\*[^*]+\*\*\s*[:\-\u2013]?\s*", "", rest).strip(" *_`\"'"))
        queries = clean_queries(lines) if sum(1 for t in lines if t) >= 2 else []
    return queries or None


def subquery_lists(path):
    """{question id: its sub-queries} from a `subqueries` run's predictions.jsonl, reading each saved reply again with the present rule
    (`parse_subqueries`), as `evaluate` reads each answer again: a better rule gives a finished run its sub-queries without a new call. A record
    without its reply keeps the list it saved."""
    return {r["id"]: (parse_subqueries(r["raw_output"]) if "raw_output" in r else r.get("pred")) or [] for r in read_jsonl(path)}


def load_subqueries(path, questions):
    """The sub-queries of each question (in the order given; a list, empty when the reply gave none) from a finished `subqueries` run; every
    question needs a record."""
    saved = subquery_lists(path)
    missing = [q["id"] for q in questions if q["id"] not in saved]
    if missing:
        raise SystemExit(f"{path} has no record for {len(missing)} questions (e.g. {missing[0]}): it must be a finished subqueries run of these questions")
    return [[str(t) for t in saved[q["id"]]] for q in questions]


def subqueries_settings(path):
    """The settings of the subqueries run that wrote `path` (its predictions.jsonl): among them `rationales_sha256`, the closed-book run its sub-queries were written from."""
    info = os.path.join(os.path.dirname(path), "run.json")
    return read_json(info)["settings"] if os.path.isfile(info) else {}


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


FUSION_ALPHA = 0.4      # the weight of the general branch (BGE) in the fused score; the medical branch (MedCPT) gets 0.6 (Aziz et al. 2026, Eq. 2)


def minmax(hits):
    """{chunk id: its score rescaled to 0-1 (the best of the list 1, the worst 0)} for a list of (id, score); a list whose scores are all equal gives each 1."""
    low, high = min(s for _, s in hits), max(s for _, s in hits)
    return {i: 1.0 if high == low else (s - low) / (high - low) for i, s in hits}


def score_percentiles(scores, points=(0, 10, 25, 50, 75, 90, 100)):
    """{percent: score} of the cross-encoder scores of the kept passages, by linear interpolation; {} for no scores. The numbers to choose a `proposed --min-score` from
    (try a few values on validation and read the accuracy)."""
    ordered = sorted(scores)
    if not ordered:
        return {}
    out = {}
    for point in points:
        position = point / 100 * (len(ordered) - 1)
        low, high = int(position), min(int(position) + 1, len(ordered) - 1)
        out[str(point)] = round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 4)
    return out


def above_score(hits, min_score):
    """The hits (one question's, in their order) whose cross-encoder score is at least `min_score`: an absolute cut-off on the raw score, so that a question whose passages are
    all weak keeps none (the model then answers as with no retrieval). The best hit is not kept by force and the scores are not rescaled inside the question."""
    return [h for h in hits if h["score"] >= min_score]


def fuse(medical, general, k, alpha=FUSION_ALPHA):
    """[(chunk id, fused score)], the k best of two ranked lists [(id, score)] of ONE source: each list rescaled to 0-1 (`minmax`), then
    alpha * general + (1 - alpha) * medical, a chunk only one list found scoring 0 in the other (the paper's Eq. 1 and 2). Best first; equal scores
    keep the medical list's order, then the general list's."""
    med, gen = minmax(medical) if medical else {}, minmax(general) if general else {}
    order = {}
    for i, _ in [*medical, *general]:
        order.setdefault(i, len(order))
    fused = {i: alpha * gen.get(i, 0.0) + (1 - alpha) * med.get(i, 0.0) for i in order}
    return [(i, fused[i]) for i in sorted(order, key=lambda i: (-fused[i], order[i]))[:k]]


def take_in_turn(lists, k):
    """([(chunk id, score)], [index of the list that gave each chunk]): the first k distinct chunks of several ranked lists [(id, score)] (one source's hits for
    the reasoning, then for each sub-query) taken in turn: the best hit of every list, then the second of every list, and so on, until k chunks are
    collected. A chunk is credited to the first list that offers it. The pool of a source is so k chunks, as in every other design: the sub-queries change which
    chunks fill it, never how many there are, and the position of a chunk in the result is its rank."""
    out, giver, seen = [], [], set()
    for rank in range(max((len(x) for x in lists), default=0)):
        for n, hits in enumerate(lists):
            if len(out) < k and rank < len(hits) and hits[rank][0] not in seen:
                seen.add(hits[rank][0])
                out.append(hits[rank])
                giver.append(n)
    return out, giver


def select(hits, k, pooled):
    """The hits at k of a saved search (dicts with "id", best first). A plain search: the first k. A pooled search (medcpt.baseline, made since
    2026-12-14; its .json has "pool"), which keeps every candidate with its "rank" in its own source's search (0 = best): the paper's retrieval
    at k, as in the authors' code (main.py --top_k K: K hits from each source, pooled, re-ranked, K kept), i.e. the best k by cross-encoder
    score among the candidates within the first k of their own source. The pool is sorted best first, so these are the first k with rank < k."""
    if not pooled:
        return hits[:k]
    return [h for h in hits if h["rank"] < k][:k]


def encode_queries(texts, encoder, batch_size=32):
    """float32 array (len(texts), dim) of the query vectors; the encoder returns little-endian bytes of its `dtype` (float32 for a MedCPT query
    encoder, so a query vector is not rounded; float16 when it has no dtype)."""
    import numpy as np
    blocks, dtype = [], np.dtype(getattr(encoder, "dtype", "<f2"))
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        raw = encoder.encode(batch)
        if len(raw) != len(batch) * encoder.dim * dtype.itemsize:
            raise SystemExit(f"the query encoder returned {len(raw)} bytes for {len(batch)} questions")
        blocks.append(np.frombuffer(raw, dtype=dtype).reshape(len(batch), encoder.dim).astype(np.float32))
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


def retrieve_options(argv):
    """The options of the command, checked: what does not fit together stops here, before any file is read or model is loaded."""
    ap = argparse.ArgumentParser(prog="python -m src.main retrieve", description="The best passages for each question: the question or the model's reasoning is the query. Free: no paid call.")
    ap.add_argument("--search", "--method", dest="method", type=recorded_search, required=True, metavar="NAME", help="the search to make: " + ", ".join(RECORDED) + " (explained at the top of src/retrieval/retriever.py)")
    ap.add_argument("--model", type=full_model, choices=sorted(SHORT), metavar="{llama,mistral,gpt}", help="whose reasoning is the query (the searches made from the reasoning; the others need no model)")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS), help="the question set to search for (default medqa)")
    ap.add_argument("--split", default="validation", choices=SPLITS, help="validation (default) for every choice; test is searched whole, once, for the frozen retrieval setup")
    ap.add_argument("--k", type=int, default=32, help="chunks kept per question (default 32; the proposed searches take this many from each source and keep every candidate, so one search with 32 serves every smaller number)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check; the files then say so)")
    ap.add_argument("--batch-size", type=int, default=32, help="questions encoded together")
    ap.add_argument("--backend", default="faiss", choices=("numpy", "faiss"), help="the exact search of the chunks: a FAISS flat inner-product index (default; built once on the first search, needs faiss-cpu) or numpy (the reference of the earlier runs; `vector-index-check` compares the two)")
    ap.add_argument("--reasoning", "--rationales", dest="reasoning", help="the predictions.jsonl whose replies are the reasoning; not needed with --model, which takes that model's finished no-retrieval run")
    ap.add_argument("--subqueries", help="for the searches with sub-queries: the predictions.jsonl of a finished subqueries run of the same model, made from the same reasoning; each sub-query is searched next to the reasoning")
    ap.add_argument("--rerank", default="query", choices=("query", "rationale"), help="for the searches with sub-queries: what the cross-encoder scores each candidate against: "
                    "query (default), the query that found it (the reasoning or one sub-query), or rationale, the reasoning for every candidate")
    ap.add_argument("--again", action="store_true", help="make a finished search anew. A graphics card can give slightly other scores the second time, and the runs made from the first search then no longer match it")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1) or a.batch_size < 1:
        raise SystemExit("--k, --limit and --batch-size must be at least 1")
    if a.split == "test" and a.limit is not None:
        raise SystemExit("--limit is not for the test split: it is searched whole, once")
    _, a.mode = parse_method(a.method)
    if a.mode in REASONING:
        if a.reasoning is None and not a.model:
            raise SystemExit(f"the search {plain_search(a.method)!r} is made from a model's reasoning: add --model llama or --model mistral")
        a.reasoning = a.reasoning or reasoning_of(a.model, a.split, a.results)
    elif a.reasoning is not None:
        raise SystemExit(f"the search {plain_search(a.method)!r} does not use the reasoning: leave out --reasoning")
    if (a.mode == WITH_SUBQUERIES) != (a.subqueries is not None):
        raise SystemExit("--subqueries goes with the searches with sub-queries, and only with them")
    writer = run_model(a.reasoning, "no_retrieval") if a.mode in REASONING else None            # the model whose reasoning is the query
    if writer and a.model and writer != a.model:
        raise SystemExit(f"--model is {a.model}, but the reasoning was written by {writer}")
    a.model = writer
    if a.mode == WITH_SUBQUERIES:
        if run_model(a.subqueries, "subqueries") != a.model:
            raise SystemExit(f"the sub-queries were written by {run_model(a.subqueries, 'subqueries')} but the reasoning by {a.model}: one model writes both, as it answers")
        made_from = subqueries_settings(a.subqueries).get("rationales_sha256")
        if made_from and made_from != file_sha256(a.reasoning):
            raise SystemExit("the sub-queries were written from other reasoning than --reasoning: make them again with subqueries --reasoning <this no-retrieval run>")
    return a


def finished_search(a, folder, question_sha):
    """True when exactly this search is already saved, whole and current: the same number of passages and questions, search engine, reasoning, sub-queries and fusion weight."""
    hits_path, meta_path = os.path.join(folder, f"{a.split}.jsonl"), os.path.join(folder, f"{a.split}.json")
    if not (os.path.isfile(hits_path) and os.path.isfile(meta_path)):
        return False
    meta = read_json(meta_path)
    made_from = lambda key, path: (meta.get(key) or {}).get("sha256") == (file_sha256(path) if path else None)      # noqa: E731
    return ((meta.get("dataset"), meta.get("k"), meta.get("limit"), meta.get("search_backend")) == (a.dataset, a.k, a.limit, a.backend)
            and made_from("rationales", a.reasoning) and made_from("subqueries", a.subqueries)
            and (a.mode != WITH_SUBQUERIES or (meta.get("stepdown") or {}).get("rerank") == a.rerank)
            and (meta.get("fusion") or {}).get("alpha", FUSION_ALPHA) == FUSION_ALPHA
            and meta.get("hits_sha256", file_sha256(hits_path)) == file_sha256(hits_path)          # searches made before 2026-12-24 do not record it
            and search_problem(a.method, meta, index_report(a.data), question_sha, a.results) is None)


def query_texts(a, questions, log):
    """(the texts searched for each question, a list per question; what the saved search records about them). The first text of a question is the one its candidates are
    re-ranked against: the question and its options, or the reasoning; the sub-queries follow it."""
    if a.mode not in REASONING:
        return [[options_query(q)] for q in questions], {}
    reasoning = load_reasoning(a.reasoning, questions)
    meta = {"rationales": {"file": a.reasoning, "sha256": file_sha256(a.reasoning), "rule": "the closed-book reply without its answer lines"}}
    replaced = [q["id"] for q, text in zip(questions, reasoning, strict=True) if text == options_query(q)]
    if replaced:
        meta["rationales"]["questions_searched_without_reasoning"] = replaced
        log.warning(f"{len(replaced)} replies hold no reasoning: these questions are searched with the question and its options ({', '.join(replaced[:5])})")
    if a.mode != WITH_SUBQUERIES:
        return [[text] for text in reasoning], meta
    subqueries = load_subqueries(a.subqueries, questions)
    texts = [[text, *(x for x in sub if x)] for text, sub in zip(reasoning, subqueries, strict=True)]
    log.info(f"sub-queries: {sum(1 for sub in subqueries if sub)} of {len(questions)} questions have some ({sum(len(sub) for sub in subqueries) / max(1, len(questions)):.1f} on average)")
    meta["subqueries"] = {"file": a.subqueries, "sha256": file_sha256(a.subqueries),
                          "rule": "the sub-queries of a finished subqueries run, each saved reply read again by parse_subqueries",
                          "written_from_the_reasoning": bool(subqueries_settings(a.subqueries).get("rationales_sha256")),
                          "counts": {q["id"]: len(sub) for q, sub in zip(questions, subqueries, strict=True)}}
    meta["stepdown"] = {"queries_per_question": round(sum(len(x) for x in texts) / max(1, len(texts)), 3),
                        "questions_without_subqueries": sum(1 for x in texts if len(x) == 1),
                        "merge": ("inside each source every query gets its own top k; the lists are taken in turn (the reasoning's best hit, the first sub-query's best hit, ..., then "
                                  "the second hits) until k different chunks are collected: the pool of a source holds k candidates, as in every other design"),
                        "rerank": a.rerank}
    return texts, meta


def encoded_queries(a, texts):
    """([(embedding file, query vectors)] for MedCPT and, in a search with two encoders, BGE-small; the chunk ids; the rows of each source; what is recorded)."""
    folder, section = committed_index(a.data, "medcpt")
    ids = read_ids(os.path.join(folder, "ids.txt"))
    encoder = QUERY_ENCODERS["medcpt"]()
    encoded = [(os.path.join(folder, "embeddings.npy"), encode_queries(texts, encoder, a.batch_size))]
    meta = {"query_encoder": encoder.describe(), "search_backend": a.backend}
    if "bge" in parse_method(a.method)[0]:
        folder, general = committed_index(a.data, "bge")
        if read_ids(os.path.join(folder, "ids.txt")) != ids or general["row_ranges"] != section["row_ranges"]:
            raise SystemExit("the BGE index and the MedCPT index do not hold the same chunks in the same order: rebuild the BGE index with build-index --encoder bge")
        encoder = QUERY_ENCODERS["bge"]()
        encoded.append((os.path.join(folder, "embeddings.npy"), encode_queries(texts, encoder, a.batch_size)))
        meta["query_encoder_general"] = encoder.describe()
        meta["fusion"] = {"rule": "inside each source: the top k of MedCPT and of BGE-small, each list rescaled to 0-1 (min-max), fused score = alpha x BGE + (1 - alpha) x MedCPT, "
                                  "a chunk only one list found scores 0 in the other; the k best by fused score are that source's candidates (Aziz et al. 2026, Eqs. 1-2). The lists are made "
                                  "once, at the depth of this search; a smaller k at answer time keeps the first k of that fused order (the rescaling is not made again at depth k)",
                          "alpha": FUSION_ALPHA, "depth": a.k,
                          **({"queries": "each query (the reasoning and every sub-query) is searched and fused on its own, then the queries' lists are taken in turn"} if a.mode == WITH_SUBQUERIES else {})}
    return encoded, ids, section["row_ranges"], meta


def ranked_lists(search, encoded, ids, k, start=0, stop=None):
    """[(chunk id, score), ...] best first for every query vector, among the rows start to stop; the lists of two encoders are fused."""
    lists = []
    for matrix, vectors in encoded:
        rows, scores = search(matrix, vectors, k, start=start, stop=stop)
        lists.append([[(ids[int(r)], float(s)) for r, s in zip(row, score, strict=True)] for row, score in zip(rows, scores, strict=True)])
    return lists[0] if len(lists) == 1 else [fuse(medical, general, k) for medical, general in zip(*lists, strict=True)]


def source_candidates(a, search, encoded, ids, row_ranges, texts):
    """For each question, one list of a.k candidates [(chunk id, score)] per source, and {chunk id: the text that found it}. Every source is searched on its own; the lists
    of a question with several texts (the reasoning and its sub-queries) are taken in turn."""
    pools, found_by = [[] for _ in texts], [{} for _ in texts]
    for start, stop in row_ranges.values():
        lists = iter(ranked_lists(search, encoded, ids, a.k, start, stop))
        for pool, finder, own in zip(pools, found_by, texts, strict=True):
            candidates, giver = take_in_turn([next(lists) for _ in own], a.k)
            pool.append(candidates)
            finder.update({chunk: own[n] for (chunk, _), n in zip(candidates, giver, strict=True)})
    return pools, found_by


def rerank_pools(a, questions, pools, found_by, texts, checkpoint, made_from, log):
    """(every candidate of each question, best cross-encoder score first; what is recorded). Goes on from `checkpoint` after a stop (see rerank_all)."""
    reranker = RERANKERS["medcpt"]()
    candidates = [[hit for hits_of_source in lists for hit in hits_of_source] for lists in pools]
    passages = load_passages(a.data, {c for cand in candidates for c, _ in cand})
    by_query = a.mode == WITH_SUBQUERIES and a.rerank == "query"                   # each chunk is scored against the query that found it
    own_text = QUESTION_AND_OPTIONS if a.mode == WITHOUT_REASONING else "rationale"
    fingerprint = hashlib.sha256(json.dumps({**made_from, "method": a.method, "split": a.split, "k": a.k, "limit": a.limit, "reranker": reranker.describe(),
                                             "rerank": a.rerank if a.mode == WITH_SUBQUERIES else own_text}, sort_keys=True).encode("utf-8")).hexdigest()
    hits = rerank_all(questions, candidates, reranker, passages, None, a.batch_size, checkpoint, fingerprint, log,
                      queries=[own[0] for own in texts], query_of=found_by if by_query else None)
    return hits, {
        "balanced": {"sources": list(made_from["sources"]), "hits_per_source": a.k},
        "rerank": {"candidates_per_question": len(candidates[0]) if candidates else 0, "reranker": reranker.describe(),
                   "query": ("the query that found each candidate (the reasoning or one sub-query)" if by_query else
                             "the question and its options, the same text as the retrieval query" if a.mode == WITHOUT_REASONING else
                             "the rationale, the same text as the retrieval query (the paper's Figure 1; the authors' retriever/rerank.py)"),
                   "against": "retrieving query" if by_query else own_text, "passage": "the chunk text"},
        "pool": {"kept": "every candidate, best cross-encoder score first, with its rank in its own source's search (0 = best)",
                 "hits_at_k": "the best k by cross-encoder score among the candidates within the first k of their own source: k per "
                              "source, pooled, re-ranked, k kept, as in the authors' code (main.py --top_k)"}}


def retrieve_main(argv=None):
    a = retrieve_options(argv)
    log, started_at = get_logger("retrieve"), time.perf_counter()
    if a.backend == "faiss":
        from src.retrieval.indexer import faiss_search as search
    else:
        search = dense_search
    questions = load_questions(a.data, a.dataset, a.split)[:a.limit]
    question_sha = file_sha256(question_file(a.data, a.dataset, a.split))
    out = search_folder(a.data, a.dataset, a.method, a.model)
    if not a.again and finished_search(a, out, question_sha):
        log.info(f"{plain_search(a.method)}: this search is already made ({out}); nothing was done (--again makes it anew)")
        return 0
    with locked(out):
        make_search(a, questions, question_sha, search, out, log, started_at)
    return 0


def make_search(a, questions, question_sha, search, out, log, started_at):
    """Searches, re-ranks and saves (the work of `retrieve` once the folder is locked)."""
    texts, meta = query_texts(a, questions, log)
    encoded, ids, row_ranges, encoders = encoded_queries(a, [text for own in texts for text in own])
    meta.update(encoders)
    files = search_files(index_report(a.data), a.method)                       # the SHA-256 of every index file this search reads
    checkpoint = os.path.join(out, f"{a.split}.partial.jsonl")
    pooled = a.mode in RERANKED
    if pooled:
        pools, found_by = source_candidates(a, search, encoded, ids, row_ranges, texts)
        made_from = {"questions": question_sha, "queries": file_sha256(a.reasoning) if a.reasoning else QUESTION_AND_OPTIONS, "index": files, "encoder": meta["query_encoder"],
                     "fusion": meta.get("fusion"), "subqueries": (meta.get("subqueries") or {}).get("sha256"), "sources": list(row_ranges)}
        hits, reranked = rerank_pools(a, questions, pools, found_by, texts, checkpoint, made_from, log)
        meta.update(reranked)
        ranks = [{c: r for hits_of_source in lists for r, (c, _) in enumerate(hits_of_source)} for lists in pools]      # the position in its own source's list
        saved = [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6), "rank": rank[i]} for i, s in h]} for q, h, rank in zip(questions, hits, ranks, strict=True)]
    else:
        hits = ranked_lists(search, encoded, ids, a.k)
        saved = [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6)} for i, s in h]} for q, h in zip(questions, hits, strict=True)]
    kept = [h for r in saved for h in select(r["hits"], a.k, pooled)]
    sources = dict(Counter(h["id"].split("-")[0] for h in kept))               # chunk ids start with their source
    percentiles = score_percentiles([h["score"] for h in kept]) if pooled else {}
    hits_path = os.path.join(out, f"{a.split}.jsonl")
    write_jsonl(hits_path, saved)
    write_json(os.path.join(out, f"{a.split}.json"),
               {"dataset": a.dataset, "method": a.method, "split": a.split, "k": a.k, "questions": len(questions), "limit": a.limit,
                "query": ("the closed-book reply without its answer lines, and each sub-query of the subqueries run" if a.mode == WITH_SUBQUERIES else
                          "the closed-book reply without its answer lines" if a.mode in REASONING else "the question and its options, one per line"),
                "seconds": round(time.perf_counter() - started_at, 1), "hits_by_source": sources, **({"score_percentiles": percentiles} if percentiles else {}), "index_files": files, "question_file_sha256": question_sha,
                "hits_sha256": file_sha256(hits_path), **({"model": a.model} if a.model else {}), **meta})
    if os.path.isfile(checkpoint):
        os.remove(checkpoint)                                                   # the search is saved: the checkpoint is not needed any more
    log.info(f"{plain_search(a.method)}: top {a.k} for {len(questions)} {a.split} questions -> {out}; hits by source {sources}")
    if percentiles:
        log.info(f"cross-encoder scores of the kept passages by percentile {percentiles} (for `proposed --min-score`)")


def load_hits(data, dataset, method, split, k, limit=None, results="results", model=None, min_score=None):
    """({question id: the chunk ids at k (`select`)}, retrieval settings) from a retrieve run, which must be current (the index report names the
    index files it was made with; the files themselves, about 10 GB, are checked by `retrieve` and not read again here) and hold the hits of every
    question that will be asked: all of them, or (with `limit`, a check on the first N questions) at least the first N. `model` names whose
    search to read when the search is made from a model's own reasoning (see search_folder). `min_score` (a pooled search only) keeps of the k chosen passages those whose raw cross-encoder score is at least
    min_score (`above_score`): a question may keep none."""
    folder = search_folder(data, dataset, method, model)
    hits_path, meta_path = os.path.join(folder, f"{split}.jsonl"), os.path.join(folder, f"{split}.json")
    if not (os.path.isfile(hits_path) and os.path.isfile(meta_path)):
        raise SystemExit(f"this search is not made yet ({folder}): run python -m src.main retrieve --search {plain_search(method)}"
                         + (f" --model {SHORT.get(model, model)}" if parse_method(method)[1] in REASONING else "") + (f" --dataset {dataset}" if dataset != "medqa" else "") + f" --split {split} --k 32 first")
    meta = read_json(meta_path)
    if meta["dataset"] != dataset:                       # a search of another question set in this folder
        raise SystemExit(f"{meta_path} was made for the {meta['dataset']} questions, not {dataset}")
    if meta["limit"] is not None and (limit is None or meta["limit"] < limit):
        raise SystemExit(f"{meta_path} is a partial search (--limit {meta['limit']}) and does not cover the questions to ask; "
                         f"run retrieve again with --limit {limit} or more" if limit else
                         f"{meta_path} is a partial search (--limit {meta['limit']}); run retrieve again without --limit")
    problem = search_problem(method, meta, index_report(data), file_sha256(question_file(data, dataset, split)), results)
    if problem:
        raise SystemExit(f"{meta_path} is not current ({problem}); run retrieve again")
    if k > meta["k"]:
        raise SystemExit(f"--k {k} is more than the {meta['k']} hits kept by retrieve; run retrieve with --k {k} or more")
    hits_sha = file_sha256(hits_path)
    if meta.get("hits_sha256", hits_sha) != hits_sha:                          # searches made before 2026-12-24 do not record it
        raise SystemExit(f"{hits_path} changed since the search was made; run retrieve again")
    pooled = bool(meta.get("pool"))
    if min_score is not None and not pooled:
        raise SystemExit("a score cut-off (min_score) needs a pooled search re-ranked by the cross-encoder")
    hits = {}
    for r in read_jsonl(hits_path):
        chosen = select(r["hits"], k, pooled)
        if min_score is not None:
            chosen = above_score(chosen, min_score)
        hits[r["id"]] = [h["id"] for h in chosen]
    searched = {q["id"] for q in load_questions(data, dataset, split)[:meta["limit"]]}      # the questions the search was made for
    if set(hits) != searched:
        raise SystemExit(f"{hits_path} does not hold the hits of each of the {len(searched)} questions")
    return hits, {"method": method, "k": k, "hits_sha256": hits_sha, "index_files": meta["index_files"],
                  **({"selection": "k per source, pooled, re-ranked, k kept"} if pooled else {}),
                  **({"rationales_sha256": meta["rationales"]["sha256"]} if meta.get("rationales") else {}),      # the model calls the search was made from, found again by their hash
                  **({"subqueries_sha256": meta["subqueries"]["sha256"]} if meta.get("subqueries") else {}),
                  **({"threshold": {"rule": "of the k kept, the passages whose raw cross-encoder score is at least min_score (none may stay)", "min_score": min_score}} if min_score is not None else {})}
