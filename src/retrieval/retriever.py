"""Search over the corpus index with MedCPT, the retriever of the base paper (RAG², Sohn et al., NAACL 2025): the top chunks for a
question, or for the model's own reasoning.

  python -m src.main retrieve --method <method> [--split validation|train|test] [--k 10] [--limit N]
  <method>: medcpt                the question searches the whole index (one pooled search): the standard RAG
            medcpt.rat            the model's closed-book reasoning searches the whole index (with --rationales)
            medcpt.bal            the question searches every source on its own, k hits each, one hit from each source in turn
            medcpt.baseline       RAG²'s retrieval step (with --rationales): the reasoning is the query of the WHOLE step, every source
                                  searched on its own for k hits, the pooled candidates re-ranked by the MedCPT cross-encoder against the
                                  same reasoning, the k best kept (the paper's Figure 1, which draws the initial query only into the filter
                                  and answer prompts, Section 3.3, and the authors' retriever/main.py and rerank.py); a search re-ranked
                                  against the question (an earlier misreading of the Figure 1 caption) is refused
            medcpt.stepdownpool   the proposed RAG's design 2, pooled: the reasoning and the Step-Down sub-queries (--subqueries) searched inside each source, every
                                  query's top k pooled (the merge is built on it)
            hybrid.baseline       the proposed RAG's design 1 (the main candidate): inside each source MedCPT and BGE-small both search and are fused (needs
                                  build-index --encoder bge); hybrid.stepdownpool is the merge of both ideas (design 7, with --subqueries)

  data/processed/retrieval/<dataset>/<method folder>/<split>.jsonl   per question: id and its hits [{id, score}] best first   (git-ignored; a search made from a
                                                    model's own reasoning is kept per model: <method>/<model>/<split>.jsonl)
  data/processed/retrieval/<dataset>/<method>/<split>.json    what they are made from: the question file, the index files, k, the query rule

A search by reasoning ("medcpt.rat", "medcpt.baseline") searches with the model's closed-book reply instead of the question (the paper's
rationale-guided retrieval: the question is not added, because both together exceed the retriever's length): --rationales gives the
predictions.jsonl of a finished closed-book run of the same questions, each reply is used without its answer line(s) ("Answer: C",
"Final answer ..."), and the saved search records the SHA-256 of that file, so it is stale when the closed-book run changes.
Queries are cut at 512 tokens by the MedCPT query encoder, as in the authors' retriever (retriever/query_encode.py).

Balanced retrieval (Sec. 3.4 of the paper and the authors' retriever README): every source of the index is searched on its own and the
sources contribute equal numbers. Here every source is one search, as the authors' code does by default (`--pubmed_group_num 38`: PubMed's
38 embedding files in one search); their README says the paper's runs split PubMed into four searches (10/10/10/8 files) to save memory.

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

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.models.embeddings import BGESmall, MedCPT, MedCPTCrossEncoder
from src.retrieval.corpus import load_passages
from src.utils import file_sha256, get_logger, read_json, read_jsonl, repair_jsonl, time_left, write_json, write_jsonl

QUERY_ENCODERS = {"medcpt": lambda: MedCPT("query"), "bge": lambda: BGESmall("query")}
RERANKERS = {"medcpt": MedCPTCrossEncoder}
SPLITS = ("validation", "train", "test")
RATIONALE, BALANCED, BASELINE = "rat", "bal", "baseline"
STEPDOWN_POOL = "stepdownpool"   # design 2 with the pool of every query's top k (the merge, design 7, is built on it)
MODES = (RATIONALE, BALANCED, BASELINE, STEPDOWN_POOL)
REASONING = (RATIONALE, BASELINE, STEPDOWN_POOL)       # searches made from a model's own reasoning: one search per model
POOLED = (BASELINE, STEPDOWN_POOL)                     # searches that keep the whole re-ranked pool (the hits at each k are chosen from it, see select)
SUBQUERY_MODES = (STEPDOWN_POOL,)        # searched with the sub-queries of a `subqueries` run (--subqueries)
UNION_MODES = (STEPDOWN_POOL,)             # the candidates of a source are every query's top k together, each with its best rank (see pool_queries)
HYBRID_MODES = (BASELINE, STEPDOWN_POOL)          # the modes MedCPT and BGE-small can be fused in: RAG²'s step (design 1) and the merge with the Step-Down sub-queries (design 7)
FILTERED = "+filter"          # a search whose passages were also judged by the RAG² filter trained on MedQA's train questions (made by filter-apply, never by retrieve)
FOLDER_MODES = {RATIONALE: "rationale", BALANCED: "balanced", BASELINE: "rag2"}


def is_filtered(name):
    return name.endswith(FILTERED)


def strip_filter(name):
    """The method without its "+filter"."""
    return name[:-len(FILTERED)] if name.endswith(FILTERED) else name


def method_folder(method):
    """The short name of a method in folder names: medcpt -> question, medcpt.rat -> rationale, medcpt.bal -> balanced, medcpt.baseline -> rag2,
    "hybrid_" before a hybrid search, "_filter" after the filter (medcpt.baseline+filter -> rag2_filter). The method itself keeps its name: it is part of every
    run's fingerprint."""
    filtered = is_filtered(method)
    head, _, mode = strip_filter(method).partition(".")
    return ("hybrid_" if head == "hybrid" else "") + (FOLDER_MODES.get(mode, mode) if mode else "question") + ("_filter" if filtered else "")


METHOD_OF_FOLDER = {method_folder(m + f): m + f for m in ("medcpt",) + tuple(f"medcpt.{mode}" for mode in MODES) + tuple(f"hybrid.{mode}" for mode in HYBRID_MODES)
                    for f in ("", FILTERED)}
ANSWER_LINE = re.compile(r"^\W*(final\s+)?answer\b.*$", re.IGNORECASE | re.MULTILINE)


def parse_method(name):
    """(components, mode): (["medcpt"], None) for "medcpt", (["medcpt"], "rat") for "medcpt.rat"; a trailing "+filter" (the search after the
    RAG² filter) is read as its base method."""
    name = strip_filter(name)
    if name == "medcpt":
        components, mode = ["medcpt"], None
    else:
        head, dot, mode = name.partition(".")
        if head == "medcpt" and dot and mode in MODES:
            components = ["medcpt"]
        elif head == "hybrid" and dot and mode in HYBRID_MODES:
            components = ["medcpt", "bge"]
        else:
            raise SystemExit(f"{name!r} is not a method: use medcpt, medcpt.{RATIONALE} (the model's reasoning as the query), "
                             f"medcpt.{BALANCED} (equal numbers from each source), medcpt.{BASELINE} (RAG²'s whole retrieval step: the reasoning searches "
                             f"and re-ranks), medcpt.{STEPDOWN_POOL} (the same step searched with the reasoning and the sub-queries of a Step-Down run, every "
                             f"query's top k pooled), hybrid.{BASELINE} (RAG²'s step with MedCPT and BGE fused inside each source) or hybrid.{STEPDOWN_POOL} (the same fusion "
                             f"for the reasoning and every sub-query, pooled); each may end with {FILTERED}")
    return components, mode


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
    """Where a saved search lives: data/processed/retrieval/<dataset>/<method>, and for a search made from a model's own reasoning (medcpt.rat and medcpt.baseline, also after the
    filter) data/processed/retrieval/<dataset>/<method>/<model>. The base paper lets the SAME model write the reasoning and
    answer, so each model has its own saved search and one never replaces or stands in for another's."""
    folder = os.path.join(data, "processed", "retrieval", dataset, method_folder(method))
    if parse_method(method)[1] in REASONING:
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


def reranked_against_rationale(meta):
    """True for a pooled search re-ranked against the rationale, as RAG² does; False for one re-ranked against the question (the misreading of the
    paper's Figure 1 caption used until 2026-12-15). Searches made since then record `against`; earlier rationale-re-ranked ones (made as
    medcpt.authors) say so in their query text."""
    rerank = meta.get("rerank") or {}
    return rerank.get("against") == "rationale" or str(rerank.get("query", "")).startswith("the rationale")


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
    if parse_method(method)[1] in REASONING:
        source = meta.get("rationales") or {}
        in_place = os.path.isfile(source.get("file", "")) and file_sha256(source["file"]) == source.get("sha256")
        found_rationales = source["file"] if in_place else find_by_hash(source.get("sha256"), results)
        if not found_rationales:
            return "made from other rationales (the closed-book run changed or is gone)"
    if parse_method(method)[1] in SUBQUERY_MODES:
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
    if parse_method(method)[1] in POOLED and not reranked_against_rationale(meta):
        return "re-ranked against the question, the reading superseded on 2026-12-15 (RAG² re-ranks against the rationale)"
    if is_filtered(method):
        searched = meta.get("source_search") or {}
        if not os.path.isfile(searched.get("file", "")) or file_sha256(searched["file"]) != searched.get("sha256"):
            return "made from a search that changed or is gone"
        weights = (meta.get("filter") or {}).get("weights") or {}
        if not os.path.isfile(weights.get("file", "")) or file_sha256(weights["file"]) != weights.get("sha256"):
            return "made with a filter that changed or is gone"
    return None


def rerank(question, pool_hits, reranker, passages, k, batch_size=32):
    """[(chunk id, cross-encoder score)], the k best of the pool [(id, score)] by the reranker's score (all of them, best first, when k is
    None); ties keep the pool order."""
    ids = [c for c, _ in pool_hits]
    scores = []
    for i in range(0, len(ids), batch_size):
        scores += reranker.score(question, [passages[c] for c in ids[i:i + batch_size]])
    if len(scores) != len(ids):
        raise SystemExit(f"the re-ranker returned {len(scores)} scores for {len(ids)} passages")
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
    return [(ids[i], scores[i]) for i in order[:k]]


def rerank_all(questions, candidates, reranker, passages, k, batch_size, checkpoint, fingerprint, log, queries=None):
    """The k best of each question's candidates by `rerank` (against the question's text, or against `queries`, one text per question, e.g. the
    rationales; all of them, best first, when k is None). Every finished question is appended to the file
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
        for number, (q, cand, text) in enumerate(zip(questions, candidates, queries or [q["question"] for q in questions], strict=True), 1):
            if q["id"] in done:
                hits.append(done[q["id"]])
                continue
            hits.append(rerank(text, cand, reranker, passages, k, batch_size))
            f.write(json.dumps({"id": q["id"], "hits": hits[-1]}) + "\n")
            f.flush()
            fresh += 1
            if number % 100 == 0 or number == len(questions):
                seconds = time.perf_counter() - started
                log.info(f"{number}/{len(questions)} questions re-ranked in {seconds:.0f} s{time_left(fresh, todo, seconds)}")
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


def parse_subqueries(text, letters=None):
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


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


def dense_search(matrix_path, vectors, k, block=100_000, start=0, stop=None, max_queries=1000, keep=None):
    """(rows, scores): arrays (queries, k) of the k chunks with the largest inner product for each query vector, best first
    (ties: the lower row), among the rows start to stop (default all; the rows returned are numbered in the whole matrix). The
    float16 matrix is read in blocks, so it is never in memory whole, and at most `max_queries` queries are scored together, so the
    memory of a block (queries x block float32 numbers, about 0.4 GB for 1,000) does not grow with the number of questions.
    `keep` leaves out the rows marked False, as if they were not in the library (library-scale, cluster-route-check); a row left out is never returned,
    so fewer than k rows come back (with score -inf) when fewer than k rows are kept. It is a boolean array with one entry per row of the whole matrix
    (the same rows for every query) or a function (first, last) -> a boolean array (queries, last - first) saying which of those rows each query may use."""
    import numpy as np
    queries = vectors.shape[0]
    if queries > max_queries:
        parts = [dense_search(matrix_path, vectors[i:i + max_queries], k, block, start, stop, max_queries,
                              (lambda lo, hi, i=i: keep(lo, hi)[i:i + max_queries]) if callable(keep) else keep) for i in range(0, queries, max_queries)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    matrix = np.load(matrix_path, mmap_mode="r")
    best_scores, best_rows = np.full((queries, 0), -np.inf, np.float32), np.zeros((queries, 0), np.int64)
    stop = matrix.shape[0] if stop is None else stop
    for first in range(start, stop, block):
        part = np.asarray(matrix[first:min(first + block, stop)], dtype=np.float32)
        scores = vectors @ part.T
        if keep is not None:
            allowed = keep(first, first + part.shape[0]) if callable(keep) else keep[first:first + part.shape[0]]
            if allowed.ndim == 2:
                scores[~allowed] = -np.inf
            else:
                scores[:, ~allowed] = -np.inf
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


def above_threshold(hits, tau):
    """The hits (dicts with "id" and "score", one question's, in their order) whose score, rescaled to 0-1 inside this list (`minmax`: the best 1, the worst 0),
    is at least tau: the supervisor's similarity threshold (his Eq. 1 and tau_sim 0.5). The best hit always stays; a list whose scores are all equal stays
    whole. The `proposed` run (--tau) applies exactly this selection."""
    rescaled = minmax([(h["id"], h["score"]) for h in hits]) if hits else {}
    return [h for h in hits if rescaled[h["id"]] >= tau]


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


def interleave(lists, k):
    """The first k hits taking one from each list in turn (list 1 rank 1, list 2 rank 1, ..., list 1 rank 2, ...): equal numbers from
    every list, give or take one."""
    out = []
    for rank in range(max((len(x) for x in lists), default=0)):
        out += [x[rank] for x in lists if rank < len(x)]
    return out[:k]


def pool_queries(lists):
    """([(chunk id, score)], {chunk id: rank}): the distinct chunks of several ranked lists [(id, score)] (one source's hits for the reasoning and for each
    other query), each with the best rank it has in any list (0 = best), ordered by that rank (the lists in turn at equal rank). Nothing is cut:
    the first k of every list stay, so the candidates at k are every query's top k together. The score is the first list's that found the chunk."""
    best, order = {}, []
    for rank in range(max((len(x) for x in lists), default=0)):
        for hits in lists:
            if rank < len(hits) and hits[rank][0] not in best:
                best[hits[rank][0]] = rank
                order.append(hits[rank])
    return order, best


def shingles(text, n=4):
    """The set of the word n-grams of a text (lower case, words only); a text of fewer than n words is one short n-gram."""
    words = re.findall(r"\w+", (text or "").lower())
    if len(words) < n:
        return {tuple(words)}
    return set(zip(*(words[i:] for i in range(n)), strict=False))


def select(hits, k, pooled):
    """The hits at k of a saved search (dicts with "id", best first). A plain search: the first k. A pooled search (medcpt.baseline, made since
    2026-12-14; its .json has "pool"), which keeps every candidate with its "rank" in its own source's search (0 = best): the paper's retrieval
    at k, as in the authors' code (main.py --top_k K: K hits from each source, pooled, re-ranked, K kept), i.e. the best k by cross-encoder
    score among the candidates within the first k of their own source. The pool is sorted best first, so these are the first k with rank < k."""
    if not pooled:
        return hits[:k]
    return [h for h in hits if h["rank"] < k][:k]


def reachable(hits, k_max):
    """The hits of a pooled search that some k from 1 to k_max selects (`select`), in their order: the only ones that can reach a prompt, so
    the only ones the filter needs to judge. Leaving out the others changes no selection."""
    taken = set()
    for k in range(1, k_max + 1):
        taken.update(h["id"] for h in select(hits, k, True))
    return [h for h in hits if h["id"] in taken]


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


def retrieve_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main retrieve", description="Top chunks per question by MedCPT: the question or the model's "
                                 "reasoning as the query, one pooled search or one search per source (data/processed/retrieval/<dataset>/<method>/<split>.jsonl; a search "
                                 "from a model's reasoning is kept per model: <dataset>/<method>/<model>/<split>.jsonl); free, no model call.")
    ap.add_argument("--method", required=True, help="medcpt (the question, one pooled search), medcpt.rat (the reasoning, with --rationales), "
                    "medcpt.bal (the question, equal numbers from each source) or medcpt.baseline (RAG²'s retrieval step, with --rationales: the reasoning "
                    "searches and re-ranks, as the paper's Figure 1 and the authors' code); for the proposed RAG also hybrid.baseline (MedCPT and BGE-small fused, "
                    "the main candidate), medcpt.stepdownpool and hybrid.stepdownpool (the last two with --subqueries)")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS), help="the question set to search for (default medqa)")
    ap.add_argument("--split", default="validation", choices=SPLITS, help="validation (default) for every choice; test is searched whole, once, for the frozen retrieval setup")
    ap.add_argument("--k", type=int, default=32, help="chunks kept per question (default 32, the largest k of the paper's grid 1, 2, 4, 8, 16, 32; for medcpt.bal and medcpt.baseline also the hits taken from "
                    "each source; medcpt.baseline keeps the whole re-ranked pool, so every smaller k is chosen from it as the authors' code does)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check; the files then say so)")
    ap.add_argument("--batch-size", type=int, default=32, help="questions encoded together")
    ap.add_argument("--rationales", help="for every method made from the model's reasoning (rat, baseline, stepdownpool): the predictions.jsonl of a finished closed-book run whose replies are the queries")
    ap.add_argument("--subqueries", help="for medcpt.stepdownpool and hybrid.stepdownpool: the predictions.jsonl of a finished subqueries run of the same model; each sub-query is searched next to the reasoning")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1) or a.batch_size < 1:
        raise SystemExit("--k, --limit and --batch-size must be at least 1")
    if a.split == "test" and a.limit is not None:
        raise SystemExit("--limit is not for the test split: it is searched whole, once")
    if is_filtered(a.method):
        raise SystemExit(f"{a.method} is made by filter-apply from the search of {strip_filter(a.method)}, not by retrieve")
    _, mode = parse_method(a.method)
    if (mode in REASONING) != (a.rationales is not None):
        raise SystemExit(f"--rationales goes with a method made from the reasoning (medcpt.{RATIONALE}, {BASELINE} or {STEPDOWN_POOL}), and only with it")
    if (mode in SUBQUERY_MODES) != (a.subqueries is not None):
        raise SystemExit(f"--subqueries goes with medcpt.{STEPDOWN_POOL} and hybrid.{STEPDOWN_POOL}, and only with them")
    log = get_logger("retrieve")
    model = run_model(a.rationales) if mode in REASONING else None            # the model whose reasoning is the query
    if mode in SUBQUERY_MODES and run_model(a.subqueries) != model:
        raise SystemExit(f"the sub-queries were written by {run_model(a.subqueries)} but the reasoning by {model}: one model writes both, as it answers")
    questions = load_questions(a.data, a.dataset, a.split)[:a.limit]
    question_sha = file_sha256(question_file(a.data, a.dataset, a.split))
    texts, meta, ranks = [q["question"] for q in questions], {}, None
    if mode in REASONING:
        texts = load_rationales(a.rationales, questions)
        meta = {"rationales": {"file": a.rationales, "sha256": file_sha256(a.rationales),
                               "rule": "the closed-book reply without its answer lines"}}
    query_lists = [[t] for t in texts]                                          # the texts searched for each question: the reasoning, then the sub-queries
    if mode in SUBQUERY_MODES:
        subqueries = load_subqueries(a.subqueries, questions)
        query_lists = [[t, *(x for x in sub if x)] for t, sub in zip(texts, subqueries, strict=True)]
        meta["subqueries"] = {"file": a.subqueries, "sha256": file_sha256(a.subqueries),
                              "rule": "the sub-queries of a finished subqueries run (the supervisor's Step-Down prompt), each saved reply read again by parse_subqueries",
                              "counts": {q["id"]: len(sub) for q, sub in zip(questions, subqueries, strict=True)}}
        log.info(f"sub-queries: {sum(1 for sub in subqueries if sub)} of {len(questions)} questions have some "
                 f"({sum(len(sub) for sub in subqueries) / max(1, len(questions)):.1f} on average)")
        meta["stepdown"] = {"queries_per_question": round(sum(len(x) for x in query_lists) / max(1, len(query_lists)), 3),
                            "questions_without_subqueries": sum(1 for x in query_lists if len(x) == 1),
                            "merge": ("inside each source every query gets its own top k; the candidates are every query's top k together, each chunk with its best rank "
                      "in any query (nothing is cut before the re-ranker)")}
    flat = [t for lst in query_lists for t in lst]
    offsets = [sum(len(x) for x in query_lists[:i]) for i in range(len(query_lists))]
    folder, section = committed_index(a.data, "medcpt")
    ids = read_ids(os.path.join(folder, "ids.txt"))
    matrix = os.path.join(folder, "embeddings.npy")
    encoder = QUERY_ENCODERS["medcpt"]()
    vectors = encode_queries(flat, encoder, a.batch_size)
    meta = {**meta, "query_encoder": encoder.describe()}
    general = None
    if "bge" in parse_method(a.method)[0]:                                     # the hybrid search: BGE next to MedCPT, fused inside each source
        gfolder, gsection = committed_index(a.data, "bge")
        if read_ids(os.path.join(gfolder, "ids.txt")) != ids or gsection["row_ranges"] != section["row_ranges"]:
            raise SystemExit("the BGE index and the MedCPT index do not hold the same chunks in the same order: rebuild the BGE index with build-index --encoder bge")
        general = (os.path.join(gfolder, "embeddings.npy"), encode_queries(flat, QUERY_ENCODERS["bge"](), a.batch_size))
        meta["query_encoder_general"] = QUERY_ENCODERS["bge"]().describe()
        meta["fusion"] = {"rule": "inside each source: the top k of MedCPT and of BGE-small, each list rescaled to 0-1 (min-max), fused score = alpha x BGE + (1 - alpha) x MedCPT, "
                                  "a chunk only one list found scores 0 in the other; the k best by fused score are that source's candidates (Aziz et al. 2026, Eqs. 1-2)",
                          "alpha": FUSION_ALPHA, "depth": a.k,
                          **({"queries": "each query (the reasoning and every sub-query) is searched and fused on its own, then the queries' lists are pooled"} if mode in SUBQUERY_MODES else {})}
    files = search_files(index_report(a.data), a.method)                       # the SHA-256 of every index file this search reads
    if mode in (BALANCED, *POOLED):
        per_source, best_ranks = {}, {}
        for source, (low, high) in section["row_ranges"].items():           # every source is searched on its own, k hits each
            rows, scores = dense_search(matrix, vectors, a.k, start=low, stop=high)
            found = [[(ids[int(r)], float(s)) for r, s in zip(row, score, strict=True)] for row, score in zip(rows, scores, strict=True)]
            if general:
                grows, gscores = dense_search(general[0], general[1], a.k, start=low, stop=high)
                found = [fuse(med, [(ids[int(r)], float(s)) for r, s in zip(grow, gscore, strict=True)], a.k)
                         for med, grow, gscore in zip(found, grows, gscores, strict=True)]
            if mode in UNION_MODES:                                               # one list per query: every list's top k together, each chunk with its best rank
                pooled = [pool_queries(found[o:o + len(lst)]) for o, lst in zip(offsets, query_lists, strict=True)]
                found = [candidates for candidates, _ in pooled]
                best_ranks[source] = [best for _, best in pooled]
            per_source[source] = found
        pools = [[per_source[source][i] for source in per_source] for i in range(len(questions))]
        meta["balanced"] = {"sources": list(per_source), "hits_per_source": a.k}
        if mode == BALANCED:
            hits = [interleave(lists, a.k) for lists in pools]
        else:
            reranker = RERANKERS["medcpt"]()
            candidates = [[hit for hits_of_source in lists for hit in hits_of_source] for lists in pools]
            passages = load_passages(a.data, {c for cand in candidates for c, _ in cand})
            checkpoint = os.path.join(search_folder(a.data, a.dataset, a.method, model), f"{a.split}.partial.jsonl")
            fingerprint = hashlib.sha256(json.dumps({"method": a.method, "split": a.split, "k": a.k, "limit": a.limit, "questions": question_sha,
                                                     "queries": file_sha256(a.rationales), "index": files, "encoder": meta["query_encoder"],
                                                     "fusion": meta.get("fusion"), "subqueries": (meta.get("subqueries") or {}).get("sha256"),
                                                     "reranker": reranker.describe(), "keep": "the whole pool"}, sort_keys=True).encode("utf-8")).hexdigest()
            hits = rerank_all(questions, candidates, reranker, passages, None, a.batch_size, checkpoint, fingerprint, log,
                              queries=texts)
            if mode in UNION_MODES:                                             # the rank of a chunk is the best it has in any query of its source
                ranks = [{c: r for source in best_ranks for c, r in best_ranks[source][i].items()} for i in range(len(questions))]
            else:
                ranks = [{c: r for hits_of_source in lists for r, (c, _) in enumerate(hits_of_source)} for lists in pools]
            meta["rerank"] = {"candidates_per_question": len(candidates[0]) if candidates else 0, "reranker": reranker.describe(),
                              "query": "the rationale, the same text as the retrieval query (the paper's Figure 1; the authors' retriever/rerank.py)",
                              "against": "rationale", "passage": "the chunk text"}
            meta["pool"] = {"kept": "every candidate, best cross-encoder score first, with its rank in its own source's search (0 = best)",
                            "hits_at_k": "the best k by cross-encoder score among the candidates within the first k of their own source: k per "
                                         "source, pooled, re-ranked, k kept, as in the authors' code (main.py --top_k)"}
    else:
        rows, scores = dense_search(matrix, vectors, a.k)
        hits = [[(ids[int(r)], float(s)) for r, s in zip(row, score, strict=True)] for row, score in zip(rows, scores, strict=True)]
    saved = [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6), **({"rank": ranks[n][i]} if ranks else {})} for i, s in h]}
             for n, (q, h) in enumerate(zip(questions, hits, strict=True))]
    sources = dict(Counter(h["id"].split("-")[0] for r in saved for h in select(r["hits"], a.k, bool(ranks))))     # chunk ids start with their source
    out = search_folder(a.data, a.dataset, a.method, model)
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"), saved)
    write_json(os.path.join(out, f"{a.split}.json"),
               {"dataset": a.dataset, "method": a.method, "split": a.split, "k": a.k, "questions": len(questions), "limit": a.limit,
                "query": ("the closed-book reply without its answer lines, and each sub-query of the subqueries run" if mode in SUBQUERY_MODES else
                          "the closed-book reply without its answer lines" if mode in REASONING else "the question text alone"),
                "hits_by_source": sources, "index_files": files, "question_file_sha256": question_sha,
                **({"model": model} if model else {}), **meta})
    if mode in POOLED and os.path.isfile(checkpoint):
        os.remove(checkpoint)                                                   # the search is saved: the checkpoint is not needed any more
    log.info(f"{a.method}: top {a.k} for {len(questions)} {a.split} questions -> {out}; hits by source {sources}")
    return 0


def load_hits(data, dataset, method, split, k, limit=None, results="results", model=None, tau=None):
    """({question id: the chunk ids at k (`select`; after the filter, only the helpful ones)}, retrieval settings) from a retrieve run, which
    must be current and hold the hits of every
    question that will be asked: all of them, or (with `limit`, a check on the first N questions) at least the first N. `model` names whose
    search to read when the search is made from a model's own reasoning (see search_folder). `tau` (a pooled search only) keeps of the k chosen
    passages those whose cross-encoder score, rescaled to 0-1 inside the question, is at least tau (`above_threshold`); the order of the steps is: the k
    best, the threshold, the filter."""
    folder = search_folder(data, dataset, method, model)
    hits_path, meta_path = os.path.join(folder, f"{split}.jsonl"), os.path.join(folder, f"{split}.json")
    if not (os.path.isfile(hits_path) and os.path.isfile(meta_path)):
        raise SystemExit(f"no search results in {folder}: run python -m src.main retrieve --dataset {dataset} --method {method} --split {split} first"
                         + (" with --rationales set to that model's no_retrieval predictions.jsonl" if model else ""))
    meta = read_json(meta_path)
    if meta["dataset"] != dataset:                       # a search of another question set in this folder
        raise SystemExit(f"{meta_path} was made for the {meta['dataset']} questions, not {dataset}")
    components, _ = parse_method(method)
    for c in components:
        committed_index(data, c)                       # every index the search used is still the committed one
    if meta["limit"] is not None and (limit is None or meta["limit"] < limit):
        raise SystemExit(f"{meta_path} is a partial search (--limit {meta['limit']}) and does not cover the questions to ask; "
                         f"run retrieve again with --limit {limit} or more" if limit else
                         f"{meta_path} is a partial search (--limit {meta['limit']}); run retrieve again without --limit")
    problem = search_problem(method, meta, index_report(data), file_sha256(question_file(data, dataset, split)), results)
    if problem:
        raise SystemExit(f"{meta_path} is not current ({problem}); run retrieve again")
    if k > meta["k"]:
        raise SystemExit(f"--k {k} is more than the {meta['k']} hits kept by retrieve; run retrieve with --k {k} or more")
    pooled = bool(meta.get("pool"))
    if tau is not None and not pooled:
        raise SystemExit(f"a score threshold (tau) needs a pooled search re-ranked by the cross-encoder; {method!r} is a plain search whose scores are not the cross-encoder's")
    hits = {}
    for r in read_jsonl(hits_path):
        chosen = select(r["hits"], k, pooled)
        if tau is not None:
            chosen = above_threshold(chosen, tau)
        if is_filtered(method) and any("helpful" not in h for h in chosen):
            raise SystemExit(f"{hits_path}: a passage of {r['id']} at k = {k} was not judged by the filter; run filter-apply again")
        hits[r["id"]] = [h["id"] for h in chosen if h.get("helpful", not is_filtered(method))]
    searched = {q["id"] for q in load_questions(data, dataset, split)[:meta["limit"]]}      # the questions the search was made for
    if set(hits) != searched:
        raise SystemExit(f"{hits_path} does not hold the hits of each of the {len(searched)} questions")
    return hits, {"method": method, "k": k, "hits_sha256": file_sha256(hits_path), "index_files": meta["index_files"],
                  **({"selection": "k per source, pooled, re-ranked, k kept"} if pooled else {}),
                  **({"threshold": {"rule": "of the k kept, the passages whose cross-encoder score rescaled to 0-1 inside the question (best 1, worst 0) is at least tau; "
                                            "the best always stays; applied before the filter", "tau": tau}} if tau is not None else {})}
