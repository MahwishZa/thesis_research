"""Search over the corpus index: the top chunks for a question, by BM25 (words), MedCPT or BGE (meaning), or a fusion of them.

  python -m src.main retrieve --method <method> [--split validation|train|test] [--k 10] [--limit N]
  <method>: bm25 | medcpt | bge, or a fusion "medcpt+bge.rank", "bm25+medcpt+bge.score" (components in the order bm25, medcpt, bge)

  data/processed/retrieval/<method>/<split>.jsonl   per question: id and its hits [{id, score}] best first   (git-ignored)
  data/processed/retrieval/<method>/<split>.json    what they are made from: the question file, the index files, k, the query rule

A fusion reads the saved searches of its components (made first with --k 100, the pool) and needs no index of its own. Fusion rules,
equal weights and nothing tuned: "rank" = reciprocal rank fusion (Cormack, Clarke and Buettcher, SIGIR 2009): a chunk scores the sum
over the components of 1 / (60 + its rank in that component's top 100); "score" = per component the scores of the top 100 are scaled
to 0..1 (min-max, a list with equal scores gives 1), a chunk missing from a component's top 100 gets 0 there, and the scaled scores
are added. Ties go to the smaller chunk id.

The query is the question text alone (as MedRAG's code does; the options are not searched). Every choice is made on train and
validation; the locked test split is searched whole (no --limit), once, only for the retrieval setup already chosen. Before a search, the index files are checked against the
SHA-256 values of data/processed/index/report.json, so a search always uses the committed index.

BM25 (Robertson and Zaragoza 2009): score(q, d) = sum over the distinct query terms t of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b +
b * len(d) / avg_len)), idf = ln(1 + (N - df + 0.5) / (df + 0.5)), k1 = 1.2, b = 0.75 (Lucene's values). MedCPT: the query encoder's
[CLS] vector (the question cut at 64 tokens) against every chunk vector by inner product, exactly (no approximate index).
Ties go to the lower row, so a search is the same every time."""
import argparse
import hashlib
import heapq
import json
import math
import mmap
import os
import time
from collections import Counter

from src.data.preprocessing import load_questions
from src.models.embeddings import DenseEncoder, MedCPT
from src.retrieval.indexer import check_arrays, tokenize
from src.utils import file_sha256, get_logger, read_jsonl, repair_jsonl, write_json, write_jsonl

QUERY_ENCODERS = {"medcpt": lambda: MedCPT("query"), "bge": lambda: DenseEncoder("bge", "query")}
SPLITS = ("validation", "train", "test")
COMPONENTS = ("bm25", "medcpt", "bge")          # the single searches, in the order a fusion name lists them
FUSIONS, POOL, RRF_K = ("rank", "score"), 100, 60


def parse_method(name):
    """(components, mode): (["bm25"], None) for a single search, (["medcpt", "bge"], "rank") for "medcpt+bge.rank"."""
    if name in COMPONENTS:
        return [name], None
    base, _, mode = name.partition(".")
    parts = base.split("+")
    if mode not in FUSIONS or len(parts) < 2 or parts != [c for c in COMPONENTS if c in parts]:
        raise SystemExit(f"{name!r} is not a method: use one of {', '.join(COMPONENTS)}, or a fusion such as medcpt+bge.rank or "
                         f"bm25+medcpt+bge.score (components in the order {'+'.join(COMPONENTS)}; .rank or .score)")
    return parts, mode


def fuse(lists, mode, k):
    """[(chunk id, fused score)] best first, the k best, from the hit lists [(id, score)] of the components (see the module text)."""
    fused = {}
    for hits in lists:
        hits = hits[:POOL]
        if not hits:
            continue
        if mode == "rank":
            for rank, (chunk, _) in enumerate(hits, 1):
                fused[chunk] = fused.get(chunk, 0.0) + 1.0 / (RRF_K + rank)
        else:
            scores = [score for _, score in hits]
            low, high = min(scores), max(scores)
            for chunk, score in hits:
                fused[chunk] = fused.get(chunk, 0.0) + ((score - low) / (high - low) if high > low else 1.0)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:k]


def search_files(index_report, method):
    """{file name: SHA-256} of the index files a search by this method uses (a fusion: those of its components, "<component>/<file>")."""
    components, mode = parse_method(method)
    return {(n if mode is None else f"{c}/{n}"): f["sha256"] for c in components for n, f in index_report[c]["files"].items()}


def search_problem(data, method, split, meta, index_report, question_sha):
    """Why a saved search is not current (text), or None: other questions, another index, or (fusion) other component searches."""
    if meta["question_file_sha256"] != question_sha:
        return "made from other questions"
    try:
        files = search_files(index_report, method)
    except KeyError:
        return "an index it needs is not built"
    if meta["index_files"] != files:
        return "made with another index"
    components, mode = parse_method(method)
    if mode is not None:
        path = lambda c: os.path.join(data, "processed", "retrieval", c, f"{split}.jsonl")      # noqa: E731
        current = {c: file_sha256(path(c)) if os.path.isfile(path(c)) else None for c in components}
        if meta.get("components") != current:
            return "made from other searches of its components"
    return None


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return f.read().splitlines()


class Bm25:
    """A BM25 index written by build-index --encoder bm25. Use it in a with block (it keeps its files open)."""

    def __init__(self, folder):
        check_arrays()
        with open(os.path.join(folder, "manifest.json"), encoding="utf-8") as f:
            self.manifest = json.load(f)
        with open(os.path.join(folder, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.ids = read_ids(os.path.join(folder, "ids.txt"))
        self.k1, self.b, self.rows = self.manifest["k1"], self.manifest["b"], self.manifest["rows"]
        self.files, self.views = [], {}
        try:
            for name, code in (("docs.bin", "I"), ("tfs.bin", "H"), ("lengths.bin", "I")):
                handle = open(os.path.join(folder, name), "rb")      # noqa: SIM115 (closed by close())
                self.files.append(handle)
                self.views[name] = memoryview(mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)).cast(code)
            average = self.manifest["average_length"]
            self.norm = [self.k1 * (1 - self.b + self.b * length / average) for length in self.views["lengths.bin"]]
            if len(self.norm) != self.rows or len(self.ids) != self.rows:
                raise SystemExit(f"{folder}: {len(self.norm)} lengths and {len(self.ids)} ids for {self.rows} rows")
        except BaseException:
            self.close()                                             # never leave the index files open (Windows locks them)
            raise

    def close(self):
        for view in self.views.values():
            mapped = view.obj
            view.release()
            mapped.close()
        for handle in self.files:
            handle.close()
        self.views, self.files = {}, []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def search(self, text, k):
        """[(row, score)] of the k best chunks for the text, best first (ties: the lower row)."""
        docs, tfs, norm, scores = self.views["docs.bin"], self.views["tfs.bin"], self.norm, {}
        for term in set(tokenize(text)):
            entry = self.vocab.get(term)
            if entry is None:
                continue
            start, n = entry
            idf = math.log(1 + (self.rows - n + 0.5) / (n + 0.5))
            weight = idf * (self.k1 + 1)
            for row, tf in zip(docs[start:start + n], tfs[start:start + n]):
                scores[row] = scores.get(row, 0.0) + weight * tf / (tf + norm[row])
        return heapq.nsmallest(k, scores.items(), key=lambda item: (-item[1], item[0]))


def dense_search(matrix_path, vectors, k, block=100_000):
    """(rows, scores): arrays (queries, k) of the k chunks with the largest inner product for each query vector, best first
    (ties: the lower row). The float16 matrix is read in blocks, so it is never in memory whole."""
    import numpy as np
    matrix = np.load(matrix_path, mmap_mode="r")
    queries = vectors.shape[0]
    best_scores, best_rows = np.full((queries, 0), -np.inf, np.float32), np.zeros((queries, 0), np.int64)
    for start in range(0, matrix.shape[0], block):
        part = np.asarray(matrix[start:start + block], dtype=np.float32)
        scores = vectors @ part.T
        take = min(k, scores.shape[1])
        rows = np.argpartition(-scores, take - 1, axis=1)[:, :take]
        chosen = np.take_along_axis(scores, rows, 1)
        edge = chosen.min(axis=1, keepdims=True)
        for q in np.nonzero((scores >= edge).sum(axis=1) > (chosen >= edge).sum(axis=1))[0]:     # a tie at the k-th place:
            rows[q] = np.argsort(-scores[q], kind="stable")[:take]                                 # keep the lower rows
        cand_scores = np.concatenate([best_scores, np.take_along_axis(scores, rows, 1)], axis=1)
        cand_rows = np.concatenate([best_rows, rows + start], axis=1)
        order = np.lexsort((cand_rows, -cand_scores), axis=1)[:, :k]
        best_scores, best_rows = np.take_along_axis(cand_scores, order, 1), np.take_along_axis(cand_rows, order, 1)
    del matrix
    return best_rows, best_scores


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
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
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
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def resume_search(path, key, ids, log):
    """The BM25 hits [(row, score)] already saved in the checkpoint file `path` for the first questions `ids`, so an interrupted search
    goes on where it stopped. The first line names the search (`key`: method, split, k, question file, index files, limit); a checkpoint of
    another search, or whose questions are not the first ones, is started again. A half-written last line is cut. Creates the file."""
    repair_jsonl(path)
    done = []
    if os.path.isfile(path):
        lines = read_jsonl(path)
        if lines and lines[0].get("key") == key:
            rows = lines[1:]
            if [r["id"] for r in rows] == ids[:len(rows)]:
                done = [[(int(row), float(score)) for row, score in r["hits"]] for r in rows]
                if done:
                    log.info(f"bm25: {len(done)} of {len(ids)} questions were already searched; going on from there")
    if not done:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": key}) + "\n")
    return done


def retrieve_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main retrieve", description="Top chunks per question by BM25, MedCPT, BGE or a "
                                 "fusion of them (data/processed/retrieval/<method>/<split>.jsonl); free, no model call.")
    ap.add_argument("--method", required=True, help="bm25, medcpt, bge, or a fusion such as medcpt+bge.rank or bm25+medcpt+bge.score")
    ap.add_argument("--split", default="validation", choices=SPLITS, help="validation (default) for every choice; test is searched whole, once, for the frozen retrieval setup")
    ap.add_argument("--k", type=int, default=10, help="chunks kept per question (default 10; the components of a fusion need 100)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check; the files then say so)")
    ap.add_argument("--batch-size", type=int, default=32, help="medcpt, bge: questions encoded together")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1) or a.batch_size < 1:
        raise SystemExit("--k, --limit and --batch-size must be at least 1")
    if a.split == "test" and a.limit is not None:
        raise SystemExit("--limit is not for the test split: it is searched whole, once")
    components, mode = parse_method(a.method)
    log = get_logger("retrieve")
    questions = load_questions(a.data, "medqa", a.split)[:a.limit]
    question_sha = file_sha256(os.path.join(a.data, "processed", "medqa", f"{a.split}.jsonl"))
    texts, meta = [q["question"] for q in questions], {}
    if mode is not None:
        report, hits_by_component, used = index_report(a.data), [], {}
        for c in components:
            folder = os.path.join(a.data, "processed", "retrieval", c)
            meta_path, hits_path = os.path.join(folder, f"{a.split}.json"), os.path.join(folder, f"{a.split}.jsonl")
            if not (os.path.isfile(meta_path) and os.path.isfile(hits_path)):
                raise SystemExit(f"no {c} search of the {a.split} questions: run retrieve --method {c} --split {a.split} --k {POOL} first")
            with open(meta_path, encoding="utf-8") as f:
                part = json.load(f)
            problem = search_problem(a.data, c, a.split, part, report, question_sha)
            why = problem or ("a partial search (--limit)" if part["limit"] is not None else
                              f"only the top {part['k']} are kept" if part["k"] < POOL else None)
            if why:
                raise SystemExit(f"{meta_path} cannot be fused ({why}): run retrieve --method {c} --split {a.split} --k {POOL} "
                                 "without --limit")
            by_id = {r["id"]: [(h["id"], h["score"]) for h in r["hits"]] for r in read_jsonl(hits_path)}
            if any(q["id"] not in by_id for q in questions):
                raise SystemExit(f"{hits_path} does not hold the hits of every question")
            hits_by_component.append(by_id)
            used[c] = file_sha256(hits_path)
        hits = [fuse([by_id[q["id"]] for by_id in hits_by_component], mode, a.k) for q in questions]
        meta = {"components": used, "fusion": {"mode": mode, "pool": POOL, "rank_constant": RRF_K if mode == "rank" else None}}
        files = search_files(report, a.method)
    elif a.method == "bm25":
        folder, section = committed_index(a.data, a.method)
        files = {n: f["sha256"] for n, f in section["files"].items()}
        partial = os.path.join(a.data, "processed", "retrieval", a.method, f"{a.split}.partial.jsonl")
        key = hashlib.sha256(json.dumps([a.method, a.split, a.k, question_sha, files, a.limit], sort_keys=True).encode("utf-8")).hexdigest()
        found = resume_search(partial, key, [q["id"] for q in questions], log)
        with Bm25(folder) as index:
            ids, start = index.ids, time.perf_counter()
            with open(partial, "a", encoding="utf-8", newline="\n") as save:
                for number, text in enumerate(texts[len(found):], len(found) + 1):
                    rows = index.search(text, a.k)
                    found.append(rows)
                    save.write(json.dumps({"id": questions[number - 1]["id"], "hits": rows}) + "\n")
                    if number % 100 == 0 or number == len(texts):
                        save.flush()
                        log.info(f"bm25: {number}/{len(texts)} questions searched in {time.perf_counter() - start:.0f} s")
        hits = [[(ids[row], score) for row, score in rows] for rows in found]
    else:
        folder, section = committed_index(a.data, a.method)
        ids = read_ids(os.path.join(folder, "ids.txt"))
        encoder = QUERY_ENCODERS[a.method]()
        vectors = encode_queries(texts, encoder, a.batch_size)
        rows, scores = dense_search(os.path.join(folder, "embeddings.npy"), vectors, a.k)
        hits = [[(ids[int(r)], float(s)) for r, s in zip(row, score)] for row, score in zip(rows, scores)]
        meta = {"query_encoder": encoder.describe()}
        files = {n: f["sha256"] for n, f in section["files"].items()}
    sources = dict(Counter(i.split("-")[0] for h in hits for i, _ in h))      # chunk ids start with their source
    out = os.path.join(a.data, "processed", "retrieval", a.method)
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"),
                [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6)} for i, s in h]} for q, h in zip(questions, hits)])
    write_json(os.path.join(out, f"{a.split}.json"),
               {"method": a.method, "split": a.split, "k": a.k, "questions": len(questions), "limit": a.limit,
                "query": "the question text alone", "hits_by_source": sources, "index_files": files,
                "question_file_sha256": question_sha, **meta})
    if a.method == "bm25":
        os.remove(partial)                               # the finished files hold everything; the checkpoint is no longer needed
    log.info(f"{a.method}: top {a.k} for {len(questions)} {a.split} questions -> {out}; hits by source {sources}")
    return 0
