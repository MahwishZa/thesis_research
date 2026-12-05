"""Search over the corpus index: the top chunks for a question, by BM25 (words) or MedCPT (meaning).

  python -m src.main retrieve --method bm25|medcpt [--split validation|train] [--k 10] [--limit N]

  data/processed/retrieval/<method>/<split>.jsonl   per question: id and its hits [{id, score}] best first   (git-ignored)
  data/processed/retrieval/<method>/<split>.json    what they are made from: the question file, the index files, k, the query rule

The query is the question text alone (as MedRAG's code does; the options are not searched). Only train and validation can be
searched here: the locked test split is never used to make a choice. Before a search, the index files are checked against the
SHA-256 values of data/processed/index/report.json, so a search always uses the committed index.

BM25 (Robertson and Zaragoza 2009): score(q, d) = sum over the distinct query terms t of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b +
b * len(d) / avg_len)), idf = ln(1 + (N - df + 0.5) / (df + 0.5)), k1 = 1.2, b = 0.75 (Lucene's values). MedCPT: the query encoder's
[CLS] vector (the question cut at 64 tokens) against every chunk vector by inner product, exactly (no approximate index).
Ties go to the lower row, so a search is the same every time."""
import argparse
import heapq
import json
import math
import mmap
import os
import time
from collections import Counter

from src.data.preprocessing import load_questions
from src.models.embeddings import MedCPT
from src.retrieval.indexer import check_arrays, tokenize
from src.utils import file_sha256, get_logger, write_json, write_jsonl

QUERY_ENCODERS = {"medcpt": lambda: MedCPT("query")}
SPLITS = ("validation", "train")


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


def retrieve_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main retrieve", description="Top chunks per question by BM25 or MedCPT "
                                 "(data/processed/retrieval/<method>/<split>.jsonl); free, no model call.")
    ap.add_argument("--method", required=True, choices=["bm25", "medcpt"])
    ap.add_argument("--split", default="validation", choices=SPLITS, help="the test split is never searched here")
    ap.add_argument("--k", type=int, default=10, help="chunks kept per question (default 10)")
    ap.add_argument("--limit", type=int, help="only the first N questions (a quick check; the files then say so)")
    ap.add_argument("--batch-size", type=int, default=32, help="medcpt: questions encoded together")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.k < 1 or (a.limit is not None and a.limit < 1) or a.batch_size < 1:
        raise SystemExit("--k, --limit and --batch-size must be at least 1")
    log = get_logger("retrieve")
    questions = load_questions(a.data, "medqa", a.split)[:a.limit]
    folder, section = committed_index(a.data, a.method)
    texts, meta = [q["question"] for q in questions], {}
    if a.method == "bm25":
        with Bm25(folder) as index:
            ids, found, start = index.ids, [], time.perf_counter()
            for number, text in enumerate(texts, 1):
                found.append(index.search(text, a.k))
                if number % 100 == 0 or number == len(texts):
                    log.info(f"bm25: {number}/{len(texts)} questions searched in {time.perf_counter() - start:.0f} s")
        hits = [[(ids[row], score) for row, score in rows] for rows in found]
    else:
        ids = read_ids(os.path.join(folder, "ids.txt"))
        encoder = QUERY_ENCODERS["medcpt"]()
        vectors = encode_queries(texts, encoder, a.batch_size)
        rows, scores = dense_search(os.path.join(folder, "embeddings.npy"), vectors, a.k)
        hits = [[(ids[int(r)], float(s)) for r, s in zip(row, score)] for row, score in zip(rows, scores)]
        meta = {"query_encoder": encoder.describe()}
    sources = dict(Counter(i.split("-")[0] for h in hits for i, _ in h))      # chunk ids start with their source
    out = os.path.join(a.data, "processed", "retrieval", a.method)
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"),
                [{"id": q["id"], "hits": [{"id": i, "score": round(s, 6)} for i, s in h]} for q, h in zip(questions, hits)])
    write_json(os.path.join(out, f"{a.split}.json"),
               {"method": a.method, "split": a.split, "k": a.k, "questions": len(questions), "limit": a.limit,
                "query": "the question text alone", "hits_by_source": sources, "index_files": {n: f["sha256"] for n, f in section["files"].items()},
                "question_file_sha256": file_sha256(os.path.join(a.data, "processed", "medqa", f"{a.split}.jsonl")), **meta})
    log.info(f"{a.method}: top {a.k} for {len(questions)} {a.split} questions -> {out}; hits by source {sources}")
    return 0
