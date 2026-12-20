"""The index of the library: one MedCPT and one BGE-small vector per chunk (build-index), and the FAISS flat inner-product indexes with their check against the NumPy search (vector-index-check)."""

import argparse
import ast
import contextlib
import json
import os
import struct
import time

from src.models.embeddings import BGESmall, MedCPT
from src.retrieval.corpus import SOURCES, corpus_inputs, read_chunks
from src.utils import file_sha256, get_logger, locked, read_json, update_json, write_json, write_text


# The dense index of the retrieval corpus: one embedding per chunk, made by the MedCPT article encoder or by BGE-small (src/models/embeddings.py).
#
#   python -m src.main build-index [--encoder medcpt|bge] [--sources textbooks,cpg,pubmed,pmc] [--batch-size 32] [--benchmark N] [--restart]
#
#   data/processed/index/<encoder>/embeddings.npy   one float16 row per chunk (rows × the encoder's dimension), in the order of ids.txt    (git-ignored)
#   data/processed/index/<encoder>/ids.txt          the chunk ids, one per line: the sources in the order given, each in file order
#   data/processed/index/<encoder>/manifest.json    what the two files are made from: encoder, corpus files and their SHA-256
#   data/processed/index/report.json                one section per encoder (committed): the manifest, the rows of each source,
#                                                   the SHA-256 of both files and the speed of the last session
#
# The corpus files must have the SHA-256 that data/processed/corpus/report.json records, so the index is always made from the
# committed corpus. The rows of each source are one range (start, end), so a search can be limited to one source.
#
# The build resumes after a break: the rows already written are kept (a partly written last row is cut off) and encoding goes on
# with the next chunk. A partial index made from other inputs (another corpus or encoder) is never deleted silently: the command
# stops and --restart discards it. --benchmark N encodes N chunks spread evenly over the corpus, prints the speed and the estimated
# time for the whole corpus, and writes nothing.
#
# The matrix is a standard NumPy .npy file (format 1.0), written here with the standard library, so numpy.load(path, mmap_mode="r")
# opens it without reading it all into memory.

ENCODERS = {"medcpt": lambda: MedCPT("article"), "bge": lambda: BGESmall("article")}
DTYPE = "<f2"                                        # float16, little-endian: 2 bytes per number
MAGIC = b"\x93NUMPY\x01\x00"
PROGRESS_EVERY = 50_000


def npy_header(rows, dim):
    """The header of a NumPy format 1.0 file for a (rows, dim) float16 matrix, padded with spaces to a multiple of 64 bytes."""
    text = "{'descr': '%s', 'fortran_order': False, 'shape': (%d, %d), }" % (DTYPE, rows, dim)
    text += " " * (-(len(MAGIC) + 2 + len(text) + 1) % 64) + "\n"
    return MAGIC + struct.pack("<H", len(text)) + text.encode("latin1")


def npy_shape(path):
    """(shape, dtype, offset of the first row) of a NumPy format 1.0 file."""
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise SystemExit(f"{path} is not a NumPy format 1.0 file")
        size = struct.unpack("<H", f.read(2))[0]
        header = ast.literal_eval(f.read(size).decode("latin1"))
    return header["shape"], header["descr"], len(MAGIC) + 2 + size


def row_ranges(data, sources, inputs):
    """(ids in row order, {source: [start, end)}); each source must have the number of chunks its report records."""
    ids, ranges = [], {}
    for source in sources:
        start = len(ids)
        ids.extend(chunk["id"] for _, chunk in read_chunks(data, [source]))
        if len(ids) - start != inputs[source]["chunks"]:
            raise SystemExit(f"{source}: {len(ids) - start} chunks, its report {inputs[source]['chunks']}")
        ranges[source] = [start, len(ids)]
    if len(set(ids)) != len(ids):
        raise SystemExit("two chunks share an id; the index needs unique ids")
    return ids, ranges


def benchmark(data, sources, total, n, encoder, batch_size, log):
    """Encodes about n chunks spread evenly over the corpus (after one untimed warm-up batch); writes nothing."""
    step = max(1, total // n)
    sample = [encoder.document_input(chunk) for i, (_, chunk) in enumerate(read_chunks(data, sources)) if i % step == 0][:n]
    encoder.encode(sample[:batch_size])
    start = time.perf_counter()
    for k in range(0, len(sample), batch_size):
        encoder.encode(sample[k:k + batch_size])
    rate = len(sample) / max(time.perf_counter() - start, 1e-9)
    log.info(f"benchmark: {len(sample)} chunks at {rate:.0f} chunks per second ({encoder.describe()['device']}, batch {batch_size}, "
             f"model commit {encoder.describe()['revision']}); "
             f"the whole corpus ({total:,} chunks) would take about {total / rate / 3600:.1f} hours. Nothing was written.")
    return rate


def rows_written(path, rows, dim):
    """The number of whole rows already in a partial file (a partly written last row is cut off); 0 for a new file."""
    header = npy_header(rows, dim)
    if not os.path.isfile(path) or os.path.getsize(path) < len(header):          # new, or stopped while the header was written
        with open(path, "wb") as f:
            f.write(header)
        return 0
    shape, dtype, offset = npy_shape(path)
    if (tuple(shape), dtype, offset) != ((rows, dim), DTYPE, len(header)):
        raise SystemExit(f"{path} has shape {shape} and type {dtype}, not ({rows}, {dim}) {DTYPE}; run with --restart")
    row_bytes = dim * 2
    done = min((os.path.getsize(path) - offset) // row_bytes, rows)
    with open(path, "r+b") as f:
        f.truncate(offset + done * row_bytes)
    return done


def encode_rows(data, sources, ids, done, encoder, batch_size, path, log):
    """Appends the embeddings of the chunks after the first `done` rows; returns (rows encoded now, seconds)."""
    row_bytes, encoded, batch, start = encoder.dim * 2, 0, [], time.perf_counter()

    def flush(f):
        nonlocal encoded, batch
        block = encoder.encode(batch)
        if len(block) != len(batch) * row_bytes:
            raise SystemExit(f"the encoder returned {len(block)} bytes for {len(batch)} chunks, not {len(batch) * row_bytes}")
        f.write(block)
        f.flush()
        encoded += len(batch)
        batch = []
        if encoded % PROGRESS_EVERY < batch_size:
            rate = encoded / max(time.perf_counter() - start, 1e-9)
            log.info(f"{done + encoded:,} of {len(ids):,} rows; {rate:.0f} per second; about {(len(ids) - done - encoded) / rate / 3600:.1f} hours left")

    with open(path, "ab") as f:
        for i, (_, chunk) in enumerate(read_chunks(data, sources)):
            if i < done:
                continue
            if chunk["id"] != ids[i]:
                raise SystemExit(f"row {i}: chunk {chunk['id']}, expected {ids[i]}; the corpus changed during the build")
            batch.append(encoder.document_input(chunk))
            if len(batch) == batch_size:
                flush(f)
        if batch:
            flush(f)
    return encoded, time.perf_counter() - start


def build_index_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main build-index", description="Index of the corpus: one MedCPT embedding per chunk "
                                 "(data/processed/index/<encoder>/), with its section of data/processed/index/report.json.")
    ap.add_argument("--encoder", default="medcpt", choices=sorted(ENCODERS), help="medcpt (the base paper's retriever) or bge (BGE-small, the general encoder of the hybrid search)")
    ap.add_argument("--sources", default=",".join(SOURCES), help="the corpus sources, in row order (default: textbooks,cpg,pubmed,pmc)")
    ap.add_argument("--batch-size", type=int, default=32, help="chunks encoded together (default 32; lower it if the GPU runs out of memory)")
    ap.add_argument("--benchmark", type=int, metavar="N", help="encode N chunks spread over the corpus, print the speed, write nothing")
    ap.add_argument("--restart", action="store_true", help="discard a partial index made from other inputs and start again")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    log = get_logger("build-index")
    sources = [s.strip() for s in a.sources.split(",") if s.strip()]
    if not sources or any(s not in SOURCES for s in sources):
        raise SystemExit(f"--sources: one or more of {', '.join(SOURCES)}")
    if a.batch_size < 1 or (a.benchmark is not None and a.benchmark < 1):
        raise SystemExit("--batch-size and --benchmark must be at least 1")
    inputs = corpus_inputs(a.data, sources)
    ids, ranges = row_ranges(a.data, sources, inputs)
    encoder = ENCODERS[a.encoder]()
    if a.benchmark is not None:
        benchmark(a.data, sources, len(ids), a.benchmark, encoder, a.batch_size, log)
        return 0
    folder = os.path.join(a.data, "processed", "index", a.encoder)
    with locked(folder):
        write_index(a, folder, sources, inputs, ids, ranges, encoder, log)
    return 0


def write_index(a, folder, sources, inputs, ids, ranges, encoder, log):
    """Encodes the rows that are missing and writes the report (the work of `build-index` once the folder is locked)."""
    paths = {name: os.path.join(folder, name) for name in ("embeddings.npy", "ids.txt", "manifest.json")}
    describe = encoder.describe()
    manifest = {"encoder": {k: v for k, v in describe.items() if k not in ("device", "gpu")}, "sources": sources, "corpus": inputs,
                "rows": len(ids), "dim": encoder.dim, "dtype": f"float16 ({DTYPE})", "row_ranges": ranges}
    earlier = None
    if os.path.isfile(paths["manifest.json"]):
        earlier = read_json(paths["manifest.json"])
    if os.path.isfile(paths["embeddings.npy"]) and earlier != manifest:
        if not a.restart:
            raise SystemExit(f"{folder} holds an index made from other inputs or another encoder; run with --restart to discard it")
        log.info(f"--restart: the index in {folder} is discarded")
        os.remove(paths["embeddings.npy"])
    write_json(paths["manifest.json"], manifest)
    write_text(paths["ids.txt"], "".join(i + "\n" for i in ids))
    done = rows_written(paths["embeddings.npy"], len(ids), encoder.dim)
    log.info(f"{len(ids):,} chunks; {done:,} already encoded; encoding the rest on {describe['device']} in {describe['precision']}")
    encoded, seconds = encode_rows(a.data, sources, ids, done, encoder, a.batch_size, paths["embeddings.npy"], log)
    shape, _, offset = npy_shape(paths["embeddings.npy"])
    if os.path.getsize(paths["embeddings.npy"]) != offset + len(ids) * encoder.dim * 2:
        raise SystemExit(f"{paths['embeddings.npy']} does not hold {len(ids)} whole rows")
    section = {**manifest, "device": describe["device"], "gpu": describe.get("gpu"), "batch_size": a.batch_size,
               "files": {name: {"file": f"processed/index/{a.encoder}/{name}", "sha256": file_sha256(paths[name])}
                         for name in ("embeddings.npy", "ids.txt")},
               "last_session": {"rows_encoded": encoded, "seconds": round(seconds, 1),
                                "rows_per_second": round(encoded / seconds, 1) if encoded and seconds else None}}
    report_path = os.path.join(a.data, "processed", "index", "report.json")
    update_json(report_path, a.encoder, section)
    log.info(f"{a.encoder}: {shape[0]:,} rows of {shape[1]} -> {paths['embeddings.npy']}; report -> {report_path}")


# ===== the FAISS vector index ==============================

# FAISS as the vector index of the library: the same exact inner-product search as `retriever.dense_search`, through a standard tool (free; needs `pip install faiss-cpu`).
#
#   python -m src.main vector-index-check [--queries 500] [--k 32] [--seed 0] [--rebuild] [--data data]
#   python -m src.main retrieve --backend faiss ...        (the search of retrieve; FAISS is the default since 2026-12-19, --backend numpy is the earlier reference search)
#
# An index is a flat index with 16-bit storage and the inner-product measure (faiss IndexScalarQuantizer, QT_fp16, METRIC_INNER_PRODUCT): the embedding files are already stored as
# float16, so nothing is rounded, and the search is exact (every chunk is compared with every query, no approximation, no clustering of the vectors). One index is kept for each
# row range that is searched (each source on its own, or the whole file), saved next to the embeddings in data/processed/index/<encoder>/faiss/ with a small record of the
# embedding file it was made from (its size and time stamp; a changed file makes the index be built again). The files are git-ignored: they can be made again from the embeddings.
# What can differ from the NumPy search: the scores can differ in the last digits (another order of the sums), and when several chunks have exactly the same score at the
# k-th place, FAISS may keep another one than the NumPy search (which keeps the lower row). `vector-index-check` searches both ways with random query vectors made from the
# chunks themselves and reports how many searches give the same chunks in the same order, how many the same set, and the largest score difference.

_CACHE = {}                                   # (matrix path, start, stop) -> the last index used: only one is kept (all eight of a hybrid search are about 10 GB)


def faiss_module():
    """The faiss module, or a plain message when it is not installed."""
    try:
        import faiss
    except ImportError:
        raise SystemExit("faiss is not installed: run  .venv\\Scripts\\python.exe -m pip install faiss-cpu  (or use --backend numpy)") from None
    return faiss


def index_files(matrix_path, start, stop):
    """(index file, record file) of the saved index for the rows start to stop of an embedding file."""
    folder = os.path.join(os.path.dirname(matrix_path), "faiss")
    stem = f"{os.path.splitext(os.path.basename(matrix_path))[0]}_{start}_{stop}"
    return os.path.join(folder, stem + ".index"), os.path.join(folder, stem + ".json")


def matrix_stamp(matrix_path):
    """What identifies the embedding file an index was made from: its size and its time stamp."""
    status = os.stat(matrix_path)
    return {"size": status.st_size, "mtime_ns": status.st_mtime_ns}


def build_index(matrix_path, start, stop, block=100_000):
    """A FAISS flat inner-product index with 16-bit storage over the rows start to stop of the embedding file; row i of the index is row start + i of the file."""
    import numpy as np
    faiss = faiss_module()
    matrix = np.load(matrix_path, mmap_mode="r")
    index = faiss.IndexScalarQuantizer(matrix.shape[1], faiss.ScalarQuantizer.QT_fp16, faiss.METRIC_INNER_PRODUCT)
    for first in range(start, stop, block):
        index.add(np.ascontiguousarray(matrix[first:min(first + block, stop)], dtype=np.float32))
    del matrix
    return index


def load_index(matrix_path, start=0, stop=None, block=100_000, rebuild=False, log=None):
    """The index of the rows start to stop: from memory, else from its saved file when that was made from this embedding file, else built (and saved)."""
    import numpy as np
    faiss = faiss_module()
    rows = np.load(matrix_path, mmap_mode="r").shape[0]
    stop = rows if stop is None else stop
    if not 0 <= start < stop <= rows:
        raise SystemExit(f"rows {start} to {stop} are not inside the {rows} rows of {matrix_path}")
    key = (os.path.abspath(matrix_path), start, stop)
    if key in _CACHE and not rebuild:
        return _CACHE[key]
    _CACHE.clear()                                 # its memory is free before the next index is read
    path, record = index_files(matrix_path, start, stop)
    fresh = False
    if os.path.isfile(path) and os.path.isfile(record) and not rebuild:
        with contextlib.suppress(ValueError), open(record, encoding="utf-8") as f:       # a damaged record: the index is built again
            fresh = json.load(f).get("matrix") == matrix_stamp(matrix_path)
    if fresh:
        index = faiss.read_index(path)
        if log:
            log.info(f"{path}: read ({index.ntotal} rows)")
    else:
        started = time.time()
        index = build_index(matrix_path, start, stop, block)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.isfile(record):
            os.remove(record)                      # the record is written last: an index file without a record (a write that was cut off) is never read
        faiss.write_index(index, path)
        write_json(record, {"matrix": matrix_stamp(matrix_path), "rows": [start, stop], "faiss": faiss.__version__,
                            "type": "IndexScalarQuantizer, QT_fp16, inner product (exact)"})
        if log:
            log.info(f"{path}: built from {stop - start} rows in {time.time() - started:.0f} s ({os.path.getsize(path) / 1e6:.0f} MB)")
    _CACHE[key] = index
    return index


def faiss_search(matrix_path, vectors, k, block=100_000, start=0, stop=None, max_queries=1000):
    """(rows, scores) as `retriever.dense_search`: arrays (queries, min(k, rows searched)) of the k chunks with the largest inner product for each query vector, best first,
    among the rows start to stop; the rows are numbered in the whole embedding file. Within the chunks returned, equal scores are put in the order of the lower row."""
    import numpy as np
    index = load_index(matrix_path, start, stop, block)
    queries = vectors.shape[0]
    if queries > max_queries:
        parts = [faiss_search(matrix_path, vectors[i:i + max_queries], k, block, start, stop, max_queries) for i in range(0, queries, max_queries)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    scores, local = index.search(np.ascontiguousarray(vectors, dtype=np.float32), min(k, index.ntotal))
    rows = local.astype(np.int64) + start
    order = np.lexsort((rows, -scores), axis=1)                    # best score first, the lower row first among equal scores
    return np.take_along_axis(rows, order, 1), np.take_along_axis(scores, order, 1).astype(np.float32)


def comparison(exact, other):
    """(identical, same set, largest score difference) of two searches' (rows, scores) for the same queries: how many queries give the same rows in the same order, how many the
    same rows in any order, and the largest absolute difference between the scores at the same place."""
    import numpy as np
    (rows_a, scores_a), (rows_b, scores_b) = exact, other
    same_order = int((rows_a == rows_b).all(axis=1).sum())
    same_set = int(sum(set(a.tolist()) == set(b.tolist()) for a, b in zip(rows_a, rows_b, strict=True)))
    return same_order, same_set, float(np.abs(scores_a - scores_b).max()) if scores_a.size else 0.0


def vector_index_check_main(argv=None):
    import numpy as np
    ap = argparse.ArgumentParser(prog="python -m src.main vector-index-check", description="Builds the FAISS indexes of the MedCPT index (one for each source) and checks that the "
                                 "FAISS search gives the chunks of the NumPy search (free; the index files are needed, so the laptop).")
    ap.add_argument("--queries", type=int, default=500, help="random query vectors (default 500)")
    ap.add_argument("--k", type=int, default=32, help="chunks per source (default 32)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", default="medcpt", choices=("medcpt", "bge"), help="which embeddings (default medcpt)")
    ap.add_argument("--rebuild", action="store_true", help="build the indexes again although they exist")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.queries < 1 or a.k < 1:
        raise SystemExit("--queries and --k must be at least 1")
    log = get_logger("vector-index-check")
    from src.retrieval import retriever as retrieval
    folder, section = retrieval.committed_index(a.data, a.encoder)
    matrix_path = os.path.join(folder, "embeddings.npy")
    matrix = np.load(matrix_path, mmap_mode="r")
    rng = np.random.default_rng(a.seed)
    pick = rng.integers(0, matrix.shape[0], size=(2, a.queries))
    first, second = np.asarray(matrix[np.sort(pick[0])], np.float32), np.asarray(matrix[np.sort(pick[1])], np.float32)
    vectors = first + second                                           # a mix of two chunks: not a chunk itself, so the ranking is not trivial
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    ranges = section.get("row_ranges") or {"all": [0, matrix.shape[0]]}
    print(f"{a.encoder} index of {matrix.shape[0]} chunks, {matrix.shape[1]} numbers each; {a.queries} random query vectors (a mix of two chunks), the best {a.k} of each source")
    print(f"{'source':10} {'rows':>9} {'built/read':>11} {'MB':>7} {'NumPy s':>9} {'FAISS s':>9} {'same chunks, same order':>24} {'same set':>9} {'largest score difference':>25}")
    total_same = total = 0
    for source, (low, high) in ranges.items():
        started = time.time()
        index = load_index(matrix_path, low, high, rebuild=a.rebuild, log=log)
        prepared = time.time() - started
        path, _ = index_files(matrix_path, low, high)
        t0 = time.time()
        exact = retrieval.dense_search(matrix_path, vectors, a.k, start=low, stop=high)
        t_exact = time.time() - t0
        t0 = time.time()
        fast = faiss_search(matrix_path, vectors, a.k, start=low, stop=high)
        t_fast = time.time() - t0
        same_order, same_set, gap = comparison(exact, fast)
        total_same += same_order
        total += a.queries
        print(f"{source:10} {index.ntotal:>9} {prepared:>10.0f}s {os.path.getsize(path) / 1e6:>7.0f} {t_exact:>9.1f} {t_fast:>9.1f} {same_order:>14} of {a.queries:<6} {same_set:>9} {gap:>25.2e}")
    print(f"the same chunks in the same order for {total_same} of {total} searches"
          + ("" if total_same == total else "; a difference is a tie at the k-th place or a score that differs in the last digits (see the table: same set, largest score difference)"))
    return 0
