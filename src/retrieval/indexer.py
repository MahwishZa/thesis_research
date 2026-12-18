"""The dense index of the retrieval corpus: one embedding per chunk, made by the MedCPT article encoder or by BGE-small (src/models/embeddings.py).

  python -m src.main build-index [--encoder medcpt|bge] [--sources textbooks,cpg,pubmed,pmc] [--batch-size 32] [--benchmark N] [--restart]

  data/processed/index/<encoder>/embeddings.npy   one float16 row per chunk (rows × the encoder's dimension), in the order of ids.txt    (git-ignored)
  data/processed/index/<encoder>/ids.txt          the chunk ids, one per line: the sources in the order given, each in file order
  data/processed/index/<encoder>/manifest.json    what the two files are made from: encoder, corpus files and their SHA-256
  data/processed/index/report.json                one section per encoder (committed): the manifest, the rows of each source,
                                                  the SHA-256 of both files and the speed of the last session

The corpus files must have the SHA-256 that data/processed/corpus/report.json records, so the index is always made from the
committed corpus. The rows of each source are one range (start, end), so a search can be limited to one source.

The build resumes after a break: the rows already written are kept (a partly written last row is cut off) and encoding goes on
with the next chunk. A partial index made from other inputs (another corpus or encoder) is never deleted silently: the command
stops and --restart discards it. --benchmark N encodes N chunks spread evenly over the corpus, prints the speed and the estimated
time for the whole corpus, and writes nothing.

The matrix is a standard NumPy .npy file (format 1.0), written here with the standard library, so numpy.load(path, mmap_mode="r")
opens it without reading it all into memory."""
import argparse
import ast
import os
import struct
import time

from src.models.embeddings import BGESmall, MedCPT
from src.retrieval.corpus import SOURCES, corpus_inputs, read_chunks
from src.utils import file_sha256, get_logger, read_json, update_json, write_json, write_text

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
    if not os.path.isfile(path):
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
    os.makedirs(folder, exist_ok=True)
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
    return 0
