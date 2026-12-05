"""The retrieval corpus, built one source at a time. The base paper (RAG², Sohn et al., NAACL 2025) retrieves from four sources,
in equal numbers ("balanced retrieval"): medical textbooks, clinical practice guidelines (CPG), PubMed abstracts and PMC full
texts. The paper's full corpus (564 GB with its index) does not fit a laptop, so each source is built here in a stated,
reproducible scope, and every source is cut with the same RECURSIVE CHUNKING (the researcher's choice, 2026-12-03):

  --source textbooks  the 18 textbooks of MedQA (Jin et al. 2021; the same book files as the paper's Textbook_128) from the
                      Hugging Face dataset awinml/medqa, config "corpus", at the pinned dataset commit
  --source cpg        the paper's clinical-guideline texts from Self-BioRAG's CPG_128.tar.gz, whole: the archive holds them as
                      one JSON list of 606,785 pieces (CPG_128/CPG_128_Total_Articles.json, already cut there into 128-word
                      windows with a 32-word overlap); each piece is chunked again, so no chunk exceeds the limit. The precomputed
                      embeddings (CPG_128_Total_Embeds.npy and Embeddings/, made in a "medcpt" environment) are not unpacked;
                      every archive member is listed in the report
  --source pubmed     a fixed slice of NCBI's official PubMed baseline: the last --pubmed-files files (default 10) of the 2026
                      baseline, MD5-checked; title and abstract of every citation that has an abstract (each labelled part a
                      paragraph), with PMID, journal, year, MeSH headings and publication types
  (PMC full texts follow once the new address of NCBI's Open Access bulk files is confirmed.)

  raw        data/raw/<source>/ + manifest.json                     (untouched downloads, git-ignored)
  chunks     data/processed/corpus/<source>.jsonl                   (git-ignored: rebuilt by the command, checked by the report)
  report     data/processed/corpus/report.json, one section each    (committed: source, rules, counts, the chunks' SHA-256)

Recursive chunking (the method of LangChain's "recursive character text splitter", Chase 2022, with the size counted in words;
no library): a document is cut at the coarsest boundary that occurs in it (paragraph, then line, sentence, clause "; :", comma,
word), and a piece still longer than MAX_WORDS is cut again at the next finer boundary; then neighbouring pieces are merged up to
MAX_WORDS, and each chunk starts with the last whole pieces of the previous chunk that fit in OVERLAP_WORDS (none when the last
piece is longer). Limits: at most 128 words (the paper's chunk size) with at most 32 words of overlap. Nothing is lost: every word
of a document is in at least one of its chunks.

Every chunk: id, source, doc_id, title, chunk (its number in the document), words, text, and the source's metadata. The text is
cleaned like the questions (NFC, invisible characters removed; no rewording), keeping line and paragraph breaks for the cutting;
the chunk text itself has single spaces. A chunk that repeats an earlier chunk of the same source exactly is removed and counted.

Command: python -m src.main build-corpus --source textbooks|cpg|pubmed"""
import argparse
import gzip
import hashlib
import json
import os
import re
import statistics
import tarfile
import xml.etree.ElementTree as ET
from collections import Counter

from src import utils
from src.data.preprocessing import MEDQA_REPO, MEDQA_REVISION, load_questions
from src.utils import (clean_lines, clean_text, file_digest, file_sha256, get_logger, read_jsonl, update_json, write_json, write_jsonl)

MAX_WORDS, OVERLAP_WORDS = 128, 32
SPLITTERS = (re.compile(r"\n\s*\n"), re.compile(r"\n"), re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])"),
             re.compile(r"(?<=[;:])\s+"), re.compile(r"(?<=,)\s+"), re.compile(r"\s+"))
TEXTBOOKS_FILE = "corpus/train.jsonl"
TEXTBOOKS_SHA256 = {"textbooks": "d2821c564fb0fb514b594b1f25c9893d1113cb43c3ed5cc0e168982a8a529c8f"}   # her download of 2026-12-03
SELFBIORAG = "https://nlp.dmis.korea.edu/projects/selfbiorag-jeong-et-al-2024/data/retriever/"
CPG_URL = SELFBIORAG + "CPG_128.tar.gz"
CPG_SHA256 = "446edb3129967131c82e2129147f57b05f61ca0ef56584012ca39ea25b9327b5"   # her download of 2026-12-03, 4,162,393,666 bytes
PUBMED_BASELINE = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
PUBMED_PREFIX, PUBMED_LAST = "pubmed26n", 1334           # the 2026 baseline: pubmed26n0001 ... pubmed26n1334 (her listing, 2026-12-03)
RULES = [
    "text: cleaned like the questions (Unicode NFC, invisible characters removed; no rewording), line and paragraph breaks kept "
    "for the cutting; chunk texts have single spaces",
    f"chunks: recursive chunking (LangChain's recursive character text splitter, Chase 2022, counted in words): cut at paragraph, "
    f"then line, sentence, clause, comma, word boundaries until every piece has at most {MAX_WORDS} words; neighbouring pieces "
    f"merged up to {MAX_WORDS} words; a chunk starts with the last whole pieces of the previous one that fit in {OVERLAP_WORDS} words",
    "an empty document is skipped; a chunk that repeats an earlier chunk of the same source exactly is removed",
]


def split_recursive(text, max_words=MAX_WORDS, level=0):
    """Pieces of at most max_words words, cut at the coarsest boundary (from `level` on) that occurs in the text; a piece that is
    still too long is cut again at the next finer boundary. Nothing is lost: the pieces, joined, hold every word of the text."""
    text = text.strip()
    if not text:
        return []
    if len(text.split()) <= max_words:
        return [text]
    for i in range(level, len(SPLITTERS)):
        parts = [x.strip() for x in SPLITTERS[i].split(text) if x.strip()]
        if len(parts) > 1:
            return [piece for part in parts for piece in split_recursive(part, max_words, i + 1)]
    return [text]


def merge_pieces(pieces, max_words=MAX_WORDS, overlap_words=OVERLAP_WORDS):
    """Chunks of whole pieces, each of at most max_words words; a chunk starts with the last whole pieces of the one before that fit
    in overlap_words (none when they would not leave room for the next piece)."""
    chunks, cur, size = [], [], 0
    for piece in pieces:
        n = len(piece.split())
        if cur and size + n > max_words:
            chunks.append(" ".join(cur))
            tail, kept = [], 0
            for earlier in reversed(cur):
                m = len(earlier.split())
                if kept + m > overlap_words:
                    break
                tail.insert(0, earlier)
                kept += m
            cur, size = (tail, kept) if kept + n <= max_words else ([], 0)
        cur.append(piece)
        size += n
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_recursive(text, max_words=MAX_WORDS, overlap_words=OVERLAP_WORDS):
    """Recursive chunking of one cleaned text (line breaks kept): its chunks, each with single spaces."""
    return [" ".join(c.split()) for c in merge_pieces(split_recursive(text, max_words), max_words, overlap_words)]


class Chunks:
    """Collects the chunks of one source in order, drops exact repeats and keeps the counts the report needs."""

    def __init__(self, source):
        self.source, self.items, self.seen, self.repeated = source, [], set(), 0

    def add(self, doc_id, number, text, **meta):
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        if digest in self.seen:
            self.repeated += 1
            return False
        self.seen.add(digest)
        self.items.append({"id": f"{self.source}-{doc_id}-{number:05d}", "source": self.source, "doc_id": doc_id,
                           "chunk": number, "words": len(text.split()), **meta, "text": text})
        return True

    def add_document(self, doc_id, text, **meta):
        """Cleans one document and adds its recursive chunks; returns its number of words."""
        text = clean_lines(text)
        for number, chunk in enumerate(chunk_recursive(text)):
            self.add(doc_id, number, chunk, **meta)
        return len(text.split())


def chunk_books(books):
    """(chunks, facts per book) for rows {doc_id, title, text}, in the order given."""
    chunks, facts = Chunks("textbook"), {}
    for book in books:
        before, repeated = len(chunks.items), chunks.repeated
        words = chunks.add_document(book["doc_id"], book.get("text") or "", title=book.get("title"))
        facts[book["doc_id"]] = {"title": book.get("title"), "words": words, "chunks": len(chunks.items) - before,
                                 "repeated_chunks_removed": chunks.repeated - repeated}
    return chunks.items, facts


def selfbiorag_articles(path, members):
    """(file, number, text) of every chunk in the text files of a Self-BioRAG archive, read as a stream (nothing is unpacked to
    disk). A text file is a .json member outside Embeddings/ (Articles/*.json in PubMed_128, CPG_128_Total_Articles.json in
    CPG_128), holding a JSON list of chunk strings. `members` collects (name, size) of every member."""
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            members.append((member.name, member.size))
            if member.isfile() and member.name.endswith(".json") and "/Embeddings/" not in member.name:
                items = json.load(archive.extractfile(member))
                if not isinstance(items, list) or not all(isinstance(t, str) for t in items):
                    raise SystemExit(f"{member.name}: not a JSON list of strings; the reader must be adapted before use")
                stem = os.path.splitext(os.path.basename(member.name))[0]
                for number, text in enumerate(items):
                    yield stem, number, text


def pubmed_articles(path):
    """{pmid, title, abstract, journal, year, mesh, publication_types, language} for every citation of one baseline file."""
    with gzip.open(path, "rb") as f:
        for _, el in ET.iterparse(f, events=("end",)):
            if el.tag != "PubmedArticle":
                continue
            art = el.find("MedlineCitation/Article")
            text = lambda node: clean_text("".join(node.itertext())) if node is not None else ""      # noqa: E731
            parts = []
            for a in (art.findall("Abstract/AbstractText") if art is not None else []):
                body = text(a)
                parts.append(f"{a.get('Label').capitalize()}: {body}" if a.get("Label") and body else body)
            year = el.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/Year") or \
                (el.findtext("MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
            yield {"pmid": el.findtext("MedlineCitation/PMID"), "title": text(art.find("ArticleTitle") if art is not None else None),
                   "abstract": "\n\n".join(p for p in parts if p), "journal": text(el.find("MedlineCitation/Article/Journal/Title")),
                   "year": year or None, "language": el.findtext("MedlineCitation/Article/Language"),
                   "mesh": [text(d) for d in el.findall("MedlineCitation/MeshHeadingList/MeshHeading/DescriptorName")],
                   "publication_types": [text(t) for t in el.findall("MedlineCitation/Article/PublicationTypeList/PublicationType")]}
            el.clear()


def word_summary(chunks):
    sizes = [c["words"] for c in chunks]
    return {"min": min(sizes), "median": statistics.median(sizes), "max": max(sizes),
            "under_32_words": sum(1 for n in sizes if n < 32)} if sizes else {}


def build_textbooks(a, log):
    paths, manifest = utils.hf_download(os.path.join(a.data, "raw", "textbooks"), MEDQA_REPO, "corpus", MEDQA_REVISION,
                                        pick_textbooks, ["textbooks"], TEXTBOOKS_SHA256, a.refresh, log)
    books = read_jsonl(paths["textbooks"])
    chunks, facts = chunk_books(books)
    return chunks, {"source": {"repo": MEDQA_REPO, "config": "corpus", "revision": manifest["revision"], "raw_files": manifest["files"]},
                    "rules": RULES, "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, "books": len(books),
                    "empty_books": [d for d, f in facts.items() if f["words"] == 0], "chunks": len(chunks),
                    "words_in_books": sum(f["words"] for f in facts.values()), "chunk_words_summary": word_summary(chunks),
                    "repeated_chunks_removed": sum(f["repeated_chunks_removed"] for f in facts.values()), "per_book": facts}


def build_cpg(a, log):
    path, entry = utils.url_download(os.path.join(a.data, "raw", "cpg"), CPG_URL, CPG_SHA256, a.refresh, log)
    chunks, members, per_file, empty, pieces = Chunks("cpg"), [], Counter(), 0, 0
    for stem, number, text in selfbiorag_articles(path, members):
        pieces += 1
        parts = chunk_recursive(clean_lines(text))
        if not parts:
            empty += 1
            continue
        for k, part in enumerate(parts):
            per_file[stem] += chunks.add(f"{stem}-{number:07d}", k, part)
    if not pieces:
        raise SystemExit(f"{path}: no text file (a .json list of chunks outside Embeddings/) in the archive; nothing was written")
    return chunks.items, {"source": {"url": CPG_URL, "raw_file": entry, "note": "the base paper's guideline texts (Self-BioRAG CPG_128)"},
                          "rules": RULES, "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, "pieces_in_archive": pieces,
                          "chunks": len(chunks.items), "empty_pieces_skipped": empty,
                          "repeated_chunks_removed": chunks.repeated, "chunk_words_summary": word_summary(chunks.items),
                          "per_file": dict(per_file), "archive_members": [{"name": n, "bytes": s} for n, s in members]}


def build_pubmed(a, log):
    names = [f"{PUBMED_PREFIX}{n:04d}.xml.gz" for n in range(PUBMED_LAST - a.pubmed_files + 1, PUBMED_LAST + 1)]
    folder, chunks, files, counts = os.path.join(a.data, "raw", "pubmed"), Chunks("pubmed"), {}, Counter()
    languages, years, seen = Counter(), Counter(), set()
    for name in names:
        path, entry = utils.url_download(folder, PUBMED_BASELINE + name, None, a.refresh, log)
        expected = re.search(r"[0-9a-f]{32}", utils.http_text(PUBMED_BASELINE + name + ".md5")).group(0)
        if file_digest(path, "md5") != expected:
            raise SystemExit(f"{name}: its MD5 differs from NCBI's {name}.md5; delete it and run again")
        files[name] = {**entry, "md5": expected}
        for art in pubmed_articles(path):
            counts["citations"] += 1
            if not art["pmid"] or art["pmid"] in seen:
                counts["repeated_pmid_skipped"] += 1
                continue
            seen.add(art["pmid"])
            if not art["abstract"]:
                counts["without_abstract_skipped"] += 1
                continue
            counts["with_abstract"] += 1
            languages[art["language"]] += 1
            years[art["year"]] += 1
            meta = {"title": art["title"], "pmid": art["pmid"], "journal": art["journal"], "year": art["year"], "mesh": art["mesh"],
                    "publication_types": art["publication_types"]}
            chunks.add_document(art["pmid"], f"{art['title']}\n\n{art['abstract']}", **meta)
        log.info(f"{name}: {counts['with_abstract']} abstracts so far, {len(chunks.items)} chunks")
    return chunks.items, {"source": {"url": PUBMED_BASELINE, "files": files,
                                     "scope": f"the last {a.pubmed_files} files of the 2026 baseline ({names[0]} to {names[-1]})"},
                          "rules": RULES + ["pubmed: title and abstract, each a paragraph (labelled parts as 'Label: text'); citations without an "
                                            "abstract skipped; a PMID seen before skipped"],
                          "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, **dict(counts), "chunks": len(chunks.items),
                          "repeated_chunks_removed": chunks.repeated, "chunk_words_summary": word_summary(chunks.items),
                          "languages": dict(languages.most_common()), "years": dict(sorted(years.items(), key=lambda kv: str(kv[0])))}


def pick_textbooks(names, revision):
    if TEXTBOOKS_FILE not in names:
        raise SystemExit(f"{MEDQA_REPO}@{revision[:12]}: no {TEXTBOOKS_FILE}")
    return {"textbooks": TEXTBOOKS_FILE}


BUILDERS = {"textbooks": build_textbooks, "cpg": build_cpg, "pubmed": build_pubmed}


SOURCES = ("textbooks", "cpg", "pubmed")             # the sources of the corpus, in the order of the index rows


def corpus_inputs(data, sources):
    """{source: {file, sha256, chunks}} of the chunk files, checked against data/processed/corpus/report.json."""
    report_path = os.path.join(data, "processed", "corpus", "report.json")
    if not os.path.isfile(report_path):
        raise SystemExit(f"{report_path} is not there: build the corpus first (python -m src.main build-corpus)")
    with open(report_path, encoding="utf-8") as f:
        report = json.load(f)
    inputs = {}
    for source in sources:
        path = os.path.join(data, "processed", "corpus", f"{source}.jsonl")
        if source not in report or not os.path.isfile(path):
            raise SystemExit(f"{source}: no chunks or no report section; run python -m src.main build-corpus --source {source}")
        sha = file_sha256(path)
        if sha != report[source]["sha256"]:
            raise SystemExit(f"{path} differs from its corpus report (SHA-256); rebuild it with build-corpus --source {source}")
        inputs[source] = {"file": f"processed/corpus/{source}.jsonl", "sha256": sha, "chunks": report[source]["chunks"]}
    return inputs


def chunks_of(data, sources):
    """(source, chunk) for every chunk, in the order of the rows."""
    for source in sources:
        with open(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield source, json.loads(line)


def read_chunks(data, sources):
    """(source, chunk) for every chunk of the corpus files, source by source, in file order."""
    for source in sources:
        with open(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield source, json.loads(line)


LEAK_WORDS = 12
WORDS = re.compile(r"\w+")


def check_leakage(data, splits, sources, n=LEAK_WORDS):
    """Which questions have a run of n consecutive words (lower-case words and digits) that also occurs in a corpus chunk?
    Returns {split: facts} with counts and question ids only: a question's text is never written."""
    index, shingles, ids = {}, {}, {}
    for split in splits:
        for q in load_questions(data, "medqa", split):
            words = WORDS.findall(q["question"].lower())
            keys = {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
            ids[q["id"]], shingles[q["id"]] = split, keys
            for key in keys:
                index.setdefault(key, []).append(q["id"])
    found = {qid: {} for qid in ids}                      # question id -> {source: matched run starts}
    for source, chunk in read_chunks(data, sources):
        words = WORDS.findall(chunk["text"].lower())
        for i in range(len(words) - n + 1):
            for qid in index.get(tuple(words[i:i + n]), ()):
                found[qid].setdefault(source, set()).add(tuple(words[i:i + n]))
    facts = {}
    for split in splits:
        mine = [qid for qid in ids if ids[qid] == split]
        short = [qid for qid in mine if not shingles[qid]]
        hit = [qid for qid in mine if found[qid]]
        half = [qid for qid in hit if len(set().union(*found[qid].values())) * 2 >= len(shingles[qid])]
        facts[split] = {"questions": len(mine), f"shorter_than_{n}_words": len(short), "with_a_shared_run": len(hit),
                        "with_half_of_their_runs_shared": len(half),
                        "by_source": {s: sum(1 for qid in hit if s in found[qid]) for s in sources},
                        "first_ids_with_a_shared_run": hit[:20], "first_ids_with_half_shared": half[:20]}
    return facts


def check_leakage_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main check-leakage", description="Do question texts occur in the corpus? "
                                 "Writes data/processed/corpus/leakage.json (counts and question ids only); free, no model call.")
    ap.add_argument("--words", type=int, default=LEAK_WORDS, help="length of the shared run of words (default 12)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.words < 1:
        raise SystemExit("--words must be at least 1")
    log = get_logger("check-leakage")
    splits, sources = ("train", "validation", "test"), ("textbooks", "cpg", "pubmed")
    inputs = corpus_inputs(a.data, sources)
    facts = check_leakage(a.data, splits, sources, a.words)
    questions = {s: file_sha256(os.path.join(a.data, "processed", "medqa", f"{s}.jsonl")) for s in splits}
    write_json(os.path.join(a.data, "processed", "corpus", "leakage.json"),
               {"rule": f"a question is flagged when {a.words} consecutive lower-case words of its text also occur in a corpus chunk",
                "words": a.words, "corpus": {s: i["sha256"] for s, i in inputs.items()}, "question_files": questions, "splits": facts})
    for split, f in facts.items():
        log.info(f"{split}: {f['with_a_shared_run']} of {f['questions']} questions share a run of {a.words} words with the corpus "
                 f"({f['with_half_of_their_runs_shared']} share half or more of their runs); by source {f['by_source']}")
    return 0


def build_corpus_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main build-corpus", description="One source of the retrieval corpus, in chunks "
                                 "(data/processed/corpus/<source>.jsonl) with its section of data/processed/corpus/report.json.")
    ap.add_argument("--source", default="textbooks", choices=sorted(BUILDERS))
    ap.add_argument("--pubmed-files", type=int, default=10, help="pubmed: how many of the last baseline files (default 10)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--refresh", action="store_true", help="download again even when the raw files are there")
    a = ap.parse_args(argv)
    log = get_logger("build-corpus")
    chunks, facts = BUILDERS[a.source](a, log)
    out = os.path.join(a.data, "processed", "corpus", f"{a.source}.jsonl")
    write_jsonl(out, chunks)
    facts.update({"file": f"processed/corpus/{a.source}.jsonl", "sha256": file_sha256(out),
                  "ids_unique": len({c["id"] for c in chunks}) == len(chunks)})
    update_json(os.path.join(a.data, "processed", "corpus", "report.json"), a.source, facts)
    log.info(f"{a.source}: {len(chunks)} chunks -> {out}")
    return 0
