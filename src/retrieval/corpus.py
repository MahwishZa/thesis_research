"""The retrieval corpus, built one source at a time (stage 2, standard RAG). The base paper (RAG², Sohn et al., NAACL 2025) retrieves
from PubMed abstracts, PMC full texts, clinical practice guidelines and 18 medical textbooks, cut into chunks of 128 words with a
32-word overlap (the Self-BioRAG corpus it uses; Self-BioRAG README).

Source built here: the 18 textbooks of MedQA (Jin et al. 2021), as published in the Hugging Face dataset awinml/medqa, config
"corpus" (one row per book: doc_id, title, source_filename, text), at the same pinned dataset commit as the MedQA questions.

  raw        data/raw/textbooks/corpus/train.jsonl + manifest.json  (untouched, git-ignored)
  chunks     data/processed/corpus/textbooks.jsonl                   (git-ignored: rebuilt by the command, checked by report.json)
  report     data/processed/corpus/report.json                       (committed: source, rules, counts per book, the chunks' SHA-256)

Each chunk: id, source, doc_id, title, chunk (its number in the book), word_start, word_end, words, text.
Rules: the book's text is cleaned like the questions (NFC, invisible characters removed, whitespace collapsed; no rewording), split
on whitespace into words, and cut into windows of 128 words that start every 96 words, so neighbours share 32 words; the last
window of a book may be shorter. An empty book is skipped and reported; a chunk whose text repeats an earlier chunk exactly is
removed and counted.

Command: python -m src.main build-corpus"""
import argparse
import hashlib
import os

from src import utils
from src.data.preprocessing import MEDQA_REPO, MEDQA_REVISION
from src.utils import clean_text, file_sha256, get_logger, read_jsonl, write_json, write_jsonl

CHUNK_WORDS, OVERLAP = 128, 32
TEXTBOOKS_FILE = "corpus/train.jsonl"
TEXTBOOKS_SHA256 = {"textbooks": "d2821c564fb0fb514b594b1f25c9893d1113cb43c3ed5cc0e168982a8a529c8f"}   # her download of 2026-12-03
RULES = [
    "text: cleaned like the questions (Unicode NFC, invisible characters removed, every run of whitespace replaced by one space)",
    f"chunks: {CHUNK_WORDS} words, a new chunk every {CHUNK_WORDS - OVERLAP} words ({OVERLAP} words shared by neighbours), as in "
    "the base paper's corpus (Self-BioRAG); words are the whitespace-separated pieces of the cleaned text",
    "the last chunk of a book may be shorter; an empty book is skipped; a chunk that repeats an earlier chunk exactly is removed",
]


def windows(n, size=CHUNK_WORDS, overlap=OVERLAP):
    """[(start, end), ...] word positions of the chunks of a text of n words; every word is in at least one chunk."""
    if n == 0:
        return []
    step = size - overlap
    return [(start, min(start + size, n)) for start in range(0, max(n - overlap, 1), step)]


def chunk_books(books):
    """(chunks, facts per book) for rows {doc_id, title, text}, in the order given."""
    chunks, facts, seen = [], {}, set()
    for book in books:
        words = clean_text(book.get("text") or "").split()
        kept, repeated = 0, 0
        for number, (start, end) in enumerate(windows(len(words))):
            text = " ".join(words[start:end])
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if digest in seen:
                repeated += 1
                continue
            seen.add(digest)
            chunks.append({"id": f"textbook-{book['doc_id']}-{number:05d}", "source": "textbooks", "doc_id": book["doc_id"],
                           "title": book.get("title"), "chunk": number, "word_start": start, "word_end": end, "words": end - start,
                           "text": text})
            kept += 1
        facts[book["doc_id"]] = {"title": book.get("title"), "words": len(words), "chunks": kept, "repeated_chunks_removed": repeated}
    return chunks, facts


def pick_textbooks(names, revision):
    if TEXTBOOKS_FILE not in names:
        raise SystemExit(f"{MEDQA_REPO}@{revision[:12]}: no {TEXTBOOKS_FILE}")
    return {"textbooks": TEXTBOOKS_FILE}


def build_corpus_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main build-corpus", description="The textbook corpus: MedQA's 18 textbooks in "
                                 "chunks of 128 words with a 32-word overlap (data/processed/corpus/textbooks.jsonl and report.json).")
    ap.add_argument("--data", default="data")
    ap.add_argument("--refresh", action="store_true", help="download again even when the raw file is there")
    a = ap.parse_args(argv)
    log = get_logger("build-corpus")
    paths, manifest = utils.hf_download(os.path.join(a.data, "raw", "textbooks"), MEDQA_REPO, "corpus", MEDQA_REVISION,
                                        pick_textbooks, ["textbooks"], TEXTBOOKS_SHA256, a.refresh, log)
    books = read_jsonl(paths["textbooks"])
    chunks, facts = chunk_books(books)
    empty = [doc for doc, f in facts.items() if f["words"] == 0]
    out = os.path.join(a.data, "processed", "corpus", "textbooks.jsonl")
    write_jsonl(out, chunks)
    sizes = [c["words"] for c in chunks]
    write_json(os.path.join(a.data, "processed", "corpus", "report.json"), {"textbooks": {
        "source": {"repo": MEDQA_REPO, "config": "corpus", "revision": manifest["revision"], "raw_files": manifest["files"]},
        "rules": RULES, "chunk_words": CHUNK_WORDS, "overlap_words": OVERLAP, "books": len(books), "empty_books": empty,
        "chunks": len(chunks), "words_in_books": sum(f["words"] for f in facts.values()),
        "chunk_words_counts": {"full": sum(1 for n in sizes if n == CHUNK_WORDS), "shorter": sum(1 for n in sizes if n < CHUNK_WORDS)},
        "repeated_chunks_removed": sum(f["repeated_chunks_removed"] for f in facts.values()),
        "per_book": facts, "file": "processed/corpus/textbooks.jsonl", "sha256": file_sha256(out),
        "ids_unique": len({c["id"] for c in chunks}) == len(chunks)}})
    log.info(f"{len(books)} books -> {len(chunks)} chunks -> {out} (empty books: {len(empty)})")
    return 0
