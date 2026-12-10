"""The retrieval corpus, built one source at a time. The base paper (RAG², Sohn et al., NAACL 2025) retrieves from four sources,
in equal numbers ("balanced retrieval"): medical textbooks, clinical practice guidelines (CPG), PubMed abstracts and PMC full
texts. The paper's full corpus (116.7 M chunks, 564 GB with its index) does not fit a laptop, so each source is built here in a
stated, reproducible scope, and every source is cut like the paper's (and Self-BioRAG's, whose chunks it uses): a SLIDING WINDOW of
128 words that moves 96 words at a time, so neighbouring chunks share 32 words (researcher, 2026-12-07: "as in the base paper, as
realistically as possible"; this replaced the recursive chunking chosen on 2026-12-03):

  --source textbooks  the 18 textbooks of MedQA (Jin et al. 2021; the same book files as the paper's Textbook_128) from the
                      Hugging Face dataset awinml/medqa, config "corpus", at the pinned dataset commit, cut by the sliding window
  --source cpg        the paper's clinical-guideline chunks from Self-BioRAG's CPG_128.tar.gz, UNCHANGED: the archive holds them as
                      one JSON list of 606,785 chunks (CPG_128/CPG_128_Total_Articles.json, cut there into 128-word windows with a
                      32-word overlap); each is kept as one chunk. The precomputed embeddings (CPG_128_Total_Embeds.npy and
                      Embeddings/) are not unpacked; every archive member is listed in the report
  --source pubmed     a sample of NCBI's official PubMed baseline spread evenly over the whole 2026 baseline (every n-th file,
                      --pubmed-files files in all, default 20), MD5-checked; "Title. Abstract" of every citation that has an
                      abstract, cut by the sliding window, with PMID, journal, year, MeSH headings and publication types
  --source pmc        open-access full texts from NCBI's PMC bucket on AWS (s3://pmc-oa-opendata, read over HTTPS): --pmc-articles
                      article versions (default 12,000) spread evenly over the accession numbers, all eligible ones kept; each article's plain text, its
                      MD5 checked against the one in its JSON; the journal and article information, the tables and the reference
                      list are dropped; articles that are retracted, scans of old print journals (OCR), not English or under 100
                      words are skipped. Raw: data/raw/pmc/articles.jsonl (a break is resumed by running again)

  raw        data/raw/<source>/ + manifest.json                     (untouched downloads, git-ignored)
  chunks     data/processed/corpus/<source>.jsonl                   (git-ignored: rebuilt by the command, checked by the report)
  report     data/processed/corpus/report.json, one section each    (committed: source, rules, counts, the chunks' SHA-256)

Sliding window: the cleaned text is split into words; chunk i holds words 96 i to 96 i + 128, and the last chunk is the first one
that reaches the end of the document, so the last chunk may be shorter and nothing is lost. A document of at most 128 words is one
chunk.

Every chunk: id, source, doc_id, title, chunk (its number in the document), words, text, and the source's metadata. The text is
cleaned like the questions (NFC, invisible characters removed, whitespace collapsed; no rewording). A chunk that repeats an
earlier chunk of the same source exactly is removed and counted.

Command: python -m src.main build-corpus --source textbooks|cpg|pubmed"""
import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import tarfile
import urllib.error
import xml.etree.ElementTree as ET
from collections import Counter

from src import utils
from src.data.preprocessing import MEDQA_REPO, MEDQA_REVISION, load_questions
from src.utils import (clean_text, file_digest, file_sha256, get_logger, read_json, read_jsonl, repair_jsonl, update_json, write_json,
                       write_jsonl)

MAX_WORDS, OVERLAP_WORDS = 128, 32
WINDOW_STEP = MAX_WORDS - OVERLAP_WORDS
TEXTBOOKS_FILE = "corpus/train.jsonl"
TEXTBOOKS_SHA256 = {"textbooks": "d2821c564fb0fb514b594b1f25c9893d1113cb43c3ed5cc0e168982a8a529c8f"}   # her download of 2026-12-03
SELFBIORAG = "https://nlp.dmis.korea.edu/projects/selfbiorag-jeong-et-al-2024/data/retriever/"
CPG_URL = SELFBIORAG + "CPG_128.tar.gz"
CPG_SHA256 = "446edb3129967131c82e2129147f57b05f61ca0ef56584012ca39ea25b9327b5"   # her download of 2026-12-03, 4,162,393,666 bytes
PUBMED_BASELINE = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
PUBMED_PREFIX, PUBMED_LAST = "pubmed26n", 1334           # the 2026 baseline: pubmed26n0001 ... pubmed26n1334 (her listing, 2026-12-03)
RULES = [
    "text: cleaned like the questions (Unicode NFC, invisible characters removed, whitespace collapsed; no rewording)",
    f"chunks: a sliding window of {MAX_WORDS} words that moves {WINDOW_STEP} words at a time (overlap {OVERLAP_WORDS} words), as in the base paper "
    "(Self-BioRAG's chunks); the last window is the first that reaches the end of the document",
    "an empty document is skipped; a chunk that repeats an earlier chunk of the same source exactly is removed",
]


def chunk_windows(text, max_words=MAX_WORDS, overlap_words=OVERLAP_WORDS):
    """The sliding-window chunks of one cleaned text: max_words words, moving max_words - overlap_words at a time; the last chunk is
    the first that reaches the end (it may be shorter). An empty text gives none."""
    words, step = text.split(), max_words - overlap_words
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return chunks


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
        """Cleans one document and adds its sliding-window chunks; returns its number of words."""
        text = clean_text(text)
        for number, chunk in enumerate(chunk_windows(text)):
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
        text = clean_text(text)
        if not text:
            empty += 1
            continue
        per_file[stem] += chunks.add(f"{stem}-{number:07d}", 0, text)
    if not pieces:
        raise SystemExit(f"{path}: no text file (a .json list of chunks outside Embeddings/) in the archive; nothing was written")
    return chunks.items, {"source": {"url": CPG_URL, "raw_file": entry, "note": "the base paper's guideline texts (Self-BioRAG CPG_128)"},
                          "rules": RULES, "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, "pieces_in_archive": pieces,
                          "chunks": len(chunks.items), "empty_pieces_skipped": empty,
                          "repeated_chunks_removed": chunks.repeated, "chunk_words_summary": word_summary(chunks.items),
                          "per_file": dict(per_file), "archive_members": [{"name": n, "bytes": s} for n, s in members]}


def spread_files(last, count):
    """`count` distinct file numbers in 1..last, spread evenly (the middle of each of `count` equal parts of the baseline)."""
    if not 1 <= count <= last:
        raise SystemExit(f"--pubmed-files must be between 1 and {last}")
    return [(2 * i + 1) * last // (2 * count) + 1 for i in range(count)]


def title_and_text(title, text):
    """The text of a PubMed citation or PMC article as Self-BioRAG's chunks start: "Title. Text"."""
    title = title.strip()
    return f"{title if title[-1:] in '.?!' else title + '.'} {text}".strip() if title else text


def build_pubmed(a, log):
    names = [f"{PUBMED_PREFIX}{n:04d}.xml.gz" for n in spread_files(PUBMED_LAST, a.pubmed_files)]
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
            chunks.add_document(art["pmid"], title_and_text(art["title"], art["abstract"]), **meta)
        log.info(f"{name}: {counts['with_abstract']} abstracts so far, {len(chunks.items)} chunks")
    return chunks.items, {"source": {"url": PUBMED_BASELINE, "files": files,
                                     "scope": f"{a.pubmed_files} files spread evenly over the 2026 baseline ({names[0]} to {names[-1]} of {PUBMED_LAST})"},
                          "rules": RULES + ["pubmed: 'Title. Abstract' (labelled parts as 'Label: text'); citations without an "
                                            "abstract skipped; a PMID seen before skipped"],
                          "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, **dict(counts), "chunks": len(chunks.items),
                          "repeated_chunks_removed": chunks.repeated, "chunk_words_summary": word_summary(chunks.items),
                          "languages": dict(languages.most_common()), "years": dict(sorted(years.items(), key=lambda kv: str(kv[0])))}


PMC_BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
PMC_ID_MAX = 14_000_000            # PMC accession numbers run to about 13.5 million (an article with 13,100,000 exists; ◻ the exact end)
PMC_TAKE, PMC_WORKERS, PMC_MIN_WORDS, PMC_MIN_REFERENCES = 5, 8, 100, 5
PMC_KEEP = ("pmcid", "version", "pmid", "doi", "title", "citation", "is_pmc_openaccess", "is_manuscript", "is_historical_ocr",
            "is_retracted", "license_code", "text_url")
S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
PMC_PREFIX = re.compile(r"PMC\d+\.\d+")
PMC_RULE = re.compile(r"^.{0,2}={30}.{0,2}$", re.M)          # a line of 30 "=" (the text files wrap it in control characters at times)
REFERENCE_HEADINGS = frozenset(("references", "reference list", "literature cited", "bibliography", "works cited", "references and notes"))
REFERENCE_LINE = re.compile(r"^(?:\d{1,3}[.)]?\s+)?[A-Z][\w'’-]+(?: [\w'’-]+){0,2} [A-Z]{1,3}\b.*\b(?:19|20)\d{2}\b")   # "Surname AB ... 2004"
ENGLISH_WORDS = frozenset(["the", "of", "and", "in", "to", "a", "is", "for", "with", "that", "was", "as", "were", "are", "by", "on"])


def pmc_candidates(articles):
    """The article versions to try (one per article), in a fixed order: the bucket is asked for PMC_TAKE consecutive article folders after each of
    ceil(articles / PMC_TAKE) accession numbers spread evenly from 1 to PMC_ID_MAX, so the sample covers every period."""
    probes = math.ceil(articles / PMC_TAKE)

    def probe(i):
        number = (2 * i + 1) * PMC_ID_MAX // (2 * probes) + 1
        root = ET.fromstring(utils.http_bytes(f"{PMC_BUCKET}?list-type=2&delimiter=/&max-keys={PMC_TAKE}&start-after=PMC{number}.1/"))
        return [el.findtext(f"{S3}Prefix", "").rstrip("/") for el in root.iter(f"{S3}CommonPrefixes")]
    with concurrent.futures.ThreadPoolExecutor(PMC_WORKERS) as pool:
        found = [key for keys in pool.map(probe, range(probes)) for key in keys if PMC_PREFIX.fullmatch(key)]
    first_version = {}
    for key in found:
        first_version.setdefault(key.split(".")[0], key)            # PMC123.1 and PMC123.2 are one article: the first is kept
    return list(first_version.values())


def pmc_article(key):
    """(raw record, None) of one article version, or (None, why it was skipped). Only open-access versions that are not retracted
    and not scans of old print journals (OCR) are taken; the text file must match the MD5 in the article's JSON."""
    try:
        meta = json.loads(utils.http_bytes(f"{PMC_BUCKET}{key}/{key}.json"))
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None, "no_json"
        raise
    for flag, why, wanted in (("is_pmc_openaccess", "not_open_access", True), ("is_retracted", "retracted", False),
                              ("is_historical_ocr", "historical_ocr_scan", False)):
        if bool(meta.get(flag)) != wanted:
            return None, why
    digest = re.search(r"md5=([0-9a-f]{32})", meta.get("text_url") or "")
    if not digest:
        return None, "no_text_file"
    data = utils.http_bytes(f"{PMC_BUCKET}{key}/{key}.txt")
    if hashlib.md5(data).hexdigest() != digest.group(1):
        raise SystemExit(f"{key}: the text file differs from the MD5 in its JSON (the bucket changed while downloading?); run again")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, "not_utf8"
    return {"key": key, "meta": {k: meta.get(k) for k in PMC_KEEP}, "text": text}, None


def pmc_download(folder, articles, refresh, log):
    """(path, manifest) of the raw articles: one JSON line each ({key, meta, text}, the text file as downloaded) in
    <folder>/articles.jsonl, the skipped candidates with their reason in skipped.jsonl, and manifest.json once complete. A break
    is resumed by running again; a finished download of the same size is reused when its SHA-256 matches."""
    path, skipped_path, manifest_path = (os.path.join(folder, n) for n in ("articles.jsonl", "skipped.jsonl", "manifest.json"))
    if refresh:
        for name in (path, skipped_path, manifest_path):
            if os.path.exists(name):
                os.unlink(name)
    if os.path.isfile(manifest_path) and os.path.isfile(path):
        manifest = read_json(manifest_path)
        if manifest.get("articles_asked_for") == articles and file_sha256(path) == manifest["sha256"]:
            return path, manifest
    os.makedirs(folder, exist_ok=True)
    for name in (path, skipped_path):
        if os.path.exists(name):
            repair_jsonl(name)
    have = {r["key"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    skipped = {r["key"]: r["reason"] for r in read_jsonl(skipped_path)} if os.path.exists(skipped_path) else {}
    candidates = pmc_candidates(articles)
    todo = [k for k in candidates if k not in have and k not in skipped]
    log.info(f"pmc: {len(candidates)} candidate articles, {len(have)} downloaded, {len(skipped)} skipped, {len(todo)} to look at")
    with concurrent.futures.ThreadPoolExecutor(PMC_WORKERS) as pool, open(path, "a", encoding="utf-8", newline="\n") as out, \
            open(skipped_path, "a", encoding="utf-8", newline="\n") as bad:
        for start in range(0, len(todo), 200):
            for key, (record, why) in zip(todo[start:start + 200], pool.map(pmc_article, todo[start:start + 200]), strict=True):
                if record:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    have.add(key)
                else:
                    bad.write(json.dumps({"key": key, "reason": why}) + "\n")
                    skipped[key] = why
            out.flush()
            bad.flush()
            log.info(f"pmc: {len(have)} articles downloaded, {len(skipped)} candidates skipped")
    manifest = {"bucket": PMC_BUCKET, "articles_asked_for": articles, "downloaded_articles": len(have), "candidates": len(candidates),
                "skipped": dict(Counter(skipped.values())), "id_max": PMC_ID_MAX, "consecutive_folders_per_probe": PMC_TAKE,
                "kept_json_fields": list(PMC_KEEP), "bytes": os.path.getsize(path), "sha256": file_sha256(path),
                "downloaded": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    write_json(manifest_path, manifest)
    return path, manifest


def pmc_body(text):
    """(body, reference_list_cut) of a PMC plain-text file: what follows its third line of "=" (the first two close the journal and
    article information), without table rows (lines with a tab) and without the reference list. The list is cut at the last line
    that is a heading ("References" ...); an older article has no heading, so its last run of at least PMC_MIN_REFERENCES lines
    that each look like "Surname AB ... 2004" is cut instead. None when the file has no third line of "="."""
    marks = list(PMC_RULE.finditer(text))
    if len(marks) < 3:
        return None
    lines = [line for line in text[marks[2].end():].split("\n") if "\t" not in line]
    cuts = [i for i, line in enumerate(lines) if line.strip().lower() in REFERENCE_HEADINGS]
    cut = bool(cuts)
    if cuts:
        lines = lines[:cuts[-1]]
    else:
        end, run = len(lines), 0
        while end > 0 and (not lines[end - 1].strip() or REFERENCE_LINE.match(lines[end - 1].strip())):
            run += bool(lines[end - 1].strip())
            end -= 1
        if run >= PMC_MIN_REFERENCES:
            lines, cut = lines[:end], True
    return "\n".join(lines).strip(), cut


def is_english(text, share=0.15, sample=2000):
    """True when at least `share` of the first `sample` words are among 16 very common English words (English prose has about
    a third); other languages and scripts fall far below."""
    words = text.lower().split()[:sample]
    return bool(words) and sum(w.strip(".,;:()[]\"'") in ENGLISH_WORDS for w in words) / len(words) >= share


def build_pmc(a, log):
    path, manifest = pmc_download(os.path.join(a.data, "raw", "pmc"), a.pmc_articles, a.refresh, log)
    chunks, counts, licences, articles, taken = Chunks("pmc"), Counter(), Counter(), 0, set()
    for record in read_jsonl(path):
        counts["articles_downloaded"] += 1
        if record["meta"]["pmcid"] in taken:
            counts["later_version_of_an_article_skipped"] += 1           # PMC123.2 after PMC123.1: one article, one set of chunks
            continue
        taken.add(record["meta"]["pmcid"])
        body = pmc_body(record["text"])
        if body is None:
            counts["no_body_found"] += 1
            continue
        body, reference_list_cut = body
        counts["no_reference_list_found"] += not reference_list_cut
        if len(body.split()) < PMC_MIN_WORDS:
            counts[f"under_{PMC_MIN_WORDS}_words_skipped"] += 1
            continue
        if not is_english(body):
            counts["not_english_skipped"] += 1
            continue
        meta = record["meta"]
        articles += 1
        licences[meta.get("license_code")] += 1
        chunks.add_document(meta["pmcid"], title_and_text(clean_text(meta.get("title") or ""), body),
                            title=clean_text(meta.get("title") or ""), pmcid=meta["pmcid"], pmid=meta.get("pmid"),
                            citation=meta.get("citation"), license=meta.get("license_code"))
    if not chunks.items:
        raise SystemExit(f"{path}: no article gave a chunk; nothing was written")
    return chunks.items, {"source": {"bucket": PMC_BUCKET, "raw_file": {"path": "raw/pmc/articles.jsonl", **{k: manifest[k] for k in
                                                                                                         ("bytes", "sha256")}},
                                     "download": {k: v for k, v in manifest.items() if k not in ("bytes", "sha256")},
                                     "scope": f"{manifest['downloaded_articles']} open-access article versions spread evenly over the "
                                              "PMC accession numbers (the article's own plain text, README of the bucket)"},
                          "rules": RULES + [f"pmc: 'Title. Body' (the plain text after the article information, without the reference "
                                            f"list and without table rows); skipped: no body found, under {PMC_MIN_WORDS} words, not English"],
                          "max_words": MAX_WORDS, "overlap_words": OVERLAP_WORDS, **dict(counts), "articles_chunked": articles,
                          "chunks": len(chunks.items), "repeated_chunks_removed": chunks.repeated,
                          "chunk_words_summary": word_summary(chunks.items), "licences": dict(licences.most_common())}


def pick_textbooks(names, revision):
    if TEXTBOOKS_FILE not in names:
        raise SystemExit(f"{MEDQA_REPO}@{revision[:12]}: no {TEXTBOOKS_FILE}")
    return {"textbooks": TEXTBOOKS_FILE}


BUILDERS = {"textbooks": build_textbooks, "cpg": build_cpg, "pubmed": build_pubmed, "pmc": build_pmc}


SOURCES = ("textbooks", "cpg", "pubmed", "pmc")      # the sources of the corpus, in the order of the index rows


def corpus_inputs(data, sources):
    """{source: {file, sha256, chunks}} of the chunk files, checked against data/processed/corpus/report.json."""
    report_path = os.path.join(data, "processed", "corpus", "report.json")
    if not os.path.isfile(report_path):
        raise SystemExit(f"{report_path} is not there: build the corpus first (python -m src.main build-corpus)")
    report = read_json(report_path)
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


def read_chunks(data, sources):
    """(source, chunk) for every chunk of the corpus files, source by source, in file order."""
    for source in sources:
        with open(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield source, json.loads(line)


ID_START = '{"id": "'


def load_passages(data, wanted):
    """{chunk id: text} for the ids wanted, read from the corpus files (checked against the corpus report first)."""
    corpus_inputs(data, SOURCES)
    texts = {}
    for source in SOURCES:
        with open(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), encoding="utf-8") as f:
            for line in f:
                if line.startswith(ID_START) and line[len(ID_START):line.index('"', len(ID_START))] not in wanted:
                    continue                                   # the id comes first in every chunk line: skip the others without parsing them
                if line.strip():
                    chunk = json.loads(line)
                    if chunk["id"] in wanted:
                        texts[chunk["id"]] = chunk["text"]
    missing = wanted - set(texts)
    if missing:
        raise SystemExit(f"{len(missing)} retrieved chunks are not in the corpus files (e.g. {sorted(missing)[0]})")
    return texts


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
    splits, sources = ("train", "validation", "test"), SOURCES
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


FUNCTION_WORDS = ("of", "and", "the", "in", "to", "is", "for", "with", "or", "as", "by", "on", "at", "from", "that")
LETTERS = re.compile(r"[a-z]+")
HEADING = re.compile(r"(?:^|\s)#{1,6}\s")
TINY_WORDS, ENDS = 20, ".!?:;)\"'"


def glued_types(counts, frequent=100, rare=20):
    """The rare words that look like a function word stuck to a frequent word ("ofantibiotic" = "of" + "antibiotic"): a text-extraction
    leftover. A heuristic (◻): a real rare word that happens to start like this is counted too."""
    return {w for w, c in counts.items() if c < rare and len(w) >= 7 and any(
        w.startswith(p) and len(w) - len(p) >= 4 and counts.get(w[len(p):], 0) >= frequent for p in FUNCTION_WORDS)}


def audit_corpus(data, sources):
    """Facts per source about the chunks (counts and chunk ids only, never a chunk's text): chunks that start in lower case (cut in
    the middle of a sentence), that end without closing punctuation, under 20 words, with a markdown heading, that begin with the
    last words of the chunk before (overlap), the share of words that look glued together, and for PubMed the share from 2025 on."""
    facts, words = {}, {}
    for source in sources:
        facts[source], words[source] = {"chunks": 0, "starts_lower_case": 0, "ends_without_closing_punctuation": 0,
                                        f"under_{TINY_WORDS}_words": 0, "with_markdown_heading": 0,
                                        "start_with_the_previous_chunks_last_words": 0, "from_2025_on": 0, "first_ids_lower_case": []}, Counter()
    previous = {}
    for source, chunk in read_chunks(data, sources):
        f, text = facts[source], chunk["text"]
        f["chunks"] += 1
        if text[:1].islower():
            f["starts_lower_case"] += 1
            if len(f["first_ids_lower_case"]) < 5:
                f["first_ids_lower_case"].append(chunk["id"])
        f["ends_without_closing_punctuation"] += bool(text) and text.rstrip()[-1] not in ENDS
        f[f"under_{TINY_WORDS}_words"] += len(text.split()) < TINY_WORDS
        f["with_markdown_heading"] += bool(HEADING.search(text))
        head = " ".join(text.split()[:8])
        f["start_with_the_previous_chunks_last_words"] += bool(previous.get(source)) and head in previous[source]
        previous[source] = text
        f["from_2025_on"] += str(chunk.get("year") or "") >= "2025"
        words[source].update(LETTERS.findall(text.lower()))
    glued = glued_types(sum(words.values(), Counter()))
    for source in sources:
        total = sum(words[source].values())
        hits = sum(words[source][w] for w in glued)
        facts[source]["words"] = total
        facts[source]["glued_looking_words"] = hits
        facts[source]["most_frequent_glued_looking_words"] = sorted(((w, words[source][w]) for w in glued if words[source][w]),
                                                                    key=lambda kv: -kv[1])[:10]
        if source != "pubmed":
            del facts[source]["from_2025_on"]
    return facts


def audit_corpus_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main audit-corpus", description="Facts about the quality of the corpus chunks per "
                                 "source (data/processed/corpus/audit.json: counts and ids only); read-only, free, no model call.")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    log = get_logger("audit-corpus")
    sources = SOURCES
    inputs = corpus_inputs(a.data, sources)
    facts = audit_corpus(a.data, sources)
    write_json(os.path.join(a.data, "processed", "corpus", "audit.json"),
               {"rules": {"starts_lower_case": "the first character of the chunk is a lower-case letter (cut in the middle of a sentence)",
                          "ends_without_closing_punctuation": f"the last character is not one of {ENDS}",
                          "with_markdown_heading": "a run of # signs followed by a space (a markdown heading)",
                          "start_with_the_previous_chunks_last_words": "the first 8 words occur in the chunk before (the overlap)",
                          "glued_looking_words": "rare words (under 20 uses) made of a function word and a frequent word (over 99 uses): a heuristic"},
                "corpus": {s: i["sha256"] for s, i in inputs.items()}, "sources": facts})
    for source, f in facts.items():
        n = f["chunks"]
        log.info(f"{source}: {n:,} chunks; lower-case start {f['starts_lower_case'] / n:.1%}; no closing punctuation "
                 f"{f['ends_without_closing_punctuation'] / n:.1%}; under {TINY_WORDS} words {f[f'under_{TINY_WORDS}_words'] / n:.1%}; "
                 f"markdown headings {f['with_markdown_heading'] / n:.1%}; overlap with the chunk before "
                 f"{f['start_with_the_previous_chunks_last_words'] / n:.1%}; glued-looking words {f['glued_looking_words'] / f['words']:.2%}"
                 + (f"; from 2025 on {f['from_2025_on'] / n:.1%}" if "from_2025_on" in f else ""))
    return 0


def build_corpus_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main build-corpus", description="One source of the retrieval corpus, in chunks "
                                 "(data/processed/corpus/<source>.jsonl) with its section of data/processed/corpus/report.json.")
    ap.add_argument("--source", default="textbooks", choices=sorted(BUILDERS))
    ap.add_argument("--pubmed-files", type=int, default=20, help="pubmed: how many baseline files, spread evenly over the whole baseline (default 20)")
    ap.add_argument("--pmc-articles", type=int, default=12000, help="pmc: how many article versions to look at, spread evenly over the PMC "
                    "accession numbers; the eligible ones are kept (default 12000, about 500,000 chunks)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--refresh", action="store_true", help="download again even when the raw files are there")
    a = ap.parse_args(argv)
    log = get_logger("build-corpus")
    chunks, facts = BUILDERS[a.source](a, log)
    if len({c["id"] for c in chunks}) != len(chunks):
        raise SystemExit(f"{a.source}: two chunks share an id (the index needs unique ids); nothing was written")
    out = os.path.join(a.data, "processed", "corpus", f"{a.source}.jsonl")
    write_jsonl(out, chunks)
    facts.update({"file": f"processed/corpus/{a.source}.jsonl", "sha256": file_sha256(out),
                  "ids_unique": len({c["id"] for c in chunks}) == len(chunks)})
    update_json(os.path.join(a.data, "processed", "corpus", "report.json"), a.source, facts)
    log.info(f"{a.source}: {len(chunks)} chunks -> {out}")
    return 0
