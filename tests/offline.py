"""Helpers shared by the test files: fake clients, encoders, indexes and question files. No test is defined here."""
import contextlib
import importlib.util
import io
import json
import logging
import os
import struct
import tarfile
import tempfile
import unittest
from unittest import mock

from src import utils
from src.data import preprocessing
from src.models.embeddings import article_input
from src.retrieval import indexer, retriever
from src.utils import file_sha256, write_json, write_jsonl

# A stand-in second question set for the tests of what must not mix two sets (searches, runs and checks are kept apart by dataset): the code takes any
# set of DATASETS, and the study itself uses MedQA only.
preprocessing.DATASETS.setdefault("second", {"split": "test", "size": 1})


def medqa_row(question, answer="A", options=None):
    """One row in the format of awinml/medqa's questions/*.jsonl."""
    options = options or {"A": "a", "B": "b", "C": "c", "D": "d"}
    return {"question": question, "answer": options.get(answer, ""), "options": options, "meta_info": "step1", "answer_idx": answer,
            "metamap_phrases": ["x"]}


def selfbiorag_archive(path, articles, embedding=b"\x00" * 64, folder="CPG_128/Articles/"):
    """A small archive in a Self-BioRAG layout: <folder><name>.json (lists of chunks; Articles/ as in PubMed_128, the top folder
    as CPG_128_Total_Articles.json in CPG_128), a notebook and Embeddings/."""
    with tarfile.open(path, "w:gz") as tar:
        for name, data in [*((f"{folder}{k}.json", json.dumps(v).encode()) for k, v in articles.items()),
                           ("CPG_128/CPG_encoder.ipynb", b'{"cells": []}'), ("CPG_128/Embeddings/emb_0.json", b"[1.5, 2.5]"),
                           ("CPG_128/Embeddings/emb_0.npy", embedding)]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


PUBMED_XML = """<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>101</PMID><Article><Journal><Title>J Med</Title><JournalIssue><PubDate><Year>2025</Year></PubDate>
</JournalIssue></Journal><ArticleTitle>Aspirin <i>and</i> pain.</ArticleTitle><Abstract><AbstractText Label="BACKGROUND">Pain is common.
</AbstractText><AbstractText Label="RESULTS">Aspirin helped.</AbstractText></Abstract><Language>eng</Language><PublicationTypeList>
<PublicationType>Journal Article</PublicationType></PublicationTypeList></Article><MeshHeadingList><MeshHeading><DescriptorName>Aspirin
</DescriptorName></MeshHeading></MeshHeadingList></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>102</PMID><Article><Journal><Title>J Two</Title><JournalIssue><PubDate><MedlineDate>2024 Jan-Feb
</MedlineDate></PubDate></JournalIssue></Journal><ArticleTitle>No abstract here.</ArticleTitle><Language>fre</Language></Article>
</MedlineCitation></PubmedArticle></PubmedArticleSet>"""


QUESTIONS = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]


def write_questions(folder, name, questions, split=None):
    path = preprocessing.question_file(folder, name, split)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    return path


class FakeClient:
    """Stands in for the paid model: answers A to every question."""
    def __init__(self, name, log=None):
        pass

    def ask(self, text):
        return {"text": "Reasoning.\nAnswer: A", "finish_reason": "stop", "served_by": "fake@host", "tokens_in": 10, "tokens_out": 5}


class FakeHub:
    """Stands in for Hugging Face and GitHub: the dataset listing and the downloads, counted."""
    REVISION = "0123456789abcdef0123456789abcdef01234567"

    def __init__(self):
        self.downloads = []
        self.raw = {"test": [medqa_row(f"medqa question {i}", "ABCD"[i % 4]) for i in range(1273)],
                    "validation": [medqa_row("V0"), medqa_row("medqa question 0"), medqa_row("V2", "B")],
                    "train": [medqa_row("R0"), medqa_row(" R0"), medqa_row("R2", "E"), medqa_row("R3", "C")]}
        self.books = [{"doc_id": "anatomy_gray", "title": "Anatomy_Gray", "source_filename": "Anatomy_Gray.txt",
                       "text": " ".join(f"a{i}" for i in range(300))},
                      {"doc_id": "empty", "title": "Empty", "source_filename": "Empty.txt", "text": ""}]

    def listing(self, url):
        return {"sha": self.REVISION, "siblings": [{"rfilename": n} for n in ("README.md", "corpus/train.jsonl", "questions/train.jsonl",
                                                                              "questions/validation.jsonl", "questions/test.jsonl",
                                                                              "questions/train_sample.jsonl")]}

    def fetch(self, url, path):
        self.downloads.append(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            if "/corpus/" in url:
                f.writelines(json.dumps(b) + "\n" for b in self.books)
            else:
                f.writelines(json.dumps(r) + "\n" for r in self.raw[url.rsplit("/", 1)[-1][:-len(".jsonl")]])


def fake_vector(item):
    title, text = item
    return (len(title), len(text.split()), sum(map(ord, text)) % 1000)


class FakeEncoder:
    """Three exact float16 numbers per chunk, from its title and text; can fail after some batches or return too few bytes."""
    name, dim = "fake", 3

    def __init__(self, revision="r1", fail_after=None, uneven=False):
        self.revision, self.fail_after, self.uneven, self.items = revision, fail_after, uneven, []

    def document_input(self, chunk):
        return article_input(chunk)

    def describe(self):
        return {"encoder": "fake", "model": "fake/article", "revision": self.revision, "device": "cpu", "gpu": None,
                "precision": "float32", "max_tokens": 512, "dim": 3}

    def encode(self, items):
        if self.fail_after is not None and len(self.items) >= self.fail_after:
            raise RuntimeError("power cut")
        self.items.append(list(items))
        block = b"".join(struct.pack("<3e", *fake_vector(item)) for item in items)
        if self.uneven:                          # one byte too few in the first batch, one too many in the second: rows shifted
            return block[:-1] if len(self.items) == 1 else block + b"\x00" if len(self.items) == 2 else block
        return block


CORPUS = {"textbooks": [{"id": f"textbook-b-{i:05d}", "title": "Book", "text": f"Book text {i} " * (i + 1)} for i in range(3)],
          "cpg": [{"id": f"cpg-c-{i:05d}", "text": f"Guideline {i}."} for i in range(2)],
          "pubmed": [{"id": f"pubmed-{i}-00000", "title": f"Title {i}", "text": f"Title {i}. Abstract {i}."} for i in range(2)],
          "pmc": [{"id": "pmc-PMC1-00000", "title": "Paper", "text": "Paper. Full text of the paper."}]}


def write_corpus(d, texts=CORPUS):
    report = {}
    for source, chunks in texts.items():
        path = os.path.join(d, "processed", "corpus", f"{source}.jsonl")
        utils.write_jsonl(path, chunks)
        report[source] = {"chunks": len(chunks), "sha256": file_sha256(path)}
    write_json(os.path.join(d, "processed", "corpus", "report.json"), report)


SEARCH_CORPUS = {"textbooks": [{"id": "textbook-a-00000", "text": "Aspirin reduces fever and pain in adults."},
                               {"id": "textbook-a-00001", "text": "Insulin lowers blood glucose in diabetes."},
                               {"id": "textbook-a-00002", "text": "Aspirin and insulin are drugs."}],
                 "cpg": [{"id": "cpg-g-00000", "text": "Guideline for diabetes screening in adults."},
                         {"id": "cpg-g-00001", "text": "Guideline for diabetes screening in adults."}],
                 "pubmed": [{"id": "pubmed-1-00000", "title": "T", "text": "Fever pain fever pain."}],
                 "pmc": [{"id": "pmc-PMC1-00000", "title": "T", "text": "Trial of fever treatment in adults."}]}


SEARCH_QUERIES = ["Which drug reduces fever?", "diabetes screening", "aspirin insulin glucose", "unknownterm", "the of", "Fever fever FEVER pain"]


SEARCH_CHUNKS = [c for source in indexer.SOURCES for c in SEARCH_CORPUS[source]]


NEEDS_NUMPY = unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
NEEDS_FAISS = unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("faiss"), "numpy or faiss is not installed here")


class FakeCrossEncoder:
    """Scores a passage by its number of words (longer = more relevant), so the order differs from the first search's."""
    def describe(self):
        return {"encoder": "fake-cross", "model": "fake/cross"}

    sign = 1.0

    def score(self, query, passages):
        return [self.sign * len(p.split()) for p in passages]


class FakeQueryEncoder:
    name, dim = "fake", 3

    def describe(self):
        return {"encoder": "fake", "model": "fake/query", "dim": 3}

    def encode(self, items):
        return b"".join(struct.pack("<3e", *query_vector(t)) for t in items)


def query_vector(text):
    return (0, 0, 1) if len(text) % 2 == 0 else (1, 1, 0)


def build_fake_index(d):
    """The MedCPT index of the files in d, made with the fake article encoder (three numbers per chunk)."""
    with mock.patch.dict(indexer.ENCODERS, {"medcpt": lambda: FakeEncoder()}):
        indexer.build_index_main(["--data", d, "--batch-size", "2"])


class FakeGeneralQueryEncoder(FakeQueryEncoder):
    def describe(self):
        return {"encoder": "fake-bge", "model": "fake/general-query", "dim": 3}

    def encode(self, items):
        return b"".join(struct.pack("<3e", *((1, 0, 0) if len(t) % 3 == 0 else (0, 1, 1))) for t in items)


def search(d, *args, query_encoder=FakeQueryEncoder, reranker=FakeCrossEncoder, general_encoder=FakeGeneralQueryEncoder):
    """The retrieve command with the fake query encoders (MedCPT and BGE) and the fake cross-encoder."""
    with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": query_encoder, "bge": general_encoder}), mock.patch.dict(retriever.RERANKERS, {"medcpt": reranker}):
        return retriever.retrieve_main(["--data", d, *args])


MODEL = "llama-3.1-8b-instruct"


def write_replies(path, rows, model=MODEL):
    """Closed-book replies and, beside them, the run.json that names the model that wrote them (retrieve keeps one search for each model)."""
    write_jsonl(path, rows)
    write_json(os.path.join(os.path.dirname(path), "run.json"), {"settings": {"model": model}, "status": "complete"})


def search_dir(d, method, model=MODEL):
    """The folder of a saved search (the model matters only for a search made from a model's own reasoning)."""
    return retriever.search_folder(d, "medqa", method, model)


def expected_hits(text, k):
    """The ids of the k chunks with the largest inner product with the fake query vector of text (ties: the lower row), from the definition."""
    vectors = [fake_vector(article_input(c)) for c in SEARCH_CHUNKS]
    best = sorted(range(len(SEARCH_CHUNKS)), key=lambda i: (-sum(a * b for a, b in zip(query_vector(text), vectors[i], strict=True)), i))[:k]
    return [SEARCH_CHUNKS[i]["id"] for i in best]


class Library(unittest.TestCase):
    """A temporary data folder `self.d` holding the fake corpus, the six validation questions (their texts are the search queries) and the fake MedCPT
    index: the starting point of the search, run and filter tests. A class that works on train questions only sets `validation = False`."""
    validation = True

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        write_corpus(self.d, SEARCH_CORPUS)
        if self.validation:
            write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        build_fake_index(self.d)

    def tearDown(self):
        self.dir.cleanup()


@contextlib.contextmanager
def logs_of(case, name):
    """The INFO lines of the logger `name` while the block runs, as `logs.output` (the test package silences them, so they are switched on here)."""
    logging.disable(logging.NOTSET)
    try:
        with case.assertLogs(name, "INFO") as captured:
            yield captured
    finally:
        logging.disable(logging.INFO)
