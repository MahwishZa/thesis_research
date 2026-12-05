"""Integration tests: the modules working together through the command functions, on temporary files (prepare and
prepare-medqa and build-corpus -> raw files, processed files and reports, with the downloads replaced by local fakes; the llm-only command -> its guard against paid calls and its dry run; run folders -> evaluate and compare).
No network, no key, no credit."""
import gzip
import hashlib
import importlib.util
import json
import logging
import math
import os
import struct
import tempfile
import unittest
from unittest import mock

from src import utils
from src.data import preprocessing
from src.evaluation import evaluate
from src.pipelines import baseline_rag, llm_only
from src.models.embeddings import article_input
from collections import Counter

from src import status
from src.retrieval import corpus, indexer, retriever
from src.utils import file_sha256, read_jsonl, text_sha256, write_json, write_text
from tests.unit import PUBMED_XML, medqa_row, selfbiorag_archive

QUESTIONS = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]


def write_questions(folder, name, questions, split=None):
    path = preprocessing.question_file(folder, name, split)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    return path


class LlmOnlyCommandTests(unittest.TestCase):
    def test_a_paid_run_needs_allow_paid_and_a_dry_run_needs_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            with self.assertRaises(SystemExit):
                llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--data", d])
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--dry-run"]), 0)


class FakeClient:
    """Stands in for the paid model: answers A to every question."""
    def __init__(self, name, log=None):
        pass

    def ask(self, text):
        return {"text": "Reasoning.\nAnswer: A", "finish_reason": "stop", "served_by": "fake@host", "tokens_in": 10, "tokens_out": 5}


class TestLockAndRecordTests(unittest.TestCase):
    def command(self, d, *args):
        with mock.patch.object(llm_only, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--results", os.path.join(d, "results"),
                                           "--env-file", "no-such-file", *args])

    def config(self, d, split):
        logging.disable(logging.NOTSET)              # the test package silences INFO lines; this test reads them
        try:
            with self.assertLogs("llm-only", "INFO") as logs:
                self.command(d, "--split", split, "--dry-run")
        finally:
            logging.disable(logging.INFO)
        return logs.output[0].split("config_sha256 ")[1].split()[0], logs.output

    def test_a_limit_is_for_the_validation_split_only(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            write_questions(d, "medqa", QUESTIONS, "test")
            with self.assertRaises(SystemExit):
                self.command(d, "--split", "test", "--limit", "3", "--dry-run")
            self.command(d, "--limit", "3", "--allow-paid")
            self.assertEqual(len(read_jsonl(os.path.join(d, "results", "llm_only", "medqa", "validation", "llama-3.1-8b-instruct", "predictions.jsonl"))), 3)

    def test_the_test_split_runs_only_a_frozen_configuration_and_only_once_and_every_run_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            write_questions(d, "medqa", [{**q, "question": f"Secret test question {i}"} for i, q in enumerate(QUESTIONS)], "test")
            self.command(d, "--split", "validation", "--allow-paid")
            validation_run = os.path.join(d, "results", "llm_only", "medqa", "validation", "llama-3.1-8b-instruct")
            self.assertEqual(evaluate.evaluate_folder(validation_run, d)["accuracy"], 1.0)   # read against the validation file
            frozen, shown = self.config(d, "test")
            self.assertFalse(any("Secret test question" in line for line in shown))     # a dry run never shows test questions
            with self.assertRaises(SystemExit):                                         # no frozen protocol yet
                self.command(d, "--split", "test", "--allow-paid")
            write_json(os.path.join(d, "results", "final_protocol.json"), {"runs": [{"config_sha256": "0" * 64}]})
            with self.assertRaises(SystemExit):                                         # this configuration is not frozen
                self.command(d, "--split", "test", "--allow-paid")
            write_json(os.path.join(d, "results", "final_protocol.json"), {"runs": [{"config_sha256": frozen}]})
            self.command(d, "--split", "test", "--allow-paid")
            with self.assertRaises(SystemExit):                                         # a completed test run is never repeated
                self.command(d, "--split", "test", "--allow-paid")
            record = read_jsonl(os.path.join(d, "results", "experiments.jsonl"))
            self.assertEqual([(r["split"], r["status"], r["answered"]) for r in record], [("validation", "complete", 6), ("test", "complete", 6)])
            self.assertEqual(record[1]["config_sha256"], frozen)
            self.assertTrue(os.path.isfile(os.path.join(d, "results", "llm_only", "medqa", "test", "llama-3.1-8b-instruct", "run.json")))

    def test_a_stopped_run_is_recorded_too(self):
        with tempfile.TemporaryDirectory() as d:
            registry = os.path.join(d, "experiments.jsonl")
            def failing(text):
                raise llm_only.ApiError("HTTP 402: no credit")
            with self.assertRaises(SystemExit):
                llm_only.run(QUESTIONS, failing, os.path.join(d, "run"), {"system": "llm_only", "dataset": "medqa", "split": "validation", "model": "m"},
                             registry=registry)
            self.assertEqual([(r["status"], r["answered"]) for r in read_jsonl(registry)], [("stopped", 0)])


class EvaluateAndCompareTests(unittest.TestCase):
    def test_evaluate_refuses_an_unfinished_run_or_changed_questions_and_compare_needs_the_same_questions(self):
        with tempfile.TemporaryDirectory() as d:
            qs = [{"id": f"q{i}", "dataset": "medqa", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(4)]
            qpath = write_questions(d, "medqa", qs)
            settings = {"system": "llm_only", "dataset": "medqa", "split": "test", "questions_sha256": text_sha256(qpath), "model": "m"}
            runs = {}
            for name, preds in (("a", ["A", "A", "A", "B"]), ("b", ["B", "B", "A", "B"])):
                folder = os.path.join(d, name)
                os.makedirs(folder)
                write_json(os.path.join(folder, "run.json"), {"settings": settings, "status": "complete"})
                with open(os.path.join(folder, "predictions.jsonl"), "w", encoding="utf-8") as f:
                    f.writelines(json.dumps({"id": f"q{i}", "pred": p}) + "\n" for i, p in enumerate(preds))
                runs[name] = folder
            self.assertEqual(evaluate.evaluate_folder(runs["a"], d)["accuracy"], 0.75)
            [row] = evaluate.compare_pairs([(runs["a"], runs["b"])], d)
            self.assertEqual((row["difference"], row["only_a_right"], row["only_b_right"]), (0.5, 2, 0))
            two = evaluate.compare_pairs([(runs["a"], runs["b"]), (runs["b"], runs["a"])], d)
            self.assertEqual([(r["p_mcnemar"], r["p_holm"]) for r in two], [(0.5, 1.0), (0.5, 1.0)])      # Holm over both pairs
            write_json(os.path.join(runs["b"], "run.json"), {"settings": settings, "status": "stopped"})
            with self.assertRaises(SystemExit):
                evaluate.evaluate_folder(runs["b"], d)
            with self.assertRaises(SystemExit):
                evaluate.compare_pairs([(runs["a"], runs["b"])], d)
            write_json(os.path.join(runs["b"], "run.json"), {"settings": settings, "status": "complete"})
            with open(qpath, "a", encoding="utf-8") as f:
                f.write(json.dumps({**qs[0], "id": "q9"}) + "\n")
            with self.assertRaises(SystemExit):
                evaluate.evaluate_folder(runs["a"], d)
            with self.assertRaises(SystemExit):                       # both runs complete, but the questions changed since
                evaluate.compare_pairs([(runs["a"], runs["b"])], d)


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


class PrepareMedqaTests(unittest.TestCase):
    def run_command(self, hub, data, *args, pins=None):
        with mock.patch.object(utils, "http_json", hub.listing), mock.patch.object(utils, "fetch", hub.fetch), \
                mock.patch.object(preprocessing, "MEDQA_REVISION", None), mock.patch.object(preprocessing, "MEDQA_SHA256", pins or {}):
            return preprocessing.prepare_medqa_main(["--data", data, *args])

    def test_raw_files_processed_splits_and_report_and_a_second_run_downloads_nothing(self):
        hub = FakeHub()
        with tempfile.TemporaryDirectory() as d:
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 3)
            self.assertTrue(all(f"/resolve/{hub.REVISION}/questions/" in u for u in hub.downloads[:3]))
            with open(os.path.join(d, "raw", "medqa", "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            self.assertEqual((manifest["revision"], sorted(manifest["files"])), (hub.REVISION, ["test", "train", "validation"]))
            processed = os.path.join(d, "processed", "medqa")
            sizes = {s: len(read_jsonl(os.path.join(processed, f"{s}.jsonl"))) for s in ("train", "validation", "test")}
            self.assertEqual(sizes, {"train": 2, "validation": 2, "test": 1273})
            with open(os.path.join(processed, "report.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["splits"]["test"]["sha256"], file_sha256(os.path.join(processed, "test.jsonl")))
            self.assertEqual(report["splits"]["train"]["file"], "processed/medqa/train.jsonl")
            self.assertEqual({k: v["count"] for k, v in report["splits"]["train"]["removed"].items()}, {"duplicate_in_split": 1, "unusable": 1})
            self.assertEqual(report["splits"]["validation"]["removed"]["duplicate_of_test"]["count"], 1)
            self.assertEqual(report["source"]["revision"], hub.REVISION)
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 3)                     # the raw files are reused

    def test_a_changed_raw_file_is_downloaded_again_and_a_pinned_hash_is_enforced(self):
        hub = FakeHub()
        with tempfile.TemporaryDirectory() as d:
            self.run_command(hub, d)
            with open(os.path.join(d, "raw", "medqa", "questions", "train.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(medqa_row("edited")) + "\n")
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 6)
            self.run_command(hub, d, "--revision", "another-commit")                # raw files of another commit are not reused
            self.assertEqual(len(hub.downloads), 9)
            manifest_path = os.path.join(d, "raw", "medqa", "manifest.json")
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            write_json(manifest_path, {**manifest, "repo": "someone/else"})       # nor raw files of another dataset
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 12)
            with self.assertRaises(SystemExit):
                self.run_command(hub, d, pins={"test": "0" * 64})

    def test_an_unusable_test_question_stops_everything_and_nothing_is_written(self):
        hub = FakeHub()
        hub.raw["test"][5] = medqa_row("broken", "E")
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self.run_command(hub, d)
            self.assertFalse(os.path.exists(os.path.join(d, "processed")))

    def test_a_test_split_without_the_papers_1273_questions_is_refused(self):
        hub = FakeHub()
        hub.raw["test"].pop()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self.run_command(hub, d)
            self.assertFalse(os.path.exists(os.path.join(d, "processed")))


class BuildCorpusTests(unittest.TestCase):
    def test_the_textbooks_are_downloaded_once_chunked_and_reported(self):
        hub = FakeHub()
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(utils, "http_json", hub.listing), mock.patch.object(utils, "fetch", hub.fetch), \
                    mock.patch.object(corpus, "MEDQA_REVISION", None), mock.patch.object(corpus, "TEXTBOOKS_SHA256", {}):
                corpus.build_corpus_main(["--data", d])
                corpus.build_corpus_main(["--data", d])
                self.assertEqual(len(hub.downloads), 1)
                self.assertTrue(hub.downloads[0].endswith(f"/resolve/{hub.REVISION}/corpus/train.jsonl"))
                chunks = read_jsonl(os.path.join(d, "processed", "corpus", "textbooks.jsonl"))
                self.assertEqual([(c["id"], c["words"], c["text"].split()[0]) for c in chunks],
                                 [("textbook-anatomy_gray-00000", 128, "a0"), ("textbook-anatomy_gray-00001", 128, "a96"),
                                  ("textbook-anatomy_gray-00002", 108, "a192")])
                with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                    report = json.load(f)["textbooks"]
                self.assertEqual((report["books"], report["chunks"], report["empty_books"], report["words_in_books"]), (2, 3, ["empty"], 300))
                self.assertEqual(report["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "textbooks.jsonl")))
                self.assertEqual(report["source"]["revision"], hub.REVISION)
                with mock.patch.object(corpus, "TEXTBOOKS_SHA256", {"textbooks": "0" * 64}), self.assertRaises(SystemExit):
                    corpus.build_corpus_main(["--data", d])


class CorpusSourceBuildTests(unittest.TestCase):
    def fake_fetch(self, url, path, resume=False):
        self.downloads.append(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if url == corpus.CPG_URL:
            selfbiorag_archive(path, {"CPG_0": ["Guideline one.", " Guideline  two. ", "Guideline one.", ""]})
        else:
            with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as f:
                f.write(PUBMED_XML.encode())

    def md5_listing(self, url):
        return f"MD5({url.rsplit('/', 1)[-1][:-4]})= {self.md5}\n"

    def build(self, d, *args):
        with mock.patch.object(utils, "fetch", self.fake_fetch), mock.patch.object(utils, "http_text", self.md5_listing), \
                mock.patch.object(corpus, "CPG_SHA256", None):
            return corpus.build_corpus_main(["--data", d, *args])

    def test_cpg_and_pubmed_sections_join_the_report_and_keep_the_others(self):
        self.downloads = []
        with tempfile.TemporaryDirectory() as d:
            write_json(os.path.join(d, "processed", "corpus", "report.json"), {"textbooks": {"chunks": 3}})
            self.build(d, "--source", "cpg")
            cpg = read_jsonl(os.path.join(d, "processed", "corpus", "cpg.jsonl"))
            self.assertEqual([(c["id"], c["text"]) for c in cpg], [("cpg-CPG_0-0000000-00000", "Guideline one."), ("cpg-CPG_0-0000001-00000", "Guideline two.")])
            with tempfile.TemporaryDirectory() as m:
                self.fake_fetch("https://example.invalid/x.xml.gz", os.path.join(m, "x.xml.gz"))
                with open(os.path.join(m, "x.xml.gz"), "rb") as f:
                    self.md5 = hashlib.md5(f.read()).hexdigest()
            self.downloads = []
            self.build(d, "--source", "pubmed", "--pubmed-files", "2")
            self.assertEqual(self.downloads, [corpus.PUBMED_BASELINE + "pubmed26n1333.xml.gz", corpus.PUBMED_BASELINE + "pubmed26n1334.xml.gz"])
            pubmed = read_jsonl(os.path.join(d, "processed", "corpus", "pubmed.jsonl"))
            self.assertEqual([(c["id"], c["pmid"], c["mesh"], c["year"]) for c in pubmed], [("pubmed-101-00000", "101", ["Aspirin"], "2025")])
            self.assertEqual(pubmed[0]["text"], "Aspirin and pain. Background: Pain is common. Results: Aspirin helped.")
            with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["textbooks"], {"chunks": 3})
            self.assertEqual((report["cpg"]["chunks"], report["cpg"]["repeated_chunks_removed"], report["cpg"]["empty_pieces_skipped"]), (2, 1, 1))
            self.assertIn({"name": "CPG_128/Embeddings/emb_0.npy", "bytes": 64}, report["cpg"]["archive_members"])
            self.assertEqual({k: report["pubmed"][k] for k in ("citations", "with_abstract", "without_abstract_skipped", "repeated_pmid_skipped")},
                             {"citations": 4, "with_abstract": 1, "without_abstract_skipped": 1, "repeated_pmid_skipped": 2})
            self.assertEqual(report["pubmed"]["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "pubmed.jsonl")))
            self.downloads = []
            self.build(d, "--source", "cpg")
            self.assertEqual(self.downloads, [])                              # the raw archive is reused

    def test_a_cpg_archive_without_texts_stops_the_command_instead_of_writing_no_chunks(self):
        self.downloads = []
        with tempfile.TemporaryDirectory() as d:
            original = self.fake_fetch
            def fetch_without_texts(url, path, resume=False):
                original(url, path, resume)
                selfbiorag_archive(path, {})
            with mock.patch.object(self, "fake_fetch", fetch_without_texts), self.assertRaises(SystemExit):
                self.build(d, "--source", "cpg")
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "corpus", "cpg.jsonl")))

    def test_a_pubmed_file_whose_md5_differs_from_ncbis_stops_the_command(self):
        self.downloads, self.md5 = [], "0" * 32
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit):
                self.build(d, "--source", "pubmed", "--pubmed-files", "1")
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "corpus", "pubmed.jsonl")))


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
          "pubmed": [{"id": f"pubmed-{i}-00000", "title": f"Title {i}", "text": f"Title {i}. Abstract {i}."} for i in range(2)]}


def write_corpus(d, texts=CORPUS):
    report = {}
    for source, chunks in texts.items():
        path = os.path.join(d, "processed", "corpus", f"{source}.jsonl")
        utils.write_jsonl(path, chunks)
        report[source] = {"chunks": len(chunks), "sha256": file_sha256(path)}
    write_json(os.path.join(d, "processed", "corpus", "report.json"), report)


def matrix_rows(path):
    (rows, dim), dtype, offset = indexer.npy_shape(path)
    with open(path, "rb") as f:
        data = f.read()[offset:]
    return [struct.unpack(f"<{dim}e", data[i * dim * 2:(i + 1) * dim * 2]) for i in range(rows)], len(data)


class BuildIndexTests(unittest.TestCase):
    def build(self, d, encoder, *args):
        with mock.patch.dict(indexer.ENCODERS, {"medcpt": lambda: encoder}):
            return indexer.build_index_main(["--data", d, "--batch-size", "2", *args])

    def index_file(self, d, name="embeddings.npy"):
        return os.path.join(d, "processed", "index", "medcpt", name)

    def test_every_chunk_gets_its_row_in_source_order_with_ids_ranges_and_a_report(self):
        with tempfile.TemporaryDirectory() as d:
            write_corpus(d)
            self.build(d, FakeEncoder())
            ordered = [c for source in indexer.SOURCES for c in CORPUS[source]]
            rows, size = matrix_rows(self.index_file(d))
            self.assertEqual((rows, size), ([fake_vector(article_input(c)) for c in ordered], 7 * 3 * 2))
            with open(self.index_file(d, "ids.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read().splitlines(), [c["id"] for c in ordered])
            with open(os.path.join(d, "processed", "index", "report.json"), encoding="utf-8") as f:
                report = json.load(f)["medcpt"]
            self.assertEqual(report["row_ranges"], {"textbooks": [0, 3], "cpg": [3, 5], "pubmed": [5, 7]})
            self.assertEqual((report["rows"], report["dim"], report["encoder"]["revision"], report["last_session"]["rows_encoded"]), (7, 3, "r1", 7))
            self.assertEqual({k: f["sha256"] for k, f in report["files"].items()},
                             {k: file_sha256(self.index_file(d, k)) for k in ("embeddings.npy", "ids.txt")})
            self.assertEqual(report["corpus"]["pubmed"]["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "pubmed.jsonl")))

    def test_a_broken_build_resumes_after_the_rows_already_written_and_ends_with_the_same_file(self):
        with tempfile.TemporaryDirectory() as clean, tempfile.TemporaryDirectory() as d:
            write_corpus(clean)
            self.build(clean, FakeEncoder())
            write_corpus(d)
            with self.assertRaises(RuntimeError):
                self.build(d, FakeEncoder(fail_after=1))
            with open(self.index_file(d), "ab") as f:
                f.write(b"\x01\x02\x03")                                          # half a row, as after a power cut
            again = FakeEncoder()
            self.build(d, again)
            self.assertEqual(sum(len(batch) for batch in again.items), 5)          # only the five rows not written before
            with open(self.index_file(clean), "rb") as a, open(self.index_file(d), "rb") as b:
                self.assertEqual(a.read(), b.read())

    def test_a_corpus_that_differs_from_its_report_stops_the_command_before_anything_is_written(self):
        changed = [{**CORPUS["cpg"][0], "text": "Changed."}, CORPUS["cpg"][1]]
        for name, chunks, report_count in (("text changed", changed, 2), ("count differs", CORPUS["cpg"], 3)):
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                write_corpus(d)
                utils.write_jsonl(os.path.join(d, "processed", "corpus", "cpg.jsonl"), chunks)
                report_path = os.path.join(d, "processed", "corpus", "report.json")
                with open(report_path, encoding="utf-8") as f:
                    report = json.load(f)
                report["cpg"]["chunks"] = report_count
                if name == "count differs":
                    report["cpg"]["sha256"] = file_sha256(os.path.join(d, "processed", "corpus", "cpg.jsonl"))
                write_json(report_path, report)
                with self.assertRaises(SystemExit):
                    self.build(d, FakeEncoder())
                self.assertFalse(os.path.exists(os.path.join(d, "processed", "index")))

    def test_an_index_from_another_encoder_is_kept_until_restart_is_asked_for(self):
        with tempfile.TemporaryDirectory() as d:
            write_corpus(d)
            self.build(d, FakeEncoder())
            with open(self.index_file(d), "rb") as f:
                before = f.read()
            with self.assertRaises(SystemExit):
                self.build(d, FakeEncoder(revision="r2"))
            with open(self.index_file(d), "rb") as f:
                self.assertEqual(f.read(), before)
            other = FakeEncoder(revision="r2")
            self.build(d, other, "--restart")
            self.assertEqual(sum(len(batch) for batch in other.items), 7)
            with open(self.index_file(d, "manifest.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["encoder"]["revision"], "r2")

    def test_a_benchmark_encodes_chunks_spread_over_the_corpus_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            write_corpus(d)
            encoder = FakeEncoder()
            logging.disable(logging.NOTSET)              # the test package silences INFO lines; this test reads them
            try:
                with self.assertLogs("build-index", logging.INFO) as logs:
                    self.build(d, encoder, "--benchmark", "3")
            finally:
                logging.disable(logging.INFO)
            ordered = [c for source in indexer.SOURCES for c in CORPUS[source]]
            self.assertEqual(encoder.items[1:], [[article_input(ordered[0]), article_input(ordered[2])], [article_input(ordered[4])]])
            self.assertIn("chunks per second", logs.output[-1])
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "index")))

    def test_an_encoder_returning_the_wrong_number_of_bytes_or_unknown_sources_stop_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            write_corpus(d)
            for args in (["--sources", "pmc"], ["--sources", "cpg,cpg"], ["--sources", ""], ["--batch-size", "0"], ["--benchmark", "0"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    self.build(d, FakeEncoder(), *args)
            self.assertFalse(os.path.exists(self.index_file(d)))
            with self.assertRaises(SystemExit):
                self.build(d, FakeEncoder(uneven=True))
            self.build(d, FakeEncoder(), "--sources", "pubmed", "--restart")
            self.assertEqual(matrix_rows(self.index_file(d))[0], [fake_vector(article_input(c)) for c in CORPUS["pubmed"]])


BM25_CORPUS = {"textbooks": [{"id": "textbook-a-00000", "text": "Aspirin reduces fever and pain in adults."},
                             {"id": "textbook-a-00001", "text": "Insulin lowers blood glucose in diabetes."},
                             {"id": "textbook-a-00002", "text": "Aspirin and insulin are drugs."}],
               "cpg": [{"id": "cpg-g-00000", "text": "Guideline for diabetes screening in adults."},
                       {"id": "cpg-g-00001", "text": "Guideline for diabetes screening in adults."}],
               "pubmed": [{"id": "pubmed-1-00000", "title": "T", "text": "Fever pain fever pain."}]}
BM25_QUERIES = ["Which drug reduces fever?", "diabetes screening", "aspirin insulin glucose", "unknownterm", "the of", "Fever fever FEVER pain"]


def reference_bm25(texts, query, k, k1=1.2, b=0.75):
    """BM25 straight from its definition, for the checks: [(row, score)] best first, ties to the lower row."""
    docs = [indexer.tokenize(t) for t in texts]
    average, df = sum(map(len, docs)) / len(docs), Counter()
    for doc in docs:
        df.update(set(doc))
    found = []
    for row, doc in enumerate(docs):
        counts, score = Counter(doc), 0.0
        for term in set(indexer.tokenize(query)):
            if counts[term]:
                idf = math.log(1 + (len(docs) - df[term] + 0.5) / (df[term] + 0.5))
                score += idf * counts[term] * (k1 + 1) / (counts[term] + k1 * (1 - b + b * len(doc) / average))
        if score > 0:
            found.append((row, score))
    return sorted(found, key=lambda x: (-x[1], x[0]))[:k]


class FakeQueryEncoder:
    name, dim = "fake", 3

    def describe(self):
        return {"encoder": "fake", "model": "fake/query", "dim": 3}

    def encode(self, items):
        return b"".join(struct.pack("<3e", *((0, 0, 1) if len(t) % 2 == 0 else (1, 1, 0))) for t in items)


class SearchCommandTests(unittest.TestCase):
    texts = [c["text"] for source in indexer.SOURCES for c in BM25_CORPUS[source]]

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        write_corpus(self.d, BM25_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, BM25_QUERIES)], "validation")
        write_questions(self.d, "medqa", QUESTIONS, "train")

    def tearDown(self):
        self.dir.cleanup()

    def bm25(self):
        indexer.build_index_main(["--data", self.d, "--encoder", "bm25"])

    def retrieved(self, method, split="validation"):
        return read_jsonl(os.path.join(self.d, "processed", "retrieval", method, f"{split}.jsonl"))

    def test_the_bm25_index_ranks_like_the_definition_and_the_report_records_its_files(self):
        self.bm25()
        with open(os.path.join(self.d, "processed", "index", "report.json"), encoding="utf-8") as f:
            report = json.load(f)["bm25"]
        self.assertEqual((report["rows"], report["row_ranges"]["cpg"], report["k1"], report["b"]), (6, [3, 5], 1.2, 0.75))
        self.assertEqual(report["files"]["docs.bin"]["sha256"], file_sha256(os.path.join(self.d, "processed", "index", "bm25", "docs.bin")))
        ids = [c["id"] for source in indexer.SOURCES for c in BM25_CORPUS[source]]
        with retriever.Bm25(os.path.join(self.d, "processed", "index", "bm25")) as index:
            self.assertEqual(index.ids, ids)
            for query in BM25_QUERIES:
                with self.subTest(query=query):
                    found, expected = index.search(query, 4), reference_bm25(self.texts, query, 4)
                    self.assertEqual([r for r, _ in found], [r for r, _ in expected])
                    for (_, a), (_, b) in zip(found, expected):
                        self.assertAlmostEqual(a, b, places=9)
            self.assertEqual([r for r, _ in index.search("diabetes screening", 2)], [3, 4])      # identical chunks: the lower row first

    def test_an_index_that_cannot_be_loaded_leaves_no_file_open(self):
        self.bm25()
        folder = os.path.join(self.d, "processed", "index", "bm25")
        write_text(os.path.join(folder, "ids.txt"), "only-one-id\n")                   # fewer ids than rows: the load stops
        opened = []
        def recording_open(path, *args, **kwargs):
            handle = open(path, *args, **kwargs)
            opened.append(handle)
            return handle
        with mock.patch.object(retriever, "open", recording_open, create=True), self.assertRaises(SystemExit):
            retriever.Bm25(folder)
        self.assertTrue([h for h in opened if h.mode == "rb"] and all(h.closed for h in opened))

    def test_retrieve_writes_the_hits_and_what_they_are_made_from_and_searches_the_test_split_only_whole(self):
        self.bm25()
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        ids = [c["id"] for source in indexer.SOURCES for c in BM25_CORPUS[source]]
        hits = self.retrieved("bm25")
        self.assertEqual([h["id"] for h in hits], [q["id"] for q in QUESTIONS[:len(BM25_QUERIES)]])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in hits],
                         [[ids[r] for r, _ in reference_bm25(self.texts, q, 3)] for q in BM25_QUERIES])
        with open(os.path.join(self.d, "processed", "retrieval", "bm25", "validation.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual(meta["hits_by_source"], dict(Counter(x["id"].split("-")[0] for h in hits for x in h["hits"])))
        self.assertTrue(sum(meta["hits_by_source"].values()) > 0)
        self.assertEqual((meta["k"], meta["split"], meta["limit"], meta["question_file_sha256"]),
                         (3, "validation", None, file_sha256(os.path.join(self.d, "processed", "medqa", "validation.jsonl"))))
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--limit", "2", "--split", "train"])
        self.assertEqual(len(self.retrieved("bm25", "train")), 2)
        write_questions(self.d, "medqa", QUESTIONS, "test")
        with self.assertRaises(SystemExit):                                      # the test split is searched whole, never in part
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--split", "test", "--limit", "2"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "bm25", "test.jsonl")))
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--split", "test", "--k", "3"])
        self.assertEqual([h["id"] for h in self.retrieved("bm25", "test")], [q["id"] for q in QUESTIONS])

    def test_an_interrupted_bm25_search_goes_on_where_it_stopped_and_gives_the_same_files_as_an_uninterrupted_one(self):
        self.bm25()
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        expected = self.retrieved("bm25")
        folder = os.path.join(self.d, "processed", "retrieval", "bm25")
        partial = os.path.join(folder, "validation.partial.jsonl")
        self.assertFalse(os.path.exists(partial))                                      # a finished search leaves no checkpoint
        real, calls = retriever.Bm25.search, []
        def breaking(index, text, k):
            if len(calls) == 3:
                raise KeyboardInterrupt
            calls.append(text)
            return real(index, text, k)
        os.remove(os.path.join(folder, "validation.jsonl"))
        with mock.patch.object(retriever.Bm25, "search", breaking), self.assertRaises(KeyboardInterrupt):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        self.assertTrue(os.path.isfile(partial))
        self.assertFalse(os.path.exists(os.path.join(folder, "validation.jsonl")))      # nothing half-finished is published
        with open(partial, "a", encoding="utf-8") as f:
            f.write('{"id": "half-writ')                                                # a kill in the middle of a line
        later = []
        def counting(index, text, k):
            later.append(text)
            return real(index, text, k)
        calls.clear()
        def breaking_after_one(index, text, k):                                         # a second interruption, one question later
            if len(calls) == 1:
                raise KeyboardInterrupt
            calls.append(text)
            return real(index, text, k)
        with mock.patch.object(retriever.Bm25, "search", breaking_after_one), self.assertRaises(KeyboardInterrupt):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        saved = read_jsonl(partial)
        self.assertEqual([r["id"] for r in saved[1:]], [q["id"] for q in QUESTIONS[:4]])    # each saved line belongs to its own question
        with open(partial, "w", encoding="utf-8") as f:                                 # a checkpoint whose questions are not the first ones
            for r in saved[:1] + [{**saved[1], "id": "medqa-validation-other"}] + saved[2:]:
                f.write(json.dumps(r) + "\n")
        with mock.patch.object(retriever.Bm25, "search", counting):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        self.assertEqual(len(later), len(BM25_QUERIES))                                 # started again, not trusted
        self.assertEqual(self.retrieved("bm25"), expected)
        os.remove(os.path.join(folder, "validation.jsonl"))
        with mock.patch.object(retriever.Bm25, "search", breaking_after_one), self.assertRaises(KeyboardInterrupt):
            calls.clear()
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        later.clear()
        with mock.patch.object(retriever.Bm25, "search", counting):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        self.assertEqual(len(later), len(BM25_QUERIES) - 1)                             # only the rest was searched
        self.assertEqual(self.retrieved("bm25"), expected)
        self.assertFalse(os.path.exists(partial))
        with mock.patch.object(retriever.Bm25, "search", breaking), self.assertRaises(KeyboardInterrupt):
            calls.clear()
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "3"])
        later.clear()
        with mock.patch.object(retriever.Bm25, "search", counting):                     # another k: the checkpoint is not used
            retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "2"])
        self.assertEqual(len(later), len(BM25_QUERIES))
        self.assertEqual([[x["id"] for x in h["hits"]] for h in self.retrieved("bm25")], [[x["id"] for x in h["hits"]][:2] for h in expected])

    def test_a_search_needs_the_committed_index_files_unchanged(self):
        with self.assertRaises(SystemExit):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25"])                 # no index report yet
        self.bm25()
        path = os.path.join(self.d, "processed", "index", "bm25", "tfs.bin")
        with open(path, "ab") as f:
            f.write(b"\x01\x00")
        with self.assertRaises(SystemExit):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25"])
        with self.assertRaises(SystemExit):
            retriever.retrieve_main(["--data", self.d, "--method", "medcpt"])               # no medcpt section

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_medcpt_retrieval_ranks_by_inner_product_of_the_query_and_chunk_vectors(self):
        with mock.patch.dict(indexer.ENCODERS, {"medcpt": lambda: FakeEncoder()}):
            indexer.build_index_main(["--data", self.d, "--batch-size", "2"])
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": FakeQueryEncoder}):
            retriever.retrieve_main(["--data", self.d, "--method", "medcpt", "--k", "2"])
        chunks = [c for source in indexer.SOURCES for c in BM25_CORPUS[source]]
        vectors = [fake_vector(article_input(c)) for c in chunks]
        expected = []
        for text in BM25_QUERIES:
            query = (0, 0, 1) if len(text) % 2 == 0 else (1, 1, 0)
            best = sorted(range(len(chunks)), key=lambda i: (-sum(a * b for a, b in zip(query, vectors[i])), i))[:2]
            expected.append([chunks[i]["id"] for i in best])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in self.retrieved("medcpt")], expected)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_a_query_encoder_returning_the_wrong_number_of_bytes_stops_the_search(self):
        with mock.patch.dict(indexer.ENCODERS, {"medcpt": lambda: FakeEncoder()}):
            indexer.build_index_main(["--data", self.d, "--batch-size", "2"])
        short = FakeQueryEncoder()
        short.encode = lambda items: FakeQueryEncoder.encode(short, items)[:-1]
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": lambda: short}), self.assertRaises(SystemExit):
            retriever.retrieve_main(["--data", self.d, "--method", "medcpt"])
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medcpt", "validation.jsonl")))

    def fusion_ready(self):
        with mock.patch.dict(indexer.ENCODERS, {"medcpt": lambda: FakeEncoder()}):
            indexer.build_index_main(["--data", self.d, "--batch-size", "2"])
        self.bm25()
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": FakeQueryEncoder}):
            retriever.retrieve_main(["--data", self.d, "--method", "medcpt", "--k", "100"])
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "100"])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_a_fusion_search_fuses_the_saved_component_searches_and_records_where_it_comes_from(self):
        self.fusion_ready()
        for mode in ("rank", "score"):
            method = f"bm25+medcpt.{mode}"
            retriever.retrieve_main(["--data", self.d, "--method", method, "--k", "3"])
            folder = os.path.join(self.d, "processed", "retrieval")
            parts = [{h["id"]: [(x["id"], x["score"]) for x in h["hits"]] for h in self.retrieved(c)} for c in ("bm25", "medcpt")]
            for hit in self.retrieved(method):
                self.assertEqual([x["id"] for x in hit["hits"]], [c for c, _ in retriever.fuse([p[hit["id"]] for p in parts], mode, 3)])
            with open(os.path.join(folder, method, "validation.json"), encoding="utf-8") as f:
                meta = json.load(f)
            self.assertEqual(meta["components"], {c: file_sha256(os.path.join(folder, c, "validation.jsonl")) for c in ("bm25", "medcpt")})
            self.assertEqual(meta["fusion"]["mode"], mode)
            self.assertTrue(all(name.startswith(("bm25/", "medcpt/")) for name in meta["index_files"]))
            self.assertEqual(meta["limit"], None)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_a_fusion_refuses_missing_short_partial_or_changed_component_searches_and_writes_nothing(self):
        self.fusion_ready()
        out = os.path.join(self.d, "processed", "retrieval", "bm25+medcpt.rank", "validation.jsonl")
        fuse = lambda *extra: retriever.retrieve_main(["--data", self.d, "--method", "bm25+medcpt.rank", *extra])      # noqa: E731
        with self.assertRaises(SystemExit):
            retriever.retrieve_main(["--data", self.d, "--method", "bm25+medcpt+bge.rank"])                  # no bge search
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "10"])                         # kept fewer than the pool
        with self.assertRaises(SystemExit):
            fuse()
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "100", "--limit", "2"])        # a partial search
        with self.assertRaises(SystemExit):
            fuse()
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "100"])
        with open(os.path.join(self.d, "processed", "medqa", "validation.jsonl"), "ab") as f:                # other questions now
            f.write(b"\n")
        with self.assertRaises(SystemExit):
            fuse()
        self.assertFalse(os.path.exists(out))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_a_fusion_is_stale_when_a_component_is_searched_again_and_the_rag_run_and_status_notice(self):
        self.fusion_ready()
        retriever.retrieve_main(["--data", self.d, "--method", "bm25+medcpt.rank", "--k", "3"])
        write_json(os.path.join(self.d, "processed", "medqa", "report.json"), {"splits": {
            split: {"sha256": file_sha256(os.path.join(self.d, "processed", "medqa", "validation.jsonl")) if split == "validation" else "-",
                    "written": 0} for split in ("train", "validation", "test")}})
        hits, info = baseline_rag.load_hits(self.d, "bm25+medcpt.rank", "validation", 2)
        self.assertEqual(hits, {h["id"]: [x["id"] for x in h["hits"]][:2] for h in self.retrieved("bm25+medcpt.rank")})
        self.assertEqual(info["method"], "bm25+medcpt.rank")
        row = lambda: {stage: level for level, stage, _ in status.check_pipeline(self.d, os.path.join(self.d, "results"))}[     # noqa: E731
            "search bm25+medcpt.rank validation"]
        self.assertEqual(row(), "ok")
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", "--k", "100", "--limit", "2"])      # a component changes
        with self.assertRaises(SystemExit):
            baseline_rag.load_hits(self.d, "bm25+medcpt.rank", "validation", 2)
        self.assertEqual(row(), "PROBLEM")


LEAK_CHUNK = "The Quick Brown Fox jumps over the lazy Dog near the old river bank today."
LEAK_CORPUS = {"textbooks": [{"id": "textbook-a-00000", "text": LEAK_CHUNK}],
               "cpg": [{"id": "cpg-g-00000", "text": "Screen every adult for diabetes at the first visit and then each year."}],
               "pubmed": [{"id": "pubmed-1-00000", "text": "Unrelated words about renal physiology and sodium handling in the nephron."}]}


class CheckLeakageTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        write_corpus(self.d, LEAK_CORPUS)
        make = lambda i, text: {"id": i, "question": text, "options": {"A": "x", "B": "y"}, "answer": "A"}      # noqa: E731
        write_questions(self.d, "medqa", [make("v0", "A patient says: the QUICK brown fox jumps over the lazy dog, near the old river!"),
                                          make("v1", "Screen every adult for diabetes at the first visit and then each year."),
                                          make("v2", "Which drug is best?"),
                                          make("v3", "Fox jumps over the lazy dog near the old river bank today"),         # the last 12 words
                                          make("v4", "Fox jumps over the lazy dog near the old river bank today")], "validation")
        write_questions(self.d, "medqa", [make("t0", "Nothing here matches the corpus at all, not even a little bit, honestly speaking today.")], "test")
        write_questions(self.d, "medqa", [make("r0", "Renal physiology and sodium handling in the nephron are unrelated words.")], "train")

    def tearDown(self):
        self.dir.cleanup()

    def run_check(self, *args):
        corpus.check_leakage_main(["--data", self.d, *args])
        with open(os.path.join(self.d, "processed", "corpus", "leakage.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_runs_of_shared_words_are_found_by_source_ignoring_case_and_punctuation_and_only_ids_are_written(self):
        report = self.run_check()
        valid = report["splits"]["validation"]
        self.assertEqual((valid["questions"], valid["shorter_than_12_words"], valid["with_a_shared_run"], valid["with_half_of_their_runs_shared"]),
                         (5, 1, 4, 3))
        self.assertEqual((valid["by_source"], valid["first_ids_with_a_shared_run"], valid["first_ids_with_half_shared"]),
                         ({"textbooks": 3, "cpg": 1, "pubmed": 0}, ["v0", "v1", "v3", "v4"], ["v1", "v3", "v4"]))
        self.assertEqual(report["splits"]["test"]["with_a_shared_run"], 0)
        self.assertEqual(report["splits"]["train"]["with_a_shared_run"], 0)                  # only 6 words in common: below the run length
        self.assertEqual(report["corpus"]["cpg"], file_sha256(os.path.join(self.d, "processed", "corpus", "cpg.jsonl")))
        self.assertEqual(report["question_files"]["test"], file_sha256(os.path.join(self.d, "processed", "medqa", "test.jsonl")))
        with open(os.path.join(self.d, "processed", "corpus", "leakage.json"), encoding="utf-8") as f:
            text = f.read().lower()
        self.assertNotIn("fox", text)
        self.assertNotIn("screen every", text)

    def test_a_shorter_run_finds_more_and_bad_input_stops_the_command(self):
        self.assertEqual(self.run_check("--words", "5")["splits"]["train"]["with_a_shared_run"], 1)
        with self.assertRaises(SystemExit):
            corpus.check_leakage_main(["--data", self.d, "--words", "0"])
        with open(os.path.join(self.d, "processed", "corpus", "pubmed.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": "pubmed-2-00000", "text": "Changed."}) + "\n")
        with self.assertRaises(SystemExit):                                              # the corpus differs from its report
            corpus.check_leakage_main(["--data", self.d])


class BaselineRagCommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        self.sent = []
        write_corpus(self.d, BM25_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, BM25_QUERIES)], "validation")
        indexer.build_index_main(["--data", self.d, "--encoder", "bm25"])
        self.retrieve("--k", "3")

    def tearDown(self):
        self.dir.cleanup()

    def retrieve(self, *args):
        retriever.retrieve_main(["--data", self.d, "--method", "bm25", *args])

    def command(self, *args):
        class Recording(FakeClient):
            def ask(client, text):
                self.sent.append(text)
                return FakeClient.ask(client, text)
        with mock.patch.object(baseline_rag, "Client", Recording), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return baseline_rag.baseline_rag_main(["--model", "llama-3.1-8b-instruct", "--method", "bm25", "--data", self.d,
                                                   "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file", *args])

    def test_a_dry_run_shows_the_prompt_with_the_retrieved_passages_and_needs_no_key_or_money(self):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("baseline-rag", "INFO") as logs, mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(self.command("--k", "2", "--dry-run"), 0)
        finally:
            logging.disable(logging.INFO)
        text = "\n".join(logs.output)
        self.assertIn("config_sha256", text)
        self.assertIn("[1] Aspirin reduces fever and pain in adults.", text)                 # the best hit for the first question
        self.assertNotIn("[3]", text)
        with self.assertRaises(SystemExit):
            self.command("--k", "2")                                                           # no --allow-paid
        self.assertFalse(os.path.exists(os.path.join(self.d, "results", "experiments.jsonl")))

    def test_the_test_split_runs_only_a_frozen_configuration_once_and_a_dry_run_never_shows_its_questions(self):
        write_questions(self.d, "medqa", [{**q, "question": f"Secret test question {i} aspirin"} for i, q in enumerate(QUESTIONS)], "test")
        results = os.path.join(self.d, "results")
        with self.assertRaises(SystemExit):                                                    # not searched yet
            self.command("--split", "test", "--k", "2", "--dry-run")
        self.retrieve("--k", "3", "--split", "test")
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("baseline-rag", "INFO") as logs:
                self.command("--split", "test", "--k", "2", "--dry-run")
        finally:
            logging.disable(logging.INFO)
        text = "\n".join(logs.output)
        self.assertNotIn("Secret test question", text)
        self.assertNotIn("[1]", text)                                                          # no prompt is shown
        frozen = text.split("config_sha256 ")[1].split()[0]
        with self.assertRaises(SystemExit):
            self.command("--split", "test", "--k", "2", "--limit", "2", "--dry-run")           # a limit is for validation only
        with self.assertRaises(SystemExit):                                                    # no frozen protocol yet
            self.command("--split", "test", "--k", "2", "--allow-paid")
        write_json(os.path.join(results, "final_protocol.json"), {"runs": [{"config_sha256": "0" * 64}]})
        with self.assertRaises(SystemExit):                                                    # this configuration is not frozen
            self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(self.sent, [])
        write_json(os.path.join(results, "final_protocol.json"), {"runs": [{"config_sha256": frozen}]})
        with self.assertRaises(SystemExit):                                                    # another k is another configuration
            self.command("--split", "test", "--k", "3", "--allow-paid")
        self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(len(self.sent), 6)
        with self.assertRaises(SystemExit):                                                    # a completed test run is never repeated
            self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(len(self.sent), 6)
        folder = os.path.join(results, "baseline_rag", "medqa", "test", "llama-3.1-8b-instruct__bm25-k2")
        self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), 6)
        self.assertEqual([(r["split"], r["status"], r["config_sha256"]) for r in read_jsonl(os.path.join(results, "experiments.jsonl"))],
                         [("test", "complete", frozen)])

    def test_a_run_saves_each_answer_with_its_chunks_in_a_folder_named_by_model_method_and_k_and_is_recorded(self):
        self.command("--k", "2", "--allow-paid")
        folder = os.path.join(self.d, "results", "baseline_rag", "medqa", "validation", "llama-3.1-8b-instruct__bm25-k2")
        predictions = read_jsonl(os.path.join(folder, "predictions.jsonl"))
        hits = {r["id"]: [h["id"] for h in r["hits"]][:2] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "bm25", "validation.jsonl"))}
        self.assertEqual({p["id"]: p["context_ids"] for p in predictions}, hits)
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual((info["status"], info["settings"]["system"], info["settings"]["retrieval"]["k"], info["settings"]["prompt"]),
                         ("complete", "baseline_rag", 2, "rag_baseline_v1"))
        self.assertEqual(evaluate.evaluate_folder(folder, self.d)["accuracy"], 1.0)
        self.assertEqual(len(self.sent), 6)
        self.assertTrue(all("Here are some retrieved documents" in text and text.endswith(llm_only.ANSWER_FORMAT) for text in self.sent))
        self.assertIn("[2] Fever pain fever pain.", self.sent[0])                                # the second hit of the first question
        self.assertEqual([r["id"] for r in predictions], [q["id"] for q in QUESTIONS])
        self.assertEqual([(r["system"], r["status"]) for r in read_jsonl(os.path.join(self.d, "results", "experiments.jsonl"))],
                         [("baseline_rag", "complete")])
        self.command("--k", "3", "--allow-paid")                                                # another k: another folder, not a clash
        self.assertEqual(len(os.listdir(os.path.dirname(folder))), 2)

    def test_every_system_reads_with_the_one_study_rule_which_is_recorded_changeable_and_applied_again_by_evaluate(self):
        class Doubled(FakeClient):
            def ask(self, text):
                return {**FakeClient.ask(self, text), "text": "Reasoning.\nFinal answer: Answer: A"}
        results = os.path.join(self.d, "results")
        def rag(*extra):
            with mock.patch.object(baseline_rag, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
                baseline_rag.baseline_rag_main(["--model", "llama-3.1-8b-instruct", "--method", "bm25", "--k", "2", "--allow-paid", "--data", self.d,
                                                "--results", results, "--env-file", "no-such-file", *extra])
        rag()
        folder = os.path.join(results, "baseline_rag", "medqa", "validation", "llama-3.1-8b-instruct__bm25-k2")
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["answer_rule_at_run"], llm_only.STUDY_RULE)
        self.assertEqual(llm_only.STUDY_RULE, "standard")
        self.assertTrue(all(p["valid"] and p["pred"] == "A" for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))))
        with mock.patch.object(llm_only, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):    # closed-book: the same rule
            llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--allow-paid", "--data", self.d, "--results", results, "--env-file", "no-such-file"])
        closed = os.path.join(results, "llm_only", "medqa", "validation", "llama-3.1-8b-instruct")
        self.assertTrue(all(p["valid"] for p in read_jsonl(os.path.join(closed, "predictions.jsonl"))))
        for run in (folder, closed):
            self.assertEqual(evaluate.evaluate_folder(run, self.d)["accuracy"], 1.0)                    # the study rule (written)
        before = open(folder + os.sep + "report.json", "rb").read()
        def strict(text, letters):                                                                       # another rule that reads nothing
            return None
        with mock.patch.dict(llm_only.ANSWER_RULES, {"strict": strict}):
            shown = evaluate.evaluate_folder(folder, self.d, answer_rule="strict")
            [row] = evaluate.compare_pairs([(folder, closed)], self.d, answer_rule="strict")                 # both sides read with that rule
        self.assertEqual((shown["accuracy"], shown["readable_answers"], shown["answer_rule"]), (0.0, 0, "strict"))
        self.assertEqual(open(folder + os.sep + "report.json", "rb").read(), before)                    # only the study's reading is written
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (0.0, 0.0))
        [row] = evaluate.compare_pairs([(folder, closed)], self.d)                                       # the study's rule by default
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (1.0, 1.0))
        with mock.patch.dict(llm_only.ANSWER_RULES, {"strict": strict}), mock.patch.object(llm_only, "STUDY_RULE", "strict"):   # change the rule in one place
            self.assertEqual(evaluate.evaluate_folder(folder, self.d, answer_rule="study")["answer_rule"], "strict")
            self.assertEqual(evaluate.evaluate_folder(folder, self.d, answer_rule="study")["accuracy"], 0.0)
        self.assertEqual(evaluate.evaluate_folder(folder, self.d)["accuracy"], 1.0)                      # and back; the saved replies never changed
        rag("--limit", "1")                                                                              # a finished run is not asked again

    def test_a_limit_asks_only_the_first_questions_and_the_same_command_without_it_finishes_the_run_at_no_repeat_cost(self):
        folder = os.path.join(self.d, "results", "baseline_rag", "medqa", "validation", "llama-3.1-8b-instruct__bm25-k2")
        self.command("--k", "2", "--allow-paid", "--limit", "2")
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual((info["status"], info["answered"], len(self.sent)), ("stopped", 2, 2))
        self.assertEqual([r["id"] for r in read_jsonl(os.path.join(folder, "predictions.jsonl"))], [q["id"] for q in QUESTIONS[:2]])
        self.command("--k", "2", "--allow-paid", "--limit", "1")                              # already more than 1 answered: nothing asked
        self.assertEqual(len(self.sent), 2)
        self.command("--k", "2", "--allow-paid")                                              # the rest only
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["status"], "complete")
        self.assertEqual((len(self.sent), len(read_jsonl(os.path.join(folder, "predictions.jsonl")))), (len(QUESTIONS), len(QUESTIONS)))
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--allow-paid", "--limit", "0")

    def test_the_search_results_must_be_complete_current_and_deep_enough(self):
        with self.assertRaises(SystemExit):
            self.command("--k", "4", "--allow-paid")                                           # retrieve kept only 3 per question
        self.retrieve("--limit", "2", "--k", "3")
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--allow-paid")                                           # a partial search
        self.retrieve("--k", "3")
        write_questions(self.d, "medqa", QUESTIONS[:-1], "validation")
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--allow-paid")                                           # the questions changed since the search
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, BM25_QUERIES)], "validation")
        with open(os.path.join(self.d, "processed", "index", "bm25", "tfs.bin"), "ab") as f:
            f.write(b"\x01\x00")
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--allow-paid")                                           # the index changed
        self.assertFalse(os.path.exists(os.path.join(self.d, "results", "baseline_rag")))

    def test_each_check_of_the_search_results_stops_the_command_on_its_own(self):
        retrieval = os.path.join(self.d, "processed", "retrieval", "bm25")
        with open(os.path.join(retrieval, "validation.json"), encoding="utf-8") as f:
            meta = json.load(f)
        hits = read_jsonl(os.path.join(retrieval, "validation.jsonl"))
        questions = [{**q, "question": text} for q, text in zip(QUESTIONS, BM25_QUERIES)]
        cases = {"a search made with --limit": lambda: write_json(os.path.join(retrieval, "validation.json"), {**meta, "limit": 6}),
                 "other question text, same ids": lambda: write_questions(self.d, "medqa", [{**questions[0], "question": "Changed."}, *questions[1:]],
                                                                          "validation"),
                 "another index than the one searched": lambda: write_json(os.path.join(retrieval, "validation.json"),
                                                                           {**meta, "index_files": {**meta["index_files"], "docs.bin": "0" * 64}}),
                 "a question without hits": lambda: utils.write_jsonl(os.path.join(retrieval, "validation.jsonl"), hits[:-1])}
        for name, damage in cases.items():
            with self.subTest(name):
                damage()
                with self.assertRaises(SystemExit):
                    self.command("--k", "2", "--allow-paid")
                write_json(os.path.join(retrieval, "validation.json"), meta)
                utils.write_jsonl(os.path.join(retrieval, "validation.jsonl"), hits)
                write_questions(self.d, "medqa", questions, "validation")
        self.command("--k", "2", "--allow-paid")                                                 # undamaged: runs


class StatusTests(unittest.TestCase):
    def build(self, d):
        """A small but complete pipeline in d: questions with their report, corpus, BM25 index, search, leakage report, one finished run."""
        self.results = os.path.join(d, "results")
        questions = [{**q, "question": text} for q, text in zip(QUESTIONS, BM25_QUERIES)]
        report = {"splits": {}}
        for split in ("train", "validation", "test"):
            path = write_questions(d, "medqa", questions, split)
            report["splits"][split] = {"sha256": file_sha256(path), "written": len(questions)}
        write_json(os.path.join(d, "processed", "medqa", "report.json"), report)
        write_corpus(d, BM25_CORPUS)
        indexer.build_index_main(["--data", d, "--encoder", "bm25"])
        retriever.retrieve_main(["--data", d, "--method", "bm25", "--k", "3"])
        corpus.check_leakage_main(["--data", d])
        with mock.patch.object(baseline_rag, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            baseline_rag.baseline_rag_main(["--model", "llama-3.1-8b-instruct", "--method", "bm25", "--k", "2", "--allow-paid", "--data", d,
                                            "--results", self.results, "--env-file", "no-such-file"])
        self.run_folder = os.path.join(self.results, "baseline_rag", "medqa", "validation", "llama-3.1-8b-instruct__bm25-k2")

    def levels(self, d, **kwargs):
        return {stage: level for level, stage, _ in status.check_pipeline(d, self.results, **kwargs)}

    def test_a_complete_pipeline_has_no_problem_and_only_the_missing_dense_indexes_are_to_do(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            levels = self.levels(d)
            self.assertEqual({s for s, level in levels.items() if level != "ok"}, {"index medcpt", "index bge"})
            self.assertEqual((levels["index medcpt"], levels["index bge"]), ("TODO", "TODO"))
            self.assertEqual(status.status_main(["--data", d, "--results", self.results]), 0)

    def test_each_kind_of_damage_is_reported_as_a_problem_or_a_job_to_do(self):
        def append(path, data=b"\n"):
            with open(path, "ab") as f:
                f.write(data)
        corpus_file = lambda d: os.path.join(d, "processed", "corpus", "cpg.jsonl")                  # noqa: E731
        damage = {
            "a changed question file": (lambda d: append(os.path.join(d, "processed", "medqa", "test.jsonl"), b" "),
                                        {"medqa test": "PROBLEM", "leakage check": "PROBLEM", "search bm25 validation": "ok"}),
            "a changed corpus file": (lambda d: append(corpus_file(d), b" "), {"corpus cpg": "PROBLEM"}),
            "a changed index file": (lambda d: append(os.path.join(d, "processed", "index", "bm25", "docs.bin"), b"\x00"),
                                     {"index bm25": "PROBLEM"}),
            "a missing index file": (lambda d: os.remove(os.path.join(d, "processed", "index", "bm25", "tfs.bin")), {"index bm25": "PROBLEM"}),
            "a corpus rebuilt after the index": (lambda d: update_corpus_sha(d), {"index bm25": "PROBLEM", "leakage check": "PROBLEM"}),
            "a partial search": (lambda d: retriever.retrieve_main(["--data", d, "--method", "bm25", "--limit", "2"]),
                                 {"search bm25 validation": "TODO"}),
            "a search of other questions": (lambda d: edit_search_meta(d), {"search bm25 validation": "PROBLEM"}),
            "a half-written answer": (lambda d: append(os.path.join(self.run_folder, "predictions.jsonl"), b'{"id": "q9", "pr'),
                                      {"run baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25-k2": "PROBLEM"}),
            "a stopped run": (lambda d: stop_run(self.run_folder), {"run baseline_rag/medqa/validation/llama-3.1-8b-instruct__bm25-k2": "TODO"}),
        }

        def update_corpus_sha(d):
            path = os.path.join(d, "processed", "corpus", "report.json")
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
            report["cpg"]["sha256"] = "0" * 64
            write_json(path, report)

        def edit_search_meta(d):
            path = os.path.join(d, "processed", "retrieval", "bm25", "validation.json")
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            write_json(path, {**meta, "question_file_sha256": "0" * 64})

        def stop_run(folder):
            with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
                info = json.load(f)
            write_json(os.path.join(folder, "run.json"), {**info, "status": "stopped", "answered": 3})

        for name, (hurt, expected) in damage.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                self.build(d)
                hurt(d)
                levels = self.levels(d)
                for stage, level in expected.items():
                    self.assertEqual(levels[stage], level, stage)
                self.assertEqual(status.status_main(["--data", d, "--results", self.results]),
                                 1 if "PROBLEM" in expected.values() else 0)

    def test_quick_does_not_hash_the_large_index_files(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            with open(os.path.join(d, "processed", "index", "bm25", "docs.bin"), "ab") as f:
                f.write(b"\x00")
            self.assertEqual(self.levels(d, quick=True)["index bm25"], "ok")
            self.assertEqual(self.levels(d)["index bm25"], "PROBLEM")
