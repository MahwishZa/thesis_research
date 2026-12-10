"""Integration tests: the modules working together through the command functions, on temporary files (prepare and
prepare-medqa and build-corpus -> raw files, processed files and reports, with the downloads replaced by local fakes; the closed command -> its guard against paid calls and its dry run; run folders -> evaluate and compare).
No network, no key, no credit."""
import gzip
import hashlib
import importlib.util
import json
import logging
import math
import os
import shutil
import struct
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest import mock

from src import utils
from src.data import preprocessing
from src.data.preprocessing import load_questions
from src.evaluation import evaluate
from src.models import model as models
from src.models.embeddings import article_input
from src import runner
from src.models import filter as flt
from src.pipelines import baseline, no_retrieval, standard
from collections import Counter

from src.retrieval import corpus, indexer, retriever
from src.utils import file_sha256, read_jsonl, text_sha256, write_json, write_jsonl, write_text
from tests.acceptance import check_pipeline, print_status
from tests.unit import PUBMED_XML, medqa_row, selfbiorag_archive

QUESTIONS = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]


def write_questions(folder, name, questions, split=None):
    path = preprocessing.question_file(folder, name, split)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    return path



def run_closed(*args, **kwargs):
    """runner.run with the closed-book prompt, as the closed command uses it."""
    return runner.run(*args, make_prompt=runner.no_retrieval_prompt, **kwargs)


class NoRetrievalCommandTests(unittest.TestCase):
    def test_a_paid_run_needs_allow_paid_and_a_dry_run_needs_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            with self.assertRaises(SystemExit):
                no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d])
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--dry-run"]), 0)


class FakeClient:
    """Stands in for the paid model: answers A to every question."""
    def __init__(self, name, log=None):
        pass

    def ask(self, text):
        return {"text": "Reasoning.\nAnswer: A", "finish_reason": "stop", "served_by": "fake@host", "tokens_in": 10, "tokens_out": 5}


class TestLockAndRecordTests(unittest.TestCase):
    def command(self, d, *args):
        with mock.patch.object(models, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--results", os.path.join(d, "results"),
                                           "--env-file", "no-such-file", *args])

    def config(self, d, split):
        logging.disable(logging.NOTSET)              # the test package silences INFO lines; this test reads them
        try:
            with self.assertLogs("no_retrieval", "INFO") as logs:
                self.command(d, "--split", split, "--dry-run")
        finally:
            logging.disable(logging.INFO)
        return logs.output[0].split("config_sha256 ")[1].split()[0], logs.output

    def test_the_train_split_can_be_asked_for_a_format_check_without_the_test_lock(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "train")
            self.command(d, "--split", "train", "--limit", "2", "--allow-paid")
            folder = os.path.join(d, "results", "no_retrieval", "medqa", "train", "llama-3.1-8b-instruct")
            self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), 2)
            self.assertEqual(read_jsonl(os.path.join(d, "results", "experiments.jsonl"))[-1]["split"], "train")      # recorded like every run
            self.command(d, "--split", "train", "--allow-paid")                                                   # the same command finishes it
            self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), len(QUESTIONS))

    def test_a_limit_is_not_for_the_test_split(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            write_questions(d, "medqa", QUESTIONS, "test")
            with self.assertRaises(SystemExit):
                self.command(d, "--split", "test", "--limit", "3", "--dry-run")
            self.command(d, "--limit", "3", "--allow-paid")
            self.assertEqual(len(read_jsonl(os.path.join(d, "results", "no_retrieval", "medqa", "validation", "llama-3.1-8b-instruct", "predictions.jsonl"))), 3)

    def test_the_test_split_runs_only_a_frozen_configuration_and_only_once_and_every_run_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            write_questions(d, "medqa", [{**q, "question": f"Secret test question {i}"} for i, q in enumerate(QUESTIONS)], "test")
            self.command(d, "--split", "validation", "--allow-paid")
            validation_run = os.path.join(d, "results", "no_retrieval", "medqa", "validation", "llama-3.1-8b-instruct")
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
            self.assertTrue(os.path.isfile(os.path.join(d, "results", "no_retrieval", "medqa", "test", "llama-3.1-8b-instruct", "run.json")))

    def test_a_stopped_run_is_recorded_too(self):
        with tempfile.TemporaryDirectory() as d:
            registry = os.path.join(d, "experiments.jsonl")
            def failing(text):
                raise runner.ApiError("HTTP 402: no credit")
            with self.assertRaises(SystemExit):
                run_closed(QUESTIONS, failing, os.path.join(d, "run"), {"system": "no_retrieval", "dataset": "medqa", "split": "validation", "model": "m"},
                             registry=registry)
            self.assertEqual([(r["status"], r["answered"]) for r in read_jsonl(registry)], [("stopped", 0)])


class EvaluateAndCompareTests(unittest.TestCase):
    def test_evaluate_refuses_an_unfinished_run_or_changed_questions_and_compare_needs_the_same_questions(self):
        with tempfile.TemporaryDirectory() as d:
            qs = [{"id": f"q{i}", "dataset": "medqa", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(4)]
            qpath = write_questions(d, "medqa", qs)
            settings = {"system": "no_retrieval", "dataset": "medqa", "split": "test", "questions_sha256": text_sha256(qpath), "model": "m"}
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


PMC_RULE = "=" * 30
PMC_SENTENCE = "The patient was treated with the drug and the results of the trial were reported in the journal. "


def pmc_text(body):
    return (f"\nJOURNAL INFORMATION\n{PMC_RULE}\nNLM Title Abbreviation: J Test\n\nARTICLE INFORMATION\n{PMC_RULE}\nPMCID: PMC1\n\n"
            f"A Title\n\nAuthor One 1\n\n\x9f{PMC_RULE}\x9f\n{body}")


def pmc_article_files(key, body, **flags):
    text = pmc_text(body)
    meta = {"pmcid": key.split(".")[0], "version": 1, "pmid": 1, "doi": None, "title": f"Title of {key}", "citation": "J Test. 2024;1:1",
            "is_pmc_openaccess": True, "is_manuscript": False, "is_historical_ocr": False, "is_retracted": False, "license_code": "CC BY",
            "text_url": f"s3://pmc-oa-opendata/{key}/{key}.txt?md5={hashlib.md5(text.encode()).hexdigest()}",
            "media_urls": ["s3://pmc-oa-opendata/x.jpg?md5=0"], **flags}
    return meta, text


GOOD_BODY = "Introduction\n" + PMC_SENTENCE * 12 + "\nTable 1\tcol\tcol\nResults\n" + PMC_SENTENCE * 3 + "\nReferences\n1 Smith J 2020 10.1/abc\n"


def pmc_bucket_articles():
    return {"PMC4000001.1": pmc_article_files("PMC4000001.1", GOOD_BODY),
            "PMC4000002.1": pmc_article_files("PMC4000002.1", GOOD_BODY, is_retracted=True),
            "PMC4000003.1": pmc_article_files("PMC4000003.1", PMC_SENTENCE * 12),
            "PMC4000004.1": pmc_article_files("PMC4000004.1", GOOD_BODY),
            "PMC11000001.1": pmc_article_files("PMC11000001.1", "肺癌 是 全世界 癌症 死亡 的 首要 原因 " * 20),
            "PMC11000002.1": pmc_article_files("PMC11000002.1", "Brief editorial text."),
            "PMC11000003.1": pmc_article_files("PMC11000003.1", GOOD_BODY.replace("Results", "Findings"))}


class FakeBucket:
    """The PMC bucket over HTTPS: listings (CommonPrefixes after start-after, like S3), the JSON and the text file of each article."""
    def __init__(self, articles):
        self.articles, self.requests, self.fail_on = articles, [], None

    def http_bytes(self, url):
        self.requests.append(url)
        rest = url[len(corpus.PMC_BUCKET):]
        if rest.startswith("?"):
            query = urllib.parse.parse_qs(rest[1:])
            after, take = query["start-after"][0], int(query["max-keys"][0])
            prefixes = [k + "/" for k in sorted(self.articles) if k + "/" > after][:take]
            if len(prefixes) < take:
                prefixes += ["metadata/", "inventory-reports/"][:take - len(prefixes)]
            xml = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
            return f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{xml}</ListBucketResult>'.encode()
        key, name = rest.split("/")
        if self.fail_on == key:
            raise RuntimeError("the network broke")
        if key not in self.articles:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        meta, text = self.articles[key]
        return json.dumps(meta).encode() if name.endswith(".json") else text.encode()


class PmcBuildTests(unittest.TestCase):
    def setUp(self):
        self.bucket = FakeBucket(pmc_bucket_articles())
        patches = (mock.patch.object(utils, "http_bytes", self.bucket.http_bytes), mock.patch.object(corpus, "PMC_TAKE", 3))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def build(self, d, *args):
        return corpus.build_corpus_main(["--data", d, "--source", "pmc", "--pmc-articles", "6", *args])

    def test_the_candidates_come_from_probes_spread_over_the_accession_numbers_and_only_article_folders_count(self):
        self.assertEqual(corpus.pmc_candidates(6), ["PMC4000001.1", "PMC4000002.1", "PMC4000003.1", "PMC11000001.1", "PMC11000002.1", "PMC11000003.1"])
        self.assertEqual([u for u in self.bucket.requests if "PMC3500001.1/" in u and "max-keys=3" in u and "delimiter=/" in u].__len__(), 1)
        self.assertEqual(len([u for u in self.bucket.requests if "PMC10500001.1/" in u]), 1)           # two probes: a quarter and three quarters
        with mock.patch.object(corpus, "PMC_TAKE", 5):                                                    # two probes that both see the same two folders
            self.bucket.articles = {k: v for k, v in self.bucket.articles.items() if k in ("PMC4000001.1", "PMC4000002.1")}
            self.assertEqual(corpus.pmc_candidates(10), ["PMC4000001.1", "PMC4000002.1"])
            self.bucket.articles["PMC4000001.2"] = pmc_article_files("PMC4000001.2", GOOD_BODY)                 # a second version of the first article
            self.assertEqual(corpus.pmc_candidates(10), ["PMC4000001.1", "PMC4000002.1"])                      # is not a candidate of its own
        self.bucket.articles = {}
        self.assertEqual(corpus.pmc_candidates(6), [])                                                    # "metadata/" and "inventory-reports/" are not articles

    def test_only_open_access_unretracted_versions_with_a_matching_text_file_are_taken(self):
        record, why = corpus.pmc_article("PMC4000001.1")
        self.assertEqual((why, record["key"], record["text"] == self.bucket.articles["PMC4000001.1"][1]), (None, "PMC4000001.1", True))
        self.assertNotIn("media_urls", record["meta"])
        self.assertEqual(record["meta"]["license_code"], "CC BY")
        for key, flags, reason in (("PMC4000002.1", {"is_retracted": True}, "retracted"), ("PMC4000003.1", {"is_pmc_openaccess": False}, "not_open_access"),
                                   ("PMC4000004.1", {"is_historical_ocr": True}, "historical_ocr_scan"), ("PMC11000001.1", {"text_url": None}, "no_text_file")):
            self.bucket.articles[key] = (self.bucket.articles[key][0] | flags, self.bucket.articles[key][1])
            self.assertEqual(corpus.pmc_article(key), (None, reason))
        self.assertEqual(corpus.pmc_article("PMC99.1"), (None, "no_json"))
        meta, text = self.bucket.articles["PMC11000002.1"]
        self.bucket.articles["PMC11000002.1"] = (meta, text + "changed")                                   # the file no longer matches its MD5
        with self.assertRaises(SystemExit):
            corpus.pmc_article("PMC11000002.1")
        self.bucket.articles["PMC11000003.1"] = (self.bucket.articles["PMC11000003.1"][0], "\x9f")          # (a text that is not UTF-8 is skipped)
        meta = self.bucket.articles["PMC11000003.1"][0]
        self.bucket.articles["PMC11000003.1"] = (meta | {"text_url": f"s3://x/y.txt?md5={hashlib.md5(b'abc').hexdigest()}"}, "abc")
        self.assertEqual(corpus.pmc_article("PMC11000003.1")[1], None)

    def test_the_build_cuts_each_article_chunks_it_and_reports_what_was_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            chunks = read_jsonl(os.path.join(d, "processed", "corpus", "pmc.jsonl"))
            with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                report = json.load(f)["pmc"]
            raw = read_jsonl(os.path.join(d, "raw", "pmc", "articles.jsonl"))
            with open(os.path.join(d, "raw", "pmc", "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
        self.assertEqual([r["key"] for r in raw], ["PMC4000001.1", "PMC4000003.1", "PMC11000001.1", "PMC11000002.1", "PMC11000003.1"])   # the candidates in order, minus the retracted
        self.assertEqual((manifest["articles_asked_for"], manifest["downloaded_articles"], manifest["candidates"], manifest["skipped"]), (6, 5, 6, {"retracted": 1}))
        self.assertEqual({c["doc_id"] for c in chunks}, {"PMC4000001", "PMC4000003", "PMC11000003"})       # the Chinese and the short article are skipped
        first = [c for c in chunks if c["doc_id"] == "PMC4000001"]
        self.assertEqual(first[0]["id"], "pmc-PMC4000001-00000")
        self.assertTrue(first[0]["text"].startswith("Title of PMC4000001.1. Introduction The patient was treated"))
        joined = " ".join(c["text"] for c in first)
        self.assertNotIn("Smith", joined)                                                                    # the reference list
        self.assertNotIn("col col", joined)                                                                  # the table rows
        self.assertNotIn("JOURNAL INFORMATION", joined)
        self.assertTrue(all(c["words"] <= 128 for c in chunks))
        self.assertEqual((first[0]["pmcid"], first[0]["license"], first[0]["citation"]), ("PMC4000001", "CC BY", "J Test. 2024;1:1"))
        self.assertEqual({k: report[k] for k in ("articles_downloaded", "articles_chunked", "not_english_skipped", "under_100_words_skipped",
                                                 "no_reference_list_found", "chunks")},
                         {"articles_downloaded": 5, "articles_chunked": 3, "not_english_skipped": 1, "under_100_words_skipped": 1,
                          "no_reference_list_found": 3, "chunks": len(chunks)})      # of the 5 downloaded: the plain one, the Chinese one, the short one
        self.assertEqual(report["licences"], {"CC BY": 3})
        self.assertEqual(report["source"]["raw_file"]["sha256"], manifest["sha256"])

    def test_two_versions_of_one_article_give_one_set_of_chunks_with_unique_ids(self):
        self.bucket.articles["PMC4000001.2"] = pmc_article_files("PMC4000001.2", GOOD_BODY.replace("Results", "Outcome"))      # other text, same PMCID
        with tempfile.TemporaryDirectory() as d, mock.patch.object(corpus, "pmc_candidates", lambda n: ["PMC4000001.1", "PMC4000001.2", "PMC4000003.1"]):
            self.build(d)
            chunks = read_jsonl(os.path.join(d, "processed", "corpus", "pmc.jsonl"))
            with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                report = json.load(f)["pmc"]
        self.assertEqual(len({c["id"] for c in chunks}), len(chunks))
        self.assertEqual({c["doc_id"] for c in chunks}, {"PMC4000001", "PMC4000003"})
        self.assertNotIn("Outcome", " ".join(c["text"] for c in chunks))                                          # the first version is the one kept
        self.assertEqual((report["articles_downloaded"], report["later_version_of_an_article_skipped"], report["articles_chunked"]), (3, 1, 2))

    def test_the_build_stops_before_writing_when_two_chunks_share_an_id(self):
        def builder(a, log):
            return [{"id": "x-1", "text": "one"}, {"id": "x-1", "text": "two"}], {}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(corpus.BUILDERS, {"textbooks": builder}):
            with self.assertRaises(SystemExit):
                corpus.build_corpus_main(["--data", d, "--source", "textbooks"])
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "corpus", "textbooks.jsonl")))
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "corpus", "report.json")))

    def test_a_broken_download_resumes_with_the_same_file_and_a_finished_one_is_reused_without_the_network(self):
        with tempfile.TemporaryDirectory() as clean, tempfile.TemporaryDirectory() as d:
            self.build(clean)
            self.bucket.fail_on = "PMC11000002.1"
            with self.assertRaises(RuntimeError):
                self.build(d)
            self.assertFalse(os.path.exists(os.path.join(d, "raw", "pmc", "manifest.json")))               # not finished: no manifest
            with open(os.path.join(d, "raw", "pmc", "articles.jsonl"), "ab") as f:
                f.write(b'{"key": "half')                                                                  # a half-written last line, as after a power cut
            self.bucket.fail_on = None
            self.bucket.requests.clear()
            self.build(d)
            self.assertFalse(any("PMC4000001.1" in u for u in self.bucket.requests))                       # not asked for again
            self.assertFalse(any("PMC4000002.1" in u for u in self.bucket.requests))                       # nor the one skipped (retracted)
            with open(os.path.join(clean, "raw", "pmc", "articles.jsonl"), "rb") as a, open(os.path.join(d, "raw", "pmc", "articles.jsonl"), "rb") as b:
                self.assertEqual(a.read(), b.read())
            self.bucket.requests.clear()
            self.build(d)
            self.assertEqual(self.bucket.requests, [])                                                     # intact and the same size: nothing is asked
            self.build(d, "--refresh")
            self.assertTrue(self.bucket.requests)

    def test_a_download_of_another_size_or_with_changed_bytes_is_made_again_and_an_empty_result_stops_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            with open(os.path.join(d, "raw", "pmc", "articles.jsonl"), "ab") as f:
                f.write(b"\n")
            self.bucket.requests.clear()
            self.build(d)
            self.assertTrue(self.bucket.requests)                                                          # the SHA-256 no longer matches the manifest
        with tempfile.TemporaryDirectory() as d:
            self.bucket.articles = {k: v for k, v in self.bucket.articles.items() if k in ("PMC11000001.1", "PMC11000002.1")}
            with self.assertRaises(SystemExit):
                self.build(d)                                                                              # only skipped articles: no chunks, nothing written
            self.assertFalse(os.path.exists(os.path.join(d, "processed", "corpus", "pmc.jsonl")))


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
            self.assertEqual(self.downloads, [corpus.PUBMED_BASELINE + "pubmed26n0334.xml.gz", corpus.PUBMED_BASELINE + "pubmed26n1001.xml.gz"])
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
          "pubmed": [{"id": f"pubmed-{i}-00000", "title": f"Title {i}", "text": f"Title {i}. Abstract {i}."} for i in range(2)],
          "pmc": [{"id": "pmc-PMC1-00000", "title": "Paper", "text": "Paper. Full text of the paper."}]}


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
            self.assertEqual((rows, size), ([fake_vector(article_input(c)) for c in ordered], 8 * 3 * 2))
            with open(self.index_file(d, "ids.txt"), encoding="utf-8") as f:
                self.assertEqual(f.read().splitlines(), [c["id"] for c in ordered])
            with open(os.path.join(d, "processed", "index", "report.json"), encoding="utf-8") as f:
                report = json.load(f)["medcpt"]
            self.assertEqual(report["row_ranges"], {"textbooks": [0, 3], "cpg": [3, 5], "pubmed": [5, 7], "pmc": [7, 8]})
            self.assertEqual((report["rows"], report["dim"], report["encoder"]["revision"], report["last_session"]["rows_encoded"]), (8, 3, "r1", 8))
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
            self.assertEqual(sum(len(batch) for batch in again.items), 6)          # only the six rows not written before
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
            self.assertEqual(sum(len(batch) for batch in other.items), 8)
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
            for args in (["--sources", "wikipedia"], ["--sources", "cpg,cpg"], ["--sources", ""], ["--batch-size", "0"], ["--benchmark", "0"]):
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    self.build(d, FakeEncoder(), *args)
            self.assertFalse(os.path.exists(self.index_file(d)))
            with self.assertRaises(SystemExit):
                self.build(d, FakeEncoder(uneven=True))
            self.build(d, FakeEncoder(), "--sources", "pubmed", "--restart")
            self.assertEqual(matrix_rows(self.index_file(d))[0], [fake_vector(article_input(c)) for c in CORPUS["pubmed"]])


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


def search(d, *args, query_encoder=FakeQueryEncoder, reranker=FakeCrossEncoder):
    """The retrieve command with the fake query encoder and the fake cross-encoder."""
    with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": query_encoder}), mock.patch.dict(retriever.RERANKERS, {"medcpt": reranker}):
        return retriever.retrieve_main(["--data", d, *args])


MODEL = "llama-3.1-8b-instruct"


def write_replies(path, rows, model=MODEL):
    """Closed-book replies and, beside them, the run.json that names the model that wrote them (retrieve keeps one search for each model)."""
    write_jsonl(path, rows)
    write_json(os.path.join(os.path.dirname(path), "run.json"), {"settings": {"model": model}, "status": "complete"})


def search_dir(d, method, model=MODEL):
    """The folder of a saved search (the model matters only for a search made from a model's own reasoning)."""
    return retriever.search_folder(d, method, model)


def expected_hits(text, k):
    """The ids of the k chunks with the largest inner product with the fake query vector of text (ties: the lower row), from the definition."""
    vectors = [fake_vector(article_input(c)) for c in SEARCH_CHUNKS]
    best = sorted(range(len(SEARCH_CHUNKS)), key=lambda i: (-sum(a * b for a, b in zip(query_vector(text), vectors[i], strict=True)), i))[:k]
    return [SEARCH_CHUNKS[i]["id"] for i in best]


def write_question_report(d, split="validation"):
    """The report that the question files are checked against (only the split asked for is current)."""
    write_json(os.path.join(d, "processed", "medqa", "report.json"), {"splits": {
        s: {"sha256": file_sha256(os.path.join(d, "processed", "medqa", f"{s}.jsonl")) if s == split else "-", "written": 0}
        for s in ("train", "validation", "test")}})


@NEEDS_NUMPY
class SearchCommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        write_questions(self.d, "medqa", QUESTIONS, "train")
        build_fake_index(self.d)

    def tearDown(self):
        self.dir.cleanup()

    def retrieved(self, method, split="validation"):
        return read_jsonl(os.path.join(search_dir(self.d, method), f"{split}.jsonl"))

    def meta(self, method, split="validation"):
        with open(os.path.join(search_dir(self.d, method), f"{split}.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_medcpt_retrieval_ranks_by_inner_product_of_the_query_and_chunk_vectors(self):
        search(self.d, "--method", "medcpt", "--k", "2")
        self.assertEqual([[x["id"] for x in h["hits"]] for h in self.retrieved("medcpt")], [expected_hits(q, 2) for q in SEARCH_QUERIES])

    def test_a_run_takes_the_first_k_hits_of_a_larger_search_and_refuses_a_k_beyond_the_search(self):
        search(self.d, "--method", "medcpt", "--k", "3")
        full = {h["id"]: [x["id"] for x in h["hits"]] for h in self.retrieved("medcpt")}
        for k in (1, 2, 3):                                                      # one search serves every smaller k, as the grid 1, 2, 4, ... 32 does
            taken, _ = retriever.load_hits(self.d, "medcpt", "validation", k)
            self.assertEqual(taken, {i: h[:k] for i, h in full.items()})
        with self.assertRaises(SystemExit):                                      # a k beyond the search is never filled up silently
            retriever.load_hits(self.d, "medcpt", "validation", 4)

    def test_retrieve_writes_the_hits_and_what_they_are_made_from_and_searches_the_test_split_only_whole(self):
        search(self.d, "--method", "medcpt", "--k", "3")
        hits = self.retrieved("medcpt")
        self.assertEqual([h["id"] for h in hits], [q["id"] for q in QUESTIONS[:len(SEARCH_QUERIES)]])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in hits], [expected_hits(q, 3) for q in SEARCH_QUERIES])
        meta = self.meta("medcpt")
        self.assertEqual(meta["hits_by_source"], dict(Counter(x["id"].split("-")[0] for h in hits for x in h["hits"])))
        self.assertTrue(sum(meta["hits_by_source"].values()) > 0)
        self.assertEqual((meta["k"], meta["split"], meta["limit"], meta["question_file_sha256"]),
                         (3, "validation", None, file_sha256(os.path.join(self.d, "processed", "medqa", "validation.jsonl"))))
        self.assertEqual(meta["index_files"], {n: f["sha256"] for n, f in retriever.index_report(self.d)["medcpt"]["files"].items()})
        search(self.d, "--method", "medcpt", "--limit", "2", "--split", "train")
        self.assertEqual(len(self.retrieved("medcpt", "train")), 2)
        write_questions(self.d, "medqa", QUESTIONS, "test")
        with self.assertRaises(SystemExit):                                      # the test split is searched whole, never in part
            search(self.d, "--method", "medcpt", "--split", "test", "--limit", "2")
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medcpt", "test.jsonl")))
        search(self.d, "--method", "medcpt", "--split", "test", "--k", "3")
        self.assertEqual([h["id"] for h in self.retrieved("medcpt", "test")], [q["id"] for q in QUESTIONS])

    def test_a_search_needs_the_committed_index_files_unchanged(self):
        with tempfile.TemporaryDirectory() as empty:
            write_questions(empty, "medqa", QUESTIONS, "validation")
            with self.assertRaises(SystemExit):
                search(empty, "--method", "medcpt")                                       # no index report yet
        report_path = os.path.join(self.d, "processed", "index", "report.json")
        with open(report_path, encoding="utf-8") as f:
            report = f.read()
        write_json(report_path, {})
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt")                                         # no medcpt section
        write_text(report_path, report)
        search(self.d, "--method", "medcpt")
        with open(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy"), "ab") as f:
            f.write(b"\x01\x00")
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt", "--k", "2")

    def test_a_query_encoder_returning_the_wrong_number_of_bytes_stops_the_search(self):
        short = FakeQueryEncoder()
        short.encode = lambda items: FakeQueryEncoder.encode(short, items)[:-1]
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt", query_encoder=lambda: short)
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medcpt", "validation.jsonl")))

    def test_a_reasoning_search_queries_with_the_closed_book_reply_and_goes_stale_with_it(self):
        questions = load_questions(self.d, "medqa", "validation")
        replies = os.path.join(self.d, "closed.jsonl")
        reply = lambda i: f"Reasoning about case {i} " + "x" * i + "\nAnswer: A"                        # noqa: E731
        write_replies(replies, [{"id": q["id"], "raw_output": reply(i)} for i, q in enumerate(questions)])
        seen = []

        class Recorder(FakeQueryEncoder):
            def encode(self, items):
                seen.extend(items)
                return super().encode(items)
        run = lambda *extra: search(self.d, "--method", "medcpt.rat", "--k", "3", *extra, query_encoder=Recorder)      # noqa: E731
        with self.assertRaises(SystemExit):
            run()                                                                  # needs --rationales
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt", "--rationales", replies)          # only with a reasoning method
        write_jsonl(replies + ".short", [{"id": q["id"], "raw_output": reply(i)} for i, q in list(enumerate(questions))[1:]])
        with self.assertRaises(SystemExit):
            run("--rationales", replies + ".short")                                 # a question without a reply
        self.assertEqual(seen, [])
        run("--rationales", replies)
        self.assertEqual(seen, [(f"Reasoning about case {i} " + "x" * i).strip() for i in range(len(questions))])    # no answer line, not the question
        meta = self.meta("medcpt.rat")
        self.assertEqual(meta["rationales"]["sha256"], file_sha256(replies))
        self.assertEqual(meta["limit"], None)
        write_question_report(self.d)
        self.assertEqual(retriever.load_hits(self.d, "medcpt.rat", "validation", 2, model=MODEL)[1]["method"], "medcpt.rat")
        write_jsonl(replies, [{"id": q["id"], "raw_output": "another " + reply(i)} for i, q in enumerate(questions)])      # the run changes
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medcpt.rat", "validation", 2, model=MODEL)

    def test_a_balanced_search_takes_equal_numbers_from_each_source_and_baseline_reranks_them_against_the_original_question(self):
        questions = load_questions(self.d, "medqa", "validation")
        replies = os.path.join(self.d, "closed.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"reasoning {i}\nAnswer: A"} for i, q in enumerate(questions)])
        sources = ("textbook", "cpg", "pubmed", "pmc")
        words = {c["id"]: len(c["text"].split()) for c in SEARCH_CHUNKS}
        asked = []

        class Recording(FakeCrossEncoder):
            def score(self, query, passages):
                asked.append(query)
                return super().score(query, passages)
        search(self.d, "--method", "medcpt.rat", "--k", "100", "--rationales", replies)                          # the pooled search by the reasoning
        search(self.d, "--method", "medcpt", "--k", "100")                                                        # ... and by the question
        search(self.d, "--method", "medcpt.bal", "--k", "4")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies, reranker=Recording)
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.baseline", "--k", "2")                                                 # needs --rationales
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.bal", "--k", "2", "--rationales", replies)                         # and only rat/baseline take them

        def per_source(method, hit_id):
            hits = {h["id"]: [x["id"] for x in h["hits"]] for h in self.retrieved(method)}[hit_id]
            return {s: [i for i in hits if i.split("-")[0] == s] for s in sources}
        for hit in self.retrieved("medcpt.bal"):
            expected = per_source("medcpt", hit["id"])
            ids = [x["id"] for x in hit["hits"]]
            self.assertEqual(ids, [expected["textbook"][0], expected["cpg"][0], expected["pubmed"][0], expected["pmc"][0]])      # one from each, best first
        self.assertEqual(self.meta("medcpt.bal")["hits_by_source"], {s: len(questions) for s in sources})
        for hit in self.retrieved("medcpt.baseline"):
            by_source = per_source("medcpt.rat", hit["id"])
            pool = [i for s in sources for i in by_source[s][:2]]                                                             # 2 per source, in source order
            expected = sorted(pool, key=lambda c: (-words[c], pool.index(c)))[:2]
            self.assertEqual([x["id"] for x in hit["hits"]], expected)
        self.assertEqual(set(asked), {q["question"] for q in questions})                                                      # never the reasoning
        meta = self.meta("medcpt.baseline")
        self.assertEqual(meta["balanced"], {"sources": ["textbooks", "cpg", "pubmed", "pmc"], "hits_per_source": 2})
        self.assertEqual(meta["rerank"]["candidates_per_question"], 6)                                                # 2 + 2 + 1 + 1: PubMed and PMC have one chunk each in the test corpus
        self.assertEqual(meta["rationales"]["sha256"], file_sha256(replies))
        write_question_report(self.d)
        self.assertEqual(retriever.load_hits(self.d, "medcpt.baseline", "validation", 2, model=MODEL)[1]["method"], "medcpt.baseline")
        self.assertEqual(retriever.load_hits(self.d, "medcpt.bal", "validation", 2)[1]["method"], "medcpt.bal")
        write_jsonl(replies, [{"id": q["id"], "raw_output": "other " + str(i)} for i, q in enumerate(questions)])              # the reasoning changes
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medcpt.baseline", "validation", 2, model=MODEL)


class AuditCorpusTests(unittest.TestCase):
    chunks = {"textbooks": [{"id": "textbook-a-00000", "text": "The patient was treated well and recovered."},
                            {"id": "textbook-a-00001", "text": "lower case start without any end"}],
              "cpg": [{"id": "cpg-g-0000001-00000", "text": "Alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho "
                                                            "sigma tau upsilon phi chi psi omega end."},
                      {"id": "cpg-g-0000002-00000", "text": "theta iota kappa lambda mu nu xi omicron and more words follow here."},
                      {"id": "cpg-g-0000003-00000", "text": "Antibiotic " + "antibiotic " * 99 + "ofantibiotic."}],
              "pubmed": [{"id": "pubmed-1-00000", "year": "2025", "text": "# Heading about aspirin. It lowers fever."},
                         {"id": "pubmed-2-00000", "year": "2019", "text": "A cohort study of aspirin outcomes in adults was completed and the "
                                                                          "results were reported in full detail in the journal that year without any problems at all"}],
              "pmc": [{"id": "pmc-PMC1-00000", "text": "Full text of one paper."}]}

    def test_the_audit_counts_each_flag_per_source_and_writes_counts_and_ids_only(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "processed", "corpus"))
            write_corpus(d, self.chunks)
            self.assertEqual(corpus.audit_corpus_main(["--data", d]), 0)
            with open(os.path.join(d, "processed", "corpus", "audit.json"), encoding="utf-8") as f:
                facts = json.load(f)["sources"]
        pick = lambda s, *keys: {k: facts[s][k] for k in keys}                                                    # noqa: E731
        self.assertEqual(pick("textbooks", "chunks", "starts_lower_case", "ends_without_closing_punctuation", "under_20_words", "with_markdown_heading",
                              "start_with_the_previous_chunks_last_words", "glued_looking_words", "words"),
                         {"chunks": 2, "starts_lower_case": 1, "ends_without_closing_punctuation": 1, "under_20_words": 2, "with_markdown_heading": 0,
                          "start_with_the_previous_chunks_last_words": 0, "glued_looking_words": 0, "words": 13})
        self.assertEqual(pick("cpg", "chunks", "starts_lower_case", "ends_without_closing_punctuation", "under_20_words", "with_markdown_heading",
                              "start_with_the_previous_chunks_last_words", "glued_looking_words", "words"),
                         {"chunks": 3, "starts_lower_case": 1, "ends_without_closing_punctuation": 0, "under_20_words": 1, "with_markdown_heading": 0,
                          "start_with_the_previous_chunks_last_words": 1, "glued_looking_words": 1, "words": 139})
        self.assertEqual(pick("pubmed", "chunks", "starts_lower_case", "ends_without_closing_punctuation", "under_20_words", "with_markdown_heading",
                              "start_with_the_previous_chunks_last_words", "glued_looking_words", "from_2025_on", "words"),
                         {"chunks": 2, "starts_lower_case": 0, "ends_without_closing_punctuation": 1, "under_20_words": 1, "with_markdown_heading": 1,
                          "start_with_the_previous_chunks_last_words": 0, "glued_looking_words": 0, "from_2025_on": 1, "words": 34})
        self.assertEqual(facts["cpg"]["first_ids_lower_case"], ["cpg-g-0000002-00000"])
        self.assertNotIn("from_2025_on", facts["cpg"])
        self.assertEqual(facts["cpg"]["most_frequent_glued_looking_words"], [["ofantibiotic", 1]])

    def test_the_size_and_overlap_limits_are_exact(self):
        twenty = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty."
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "processed", "corpus"))
            write_corpus(d, {"textbooks": [{"id": "textbook-a-00000", "text": twenty},
                                           {"id": "textbook-a-00001", "text": twenty.replace(" twenty.", ".")}],
                             "cpg": [{"id": "cpg-g-0000001-00000", "text": twenty},
                                     {"id": "cpg-g-0000002-00000", "text": "ten eleven twelve thirteen fourteen fifteen sixteen zebra stripes."}]})
            facts = corpus.audit_corpus(d, ("textbooks", "cpg"))
        self.assertEqual(facts["textbooks"]["under_20_words"], 1)                          # 19 words is tiny, 20 is not
        self.assertEqual(facts["cpg"]["start_with_the_previous_chunks_last_words"], 0)       # 7 shared words are not 8

    def test_the_audit_refuses_a_corpus_that_differs_from_its_report(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "processed", "corpus"))
            write_corpus(d, self.chunks)
            with open(os.path.join(d, "processed", "corpus", "cpg.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": "cpg-x-0000009-00000", "text": "extra chunk"}) + "\n")
            with self.assertRaises(SystemExit):
                corpus.audit_corpus_main(["--data", d])


class LoadPassagesTests(unittest.TestCase):
    def test_the_wanted_chunks_are_read_whatever_the_key_order_and_a_missing_one_stops_the_command(self):
        with tempfile.TemporaryDirectory() as d:
            os.makedirs(os.path.join(d, "processed", "corpus"))
            chunks = {"textbooks": [{"id": "textbook-a-00000", "text": "first"}, {"id": "textbook-a-00001", "text": "second"}],
                      "cpg": [{"text": "id last", "id": "cpg-g-00000"}, {"text": "fourth", "id": "cpg-g-00001"}],
                      "pubmed": [{"id": "pubmed-1-00000", "title": "T", "text": "fifth"}],
                      "pmc": [{"id": "pmc-PMC1-00000", "title": "T", "text": "sixth"}]}
            write_corpus(d, chunks)
            wanted = {"textbook-a-00001", "cpg-g-00000", "pubmed-1-00000", "pmc-PMC1-00000"}
            self.assertEqual(corpus.load_passages(d, wanted), {"textbook-a-00001": "second", "cpg-g-00000": "id last", "pubmed-1-00000": "fifth",
                                                               "pmc-PMC1-00000": "sixth"})
            with self.assertRaises(SystemExit):
                corpus.load_passages(d, wanted | {"cpg-g-99999"})


LEAK_CHUNK = "The Quick Brown Fox jumps over the lazy Dog near the old river bank today."
LEAK_CORPUS = {"textbooks": [{"id": "textbook-a-00000", "text": LEAK_CHUNK}],
               "cpg": [{"id": "cpg-g-00000", "text": "Screen every adult for diabetes at the first visit and then each year."}],
               "pubmed": [{"id": "pubmed-1-00000", "text": "Unrelated words about renal physiology and sodium handling in the nephron."}],
               "pmc": [{"id": "pmc-PMC1-00000", "text": "Another unrelated sentence about cardiac output and stroke volume in trained athletes."}]}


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
                         ({"textbooks": 3, "cpg": 1, "pubmed": 0, "pmc": 0}, ["v0", "v1", "v3", "v4"], ["v1", "v3", "v4"]))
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


@NEEDS_NUMPY
class RagCommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        self.sent = []
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        build_fake_index(self.d)
        self.retrieve("--k", "3")
        self.passage = {c["id"]: c["text"] for c in SEARCH_CHUNKS}

    def tearDown(self):
        self.dir.cleanup()

    def retrieve(self, *args):
        search(self.d, "--method", "medcpt", *args)

    def command(self, *args):
        class Recording(FakeClient):
            def ask(client, text):
                self.sent.append(text)
                return FakeClient.ask(client, text)
        with mock.patch.object(models, "Client", Recording), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt", "--data", self.d,
                                                   "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file", *args])

    def test_the_standard_rag_is_run_at_k_1_unless_another_k_is_asked_for(self):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("standard", "INFO") as logs, mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(self.command("--dry-run"), 0)
        finally:
            logging.disable(logging.INFO)
        text = "\n".join(logs.output)
        self.assertIn("medcpt k=1)", text)
        self.assertIn("__medcpt-k1", text)
        self.assertNotIn("[2]", text)                                                        # one passage per question

    def test_a_dry_run_shows_the_prompt_with_the_retrieved_passages_and_needs_no_key_or_money(self):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("standard", "INFO") as logs, mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(self.command("--k", "2", "--dry-run"), 0)
        finally:
            logging.disable(logging.INFO)
        text = "\n".join(logs.output)
        self.assertIn("config_sha256", text)
        first = expected_hits(SEARCH_QUERIES[0], 1)[0]
        self.assertIn(f"[1] {self.passage[first]}", text)                                    # the best hit for the first question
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
            with self.assertLogs("standard", "INFO") as logs:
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
        folder = os.path.join(results, "standard", "medqa", "test", "llama-3.1-8b-instruct__medcpt-k2")
        self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), 6)
        self.assertEqual([(r["split"], r["status"], r["config_sha256"]) for r in read_jsonl(os.path.join(results, "experiments.jsonl"))],
                         [("test", "complete", frozen)])

    def test_a_run_saves_each_answer_with_its_chunks_in_a_folder_named_by_model_method_and_k_and_is_recorded(self):
        self.command("--k", "2", "--allow-paid")
        folder = os.path.join(self.d, "results", "standard", "medqa", "validation", "llama-3.1-8b-instruct__medcpt-k2")
        predictions = read_jsonl(os.path.join(folder, "predictions.jsonl"))
        hits = {r["id"]: [h["id"] for h in r["hits"]][:2] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "validation.jsonl"))}
        self.assertEqual({p["id"]: p["context_ids"] for p in predictions}, hits)
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            info = json.load(f)
        self.assertEqual((info["status"], info["settings"]["system"], info["settings"]["retrieval"]["k"], info["settings"]["prompt"]),
                         ("complete", "standard", 2, "rag_baseline_v1"))
        self.assertEqual(evaluate.evaluate_folder(folder, self.d)["accuracy"], 1.0)
        self.assertEqual(len(self.sent), 6)
        self.assertTrue(all("Here are some retrieved documents" in text and text.endswith(runner.ANSWER_FORMAT) for text in self.sent))
        self.assertIn(f"[2] {self.passage[expected_hits(SEARCH_QUERIES[0], 2)[1]]}", self.sent[0])      # the second hit of the first question
        self.assertEqual([r["id"] for r in predictions], [q["id"] for q in QUESTIONS])
        self.assertEqual([(r["system"], r["status"]) for r in read_jsonl(os.path.join(self.d, "results", "experiments.jsonl"))],
                         [("standard", "complete")])
        self.command("--k", "3", "--allow-paid")                                                # another k: another folder, not a clash
        self.assertEqual(len(os.listdir(os.path.dirname(folder))), 2)

    def test_every_system_reads_with_the_one_study_rule_which_is_recorded_changeable_and_applied_again_by_evaluate(self):
        class Doubled(FakeClient):
            def ask(self, text):
                return {**FakeClient.ask(self, text), "text": "Reasoning.\nFinal answer: Answer: A"}
        results = os.path.join(self.d, "results")
        def rag(*extra):
            with mock.patch.object(models, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
                standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt", "--k", "2", "--allow-paid", "--data", self.d,
                                                "--results", results, "--env-file", "no-such-file", *extra])
        rag()
        folder = os.path.join(results, "standard", "medqa", "validation", "llama-3.1-8b-instruct__medcpt-k2")
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["answer_rule_at_run"], runner.STUDY_RULE)
        self.assertEqual(runner.STUDY_RULE, "standard")
        self.assertTrue(all(p["valid"] and p["pred"] == "A" for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))))
        with mock.patch.object(models, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):    # closed-book: the same rule
            no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--allow-paid", "--data", self.d, "--results", results, "--env-file", "no-such-file"])
        closed_folder = os.path.join(results, "no_retrieval", "medqa", "validation", "llama-3.1-8b-instruct")
        self.assertTrue(all(p["valid"] for p in read_jsonl(os.path.join(closed_folder, "predictions.jsonl"))))
        for run in (folder, closed_folder):
            self.assertEqual(evaluate.evaluate_folder(run, self.d)["accuracy"], 1.0)                    # the study rule (written)
        with open(folder + os.sep + "report.json", "rb") as f:
            before = f.read()
        def strict(text, letters):                                                                       # another rule that reads nothing
            return None
        with mock.patch.dict(runner.ANSWER_RULES, {"strict": strict}):
            shown = evaluate.evaluate_folder(folder, self.d, answer_rule="strict")
            [row] = evaluate.compare_pairs([(folder, closed_folder)], self.d, answer_rule="strict")                 # both sides read with that rule
        self.assertEqual((shown["accuracy"], shown["readable_answers"], shown["answer_rule"]), (0.0, 0, "strict"))
        with open(folder + os.sep + "report.json", "rb") as f:
            self.assertEqual(f.read(), before)                                                          # only the study's reading is written
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (0.0, 0.0))
        [row] = evaluate.compare_pairs([(folder, closed_folder)], self.d)                                       # the study's rule by default
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (1.0, 1.0))
        with mock.patch.dict(runner.ANSWER_RULES, {"strict": strict}), mock.patch.object(runner, "STUDY_RULE", "strict"):   # change the rule in one place
            self.assertEqual(evaluate.evaluate_folder(folder, self.d, answer_rule="study")["answer_rule"], "strict")
            self.assertEqual(evaluate.evaluate_folder(folder, self.d, answer_rule="study")["accuracy"], 0.0)
        self.assertEqual(evaluate.evaluate_folder(folder, self.d)["accuracy"], 1.0)                      # and back; the saved replies never changed
        rag("--limit", "1")                                                                              # a finished run is not asked again

    def test_a_limit_asks_only_the_first_questions_and_the_same_command_without_it_finishes_the_run_at_no_repeat_cost(self):
        folder = os.path.join(self.d, "results", "standard", "medqa", "validation", "llama-3.1-8b-instruct__medcpt-k2")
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
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        with open(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy"), "ab") as f:
            f.write(b"\x01\x00")
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--allow-paid")                                           # the index changed
        self.assertFalse(os.path.exists(os.path.join(self.d, "results", "standard")))

    def test_a_format_check_on_train_questions_needs_a_search_that_covers_them_and_never_runs_the_whole_split_on_a_partial_search(self):
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        results = os.path.join(self.d, "results")
        with self.assertRaises(SystemExit):
            self.command("--split", "train", "--k", "2", "--limit", "2", "--dry-run")           # not searched yet
        self.retrieve("--split", "train", "--limit", "3", "--k", "3")
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("standard", "INFO") as logs:
                self.command("--split", "train", "--k", "2", "--limit", "2", "--dry-run")      # a dry run of a partial search does not fail
        finally:
            logging.disable(logging.INFO)
        self.assertIn("(train split, 2 questions", "\n".join(logs.output))
        for args in (["--k", "2"], ["--k", "2", "--limit", "4"]):                                 # all questions, or more than were searched
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.command("--split", "train", "--allow-paid", *args)
        self.assertEqual(self.sent, [])
        self.command("--split", "train", "--k", "2", "--limit", "3", "--allow-paid")
        self.assertEqual(len(self.sent), 3)
        folder = os.path.join(results, "standard", "medqa", "train", "llama-3.1-8b-instruct__medcpt-k2")
        predictions = read_jsonl(os.path.join(folder, "predictions.jsonl"))
        self.assertEqual([p["id"] for p in predictions], [q["id"] for q in QUESTIONS[:3]])
        self.assertTrue(all(len(p["context_ids"]) == 2 for p in predictions))
        with self.assertRaises(SystemExit):                                                    # the train search is partial: the whole split is refused
            self.command("--split", "train", "--k", "2", "--allow-paid")

    def test_each_check_of_the_search_results_stops_the_command_on_its_own(self):
        retrieval = os.path.join(self.d, "processed", "retrieval", "medcpt")
        with open(os.path.join(retrieval, "validation.json"), encoding="utf-8") as f:
            meta = json.load(f)
        hits = read_jsonl(os.path.join(retrieval, "validation.jsonl"))
        questions = [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)]
        cases = {"a search made with --limit": lambda: write_json(os.path.join(retrieval, "validation.json"), {**meta, "limit": 6}),
                 "other question text, same ids": lambda: write_questions(self.d, "medqa", [{**questions[0], "question": "Changed."}, *questions[1:]],
                                                                          "validation"),
                 "another index than the one searched": lambda: write_json(os.path.join(retrieval, "validation.json"),
                                                                           {**meta, "index_files": {**meta["index_files"], "embeddings.npy": "0" * 64}}),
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


@NEEDS_NUMPY
class FilterLabelsCommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        self.calls, self.routes = [], []
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        build_fake_index(self.d)
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")

    def tearDown(self):
        self.dir.cleanup()

    def client(self, probs=True):
        calls = self.calls

        class Fake:
            def __init__(fake, name, log=None, logprobs=False, route=None):
                self.assertTrue(logprobs)                                    # the labels need the log-probabilities of the reasoning
                self.routes.append(route)

            def ask(fake, text):
                calls.append(text)
                reply = {"text": "Reasoning.\nAnswer: " + ("A" if len(text) % 3 else "B"), "finish_reason": "stop", "served_by": "fake@host",
                         "tokens_in": 10, "tokens_out": 5}
                return {**reply, "logprob_sum": -float(len(text) % 7 + 1), "logprob_tokens": 5} if probs else reply
        return Fake

    def command(self, *args, probs=True):
        with mock.patch.object(models, "Client", self.client(probs)), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return flt.filter_labels_main(["--model", "llama-3.1-8b-instruct", "--questions", "4", "--method", "medcpt", "--data", self.d,
                                                     "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file", *args])    # a later --questions or --method wins

    def folder(self):
        return os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")

    def test_a_dry_run_counts_the_calls_and_writes_nothing_and_a_paid_run_needs_allow_paid(self):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("filter-labels", "INFO") as logs, mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(self.command("--dry-run"), 0)
        finally:
            logging.disable(logging.INFO)
        self.assertIn("4 closed-book calls and 12 one-passage calls", "\n".join(logs.output))
        with self.assertRaises(SystemExit):
            self.command()
        self.assertEqual(self.calls, [])
        self.assertFalse(os.path.exists(self.folder()))

    def test_every_question_is_asked_closed_book_and_with_each_of_its_passages_and_labelled_by_the_papers_tree(self):
        self.command("--allow-paid")
        self.assertEqual(len(self.calls), 4 + 12)
        self.assertEqual(sum("retrieved documents" in c for c in self.calls), 12)
        rows = read_jsonl(os.path.join(self.folder(), "labels.jsonl"))
        self.assertEqual(sorted(r["id"] for r in rows), sorted(f"{q['id']}#{k}" for q in QUESTIONS[:4] for k in (1, 2, 3)))
        with open(os.path.join(self.folder(), "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["pairs"], sum(report["labels"].values()), report["pairs_with_perplexity"], report["correctness_only"]), (12, 12, 12, False))
        self.assertIsNotNone(report["tau"])
        closed = {r["id"]: r for r in read_jsonl(os.path.join(self.folder(), "closed", "predictions.jsonl"))}
        pairs = {r["id"]: r for r in read_jsonl(os.path.join(self.folder(), "pairs", "predictions.jsonl"))}
        self.assertTrue(all("logprob_sum" in r for r in [*closed.values(), *pairs.values()]))            # kept with every saved reply
        self.assertEqual({r["id"]: r["label"] for r in rows}, {r["id"]: r["label"] for r in flt.make_labels(
            load_questions(self.d, "medqa", "train")[:4], closed, pairs)[0]})
        hits = {r["id"]: [h["id"] for h in r["hits"]] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "train.jsonl"))}
        self.assertTrue(all(r["chunk_id"] == hits[r["question_id"]][r["rank"] - 1] for r in rows))        # the pair's passage is the question's rank-th hit
        self.assertEqual([r["system"] for r in read_jsonl(os.path.join(self.d, "results", "experiments.jsonl"))], ["filter_labels_closed", "filter_labels_pairs"])
        self.command("--allow-paid")                                                                      # finished: nothing is asked again
        self.assertEqual(len(self.calls), 16)

    def test_a_later_run_with_more_questions_goes_on_and_asks_only_for_the_new_ones(self):
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "2", "--k", "3")
        self.command("--allow-paid", "--questions", "2")
        self.assertEqual(len(self.calls), 2 + 6)
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")           # a longer search: its file (and hash) is another
        self.command("--allow-paid", "--questions", "4")                                                 # the search covers 4 questions
        self.assertEqual(len(self.calls), 4 + 12)                                                        # 2 + 6 already asked, 2 + 6 new
        rows = read_jsonl(os.path.join(self.folder(), "labels.jsonl"))
        self.assertEqual(sorted(r["question_id"] for r in rows), sorted(q["id"] for q in QUESTIONS[:4] for _ in range(3)))

    def test_another_host_can_be_named_for_the_labels_and_is_recorded_in_the_settings(self):
        self.command("--allow-paid", "--route", "coreweave/bf16")
        self.assertEqual(self.routes, ["coreweave/bf16"])
        with open(os.path.join(self.folder(), "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["closed_settings"]["model_settings"]["route"], report["pair_settings"]["model_settings"]["route"]),
                         (["coreweave/bf16"], ["coreweave/bf16"]))

    def test_a_host_without_log_probabilities_stops_the_labelling_unless_correctness_only_is_asked_for(self):
        with self.assertRaises(SystemExit):
            self.command("--allow-paid", probs=False)
        self.assertFalse(os.path.exists(os.path.join(self.folder(), "labels.jsonl")))
        calls = len(self.calls)                                                                         # the saved replies are kept: no new calls
        self.command("--allow-paid", "--correctness-only", probs=False)
        self.assertEqual(len(self.calls), calls)
        with open(os.path.join(self.folder(), "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["tau"], report["pairs_with_perplexity"], report["correctness_only"]), (None, 0, True))
        self.assertEqual(report["labels"]["helpful"] + report["labels"]["not_helpful"] + report["labels"]["discard"], 12)

    def closed_only(self, *args, folder=None):
        return self.command("--allow-paid", "--closed-only", "--method", "medcpt.baseline", *args, *(["--folder", folder] if folder else []))

    def test_the_closed_book_stage_alone_asks_only_the_closed_book_questions_and_needs_no_search_and_names_the_next_step(self):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("filter-labels", "INFO") as logs:
                self.closed_only()                                                                       # there is no medcpt.baseline search yet
        finally:
            logging.disable(logging.INFO)
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(all("retrieved documents" not in c for c in self.calls))
        self.assertFalse(os.path.exists(os.path.join(self.folder(), "labels.jsonl")) or os.path.exists(os.path.join(self.folder(), "pairs")))
        self.assertEqual(len(read_jsonl(os.path.join(self.folder(), "closed", "predictions.jsonl"))), 4)
        text = "\n".join(logs.output)
        self.assertIn("--method medcpt.baseline --split train", text)
        self.assertIn("--rationales", text)

    def test_a_copied_closed_book_folder_keeps_the_replies_already_paid_for_in_a_new_labelling_folder(self):
        self.command("--allow-paid", "--questions", "2", "--method", "medcpt", "--route", "coreweave/bf16")          # the first labelling: 2 + 6 calls
        self.assertEqual(len(self.calls), 8)
        shutil.copytree(os.path.join(self.folder(), "closed"), os.path.join(self.d, "processed", "filter", "second", "closed"))
        self.closed_only("--questions", "4", "--route", "coreweave/bf16", folder="second")
        self.assertEqual(len(self.calls), 8 + 2)                                                         # only the 2 new questions are asked
        self.assertEqual(len(read_jsonl(os.path.join(self.d, "processed", "filter", "second", "closed", "predictions.jsonl"))), 4)
        self.assertEqual(len(read_jsonl(os.path.join(self.folder(), "closed", "predictions.jsonl"))), 2)   # the first folder is untouched

    def dry_run_text(self, *args):
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("filter-labels", "INFO") as logs:
                self.command("--dry-run", *args)
        finally:
            logging.disable(logging.INFO)
        return "\n".join(logs.output)

    def test_a_dry_run_says_how_many_calls_are_really_new_and_warns_when_the_saved_run_has_other_settings(self):
        self.command("--allow-paid", "--questions", "2", "--method", "medcpt", "--route", "coreweave/bf16")          # 2 closed + 6 pair calls saved
        shutil.copytree(os.path.join(self.folder(), "closed"), os.path.join(self.d, "processed", "filter", "second", "closed"))
        text = self.dry_run_text("--closed-only", "--route", "coreweave/bf16", "--folder", "second", "--method", "medcpt.baseline")
        self.assertIn("2 of the 4 questions already have a saved reply", text)
        self.assertIn("2 new calls", text)
        self.assertIn("other settings (model_settings)", self.dry_run_text("--closed-only", "--folder", "second", "--method", "medcpt.baseline"))   # --route forgotten
        text = self.dry_run_text("--route", "coreweave/bf16", "--method", "medcpt")                                  # the whole labelling, in the first folder
        self.assertIn("closed: 2 of 4 calls already have a saved reply: 2 new calls", text)
        self.assertIn("pairs: 6 of 12 calls already have a saved reply: 6 new calls", text)

    def test_the_labels_can_come_from_the_papers_retrieval_with_the_questions_own_reasoning_as_the_query(self):
        self.closed_only()
        replies = os.path.join(self.folder(), "closed", "predictions.jsonl")
        search(self.d, "--method", "medcpt.baseline", "--split", "train", "--limit", "4", "--k", "3", "--rationales", replies)
        self.command("--allow-paid", "--method", "medcpt.baseline")
        self.assertEqual(len(self.calls), 4 + 12)                                                        # the closed-book replies are not asked again
        rows = read_jsonl(os.path.join(self.folder(), "labels.jsonl"))
        baseline_hits = {r["id"]: [h["id"] for h in r["hits"]] for r in read_jsonl(os.path.join(search_dir(self.d, "medcpt.baseline"), "train.jsonl"))}
        plain_hits = {r["id"]: [h["id"] for h in r["hits"]] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "train.jsonl"))}
        self.assertTrue(all(r["chunk_id"] == baseline_hits[r["question_id"]][r["rank"] - 1] for r in rows))
        self.assertNotEqual(baseline_hits, plain_hits)                                                   # the two searches really differ in this test
        with open(os.path.join(self.folder(), "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["method"], report["pair_settings"]["retrieval"]["method"]), ("medcpt.baseline", "medcpt.baseline"))

    def test_a_folder_name_keeps_one_labelling_apart_from_another_and_a_filtered_search_cannot_be_labelled(self):
        self.command("--allow-paid", "--folder", "second")
        self.assertTrue(os.path.isfile(os.path.join(self.d, "processed", "filter", "second", "labels.jsonl")))
        self.assertFalse(os.path.exists(os.path.join(self.folder(), "labels.jsonl")))
        with self.assertRaises(SystemExit) as caught:
            self.command("--allow-paid", "--method", "medcpt.baseline+filter")
        self.assertIn("unfiltered", str(caught.exception))

    def test_the_train_search_must_cover_the_questions_asked(self):
        with self.assertRaises(SystemExit):
            flt.filter_labels_main(["--model", "llama-3.1-8b-instruct", "--questions", "5", "--method", "medcpt", "--data", self.d, "--dry-run"])     # searched 4
        with self.assertRaises(SystemExit):
            flt.filter_labels_main(["--model", "llama-3.1-8b-instruct", "--questions", "4", "--per-question", "4", "--method", "medcpt", "--data", self.d, "--dry-run"])


class FakeFilter:
    """Stands in for the Flan-T5 filter: a passage that mentions Aspirin is helpful (probability 0.9), any other 0.1; keeps the best epoch's file."""
    trained, saves, created, logs, loaded = [], [], [], [], []

    @classmethod
    def new(cls, base=None, device=None, seed=0, bfloat16=False):
        FakeFilter.created.append((base, bfloat16))
        return cls()

    @classmethod
    def load(cls, folder, device=None, bfloat16=False):
        FakeFilter.loaded.append((folder, bfloat16))
        return cls()

    def train(self, train, held, epochs, lr, micro_batch, accumulate, optimizer, seed, log, on_epoch=None):
        FakeFilter.trained.append({"train": train, "held": held, "epochs": epochs, "lr": lr, "optimizer": optimizer, "batch": micro_batch * accumulate})
        history = []
        for epoch in range(1, epochs + 1):
            self.epoch = epoch
            at = min(epoch, 5) - 1                                          # after epoch 5 the fake stays where it was
            metrics = {"epoch": epoch, "train_loss": 1.0 / epoch,           # recall is best at epoch 2, the AUC at epoch 3
                       "held_out": {"recall": [0.5, 0.7, 0.6, 0.6, 0.6][at], "auc": [0.5, 0.6, 0.9, 0.8, 0.7][at]}}
            history.append(metrics)
            if on_epoch(epoch, metrics):                                    # the real train() stops here too
                break
        return history

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        write_text(os.path.join(folder, "model.safetensors"), f"weights of epoch {self.epoch}\n")
        FakeFilter.saves.append(self.epoch)

    def probabilities(self, inputs, batch_size=16, log=None):
        FakeFilter.logs.append(log)                                                                      # filter-apply and filter-check pass their logger
        return [0.9 if "Evidence: Aspirin" in text.replace("Evidence: Aspirin and", "Evidence: Aspirin") else 0.1 for text in inputs]


@NEEDS_NUMPY
class RagFilterCommandTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        FakeFilter.trained, FakeFilter.saves = [], []
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        build_fake_index(self.d)
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")
        search(self.d, "--method", "medcpt", "--split", "validation", "--k", "3")
        hits = read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "train.jsonl"))
        self.labels = [{"id": f"{r['id']}#{k}", "question_id": r["id"], "chunk_id": h["id"], "rank": k, "label": ["helpful", "not_helpful", "discard"][(n + k) % 3]}
                       for n, r in enumerate(hits) for k, h in enumerate(r["hits"], 1)]
        self.folder = os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)

    def tearDown(self):
        self.dir.cleanup()

    def train(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, *args])

    def apply(self, *args, method="medcpt", split="validation"):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", method, "--split", split, "--data", self.d, *args])

    def test_the_filter_judges_the_saved_search_of_the_model_named_and_writes_beside_it(self):
        self.train("--epochs", "1")
        replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies)
        with self.assertRaises(SystemExit) as caught:                                      # a reasoning search needs the model whose search it is
            self.apply(method="medcpt.baseline")
        self.assertIn("which model", str(caught.exception))
        self.apply("--model", MODEL, method="medcpt.baseline")
        out = search_dir(self.d, "medcpt.baseline+filter")
        self.assertTrue(out.endswith(os.path.join("medcpt.baseline+filter", MODEL)))
        self.assertEqual(utils.read_json(os.path.join(out, "validation.json"))["method"], "medcpt.baseline+filter")
        self.assertEqual(retriever.load_hits(self.d, "medcpt.baseline+filter", "validation", 2, model=MODEL)[1]["method"], "medcpt.baseline+filter")
        with self.assertRaises(SystemExit):                                                 # another model has no search to judge
            self.apply("--model", "mistral-small-3.2-24b-instruct", method="medcpt.baseline")

    def test_training_uses_the_helpful_and_not_helpful_pairs_keeps_the_best_epoch_and_records_it(self):
        with mock.patch.object(flt, "held_out", lambda question_id, share=0.1: question_id in ("q2", "q3")):         # two questions are held out
            self.train("--epochs", "3", "--lr", "0.001", "--optimizer", "adafactor", "--micro-batch", "2", "--accumulate", "3")
        [call] = FakeFilter.trained
        self.assertEqual((call["epochs"], call["lr"], call["optimizer"], call["batch"]), (3, 0.001, "adafactor", 6))
        used = len(call["train"]) + len(call["held"])
        self.assertEqual(used, sum(1 for r in self.labels if r["label"] != "discard"))                  # discarded pairs are not trained on
        self.assertEqual(FakeFilter.saves, [1, 2, 3])                                                   # each epoch had a better AUC than the one before
        with open(os.path.join(self.folder, "training.json"), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual((record["kept_epoch"], record["kept_held_out_score"], record["train_pairs"], record["held_out_pairs"]),
                         (3, 0.9, len(call["train"]), len(call["held"])))                               # the AUC decides, not the recall at 0.5
        held = FakeFilter().probabilities([h[0] for h in call["held"]])
        expected, at = flt.choose_threshold(held, [h[1] for h in call["held"]])
        self.assertGreater(len(call["held"]), 1)
        self.assertEqual((record["threshold"], record["held_out_recall_at_threshold"]), (expected, at))
        self.assertIn(expected, (0.1, 0.9))                                                                 # chosen among the values the filter gave
        weights = os.path.join(self.folder, "model", "model.safetensors")
        self.assertEqual(record["weights_sha256"], file_sha256(weights))
        with open(weights, encoding="utf-8") as f:
            self.assertEqual(f.read(), "weights of epoch 3\n")
        self.assertEqual(record["labels_sha256"], file_sha256(os.path.join(self.folder, "labels.jsonl")))

    def test_a_stopped_training_leaves_the_record_of_the_kept_epoch_and_a_finished_one_marks_it_complete(self):
        class Stopped(FakeFilter):
            def train(self, train, held, epochs, lr, micro_batch, accumulate, optimizer, seed, log, on_epoch=None):
                for epoch in (1, 2):
                    self.epoch = epoch
                    on_epoch(epoch, {"epoch": epoch, "train_loss": 1.0, "held_out": {"recall": 0.5, "auc": [0.4, 0.6][epoch - 1]}})
                raise KeyboardInterrupt                                                  # Ctrl+C after epoch 2
        with mock.patch.object(flt, "Filter", Stopped), self.assertRaises(KeyboardInterrupt):
            flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d])
        with open(os.path.join(self.folder, "training.json"), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual((record["complete"], record["epochs_done"], record["kept_epoch"], record["kept_held_out_score"]), (False, 2, 2, 0.6))
        self.assertEqual(len(record["history"]), 2)
        self.assertEqual(record["weights_sha256"], file_sha256(os.path.join(self.folder, "model", "model.safetensors")))
        self.train("--epochs", "3")                                                        # a finished run replaces it
        with open(os.path.join(self.folder, "training.json"), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual((record["complete"], record["epochs_done"]), (True, 3))

    def label_by_aspirin(self, discard=0):
        """Labels that the fake filter ranks perfectly: a passage is helpful when it starts with Aspirin. The first `discard` pairs are marked
        discarded instead (in the file, but never to be scored or trained on)."""
        texts = corpus.load_passages(self.d, {r["chunk_id"] for r in self.labels})
        self.labels = [{**r, "label": "discard" if i < discard else "helpful" if texts[r["chunk_id"]].startswith("Aspirin") else "not_helpful"}
                       for i, r in enumerate(self.labels)]
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        self.assertEqual({r["label"] for r in self.labels} - {"discard"}, {"helpful", "not_helpful"})
        self.usable = [r for r in self.labels if r["label"] != "discard"]

    def filtered(self):
        out = os.path.join(self.d, "processed", "retrieval", "medcpt+filter")
        with open(os.path.join(out, "validation.json"), encoding="utf-8") as f:
            return json.load(f), read_jsonl(os.path.join(out, "validation.jsonl"))

    def test_the_defaults_are_the_papers_and_training_stops_when_the_held_out_auc_stops_improving(self):
        self.train()
        call = FakeFilter.trained[-1]
        self.assertEqual((FakeFilter.created[-1][0], call["epochs"], call["lr"], call["batch"]), ("google/flan-t5-large", 40, 3e-5, 16))
        record = utils.read_json(os.path.join(self.folder, "training.json"))
        self.assertEqual((record["kept_epoch"], record["epochs_done"], record["stopped_early"], record["patience"]), (3, 8, True, 5))   # the AUC peaked at epoch 3
        self.train("--epochs", "5", "--patience", "1")
        record = utils.read_json(os.path.join(self.folder, "training.json"))
        self.assertEqual((record["kept_epoch"], record["epochs_done"], record["stopped_early"]), (3, 4, True))
        self.train("--epochs", "5", "--patience", "0")                                                  # 0: never stop early
        record = utils.read_json(os.path.join(self.folder, "training.json"))
        self.assertEqual((record["epochs_done"], record["stopped_early"]), (5, False))

    def test_the_filter_can_be_applied_in_half_precision_and_the_search_says_so(self):
        self.train()
        FakeFilter.loaded = []
        self.apply()
        self.apply("--bf16")
        self.assertEqual([flag for _, flag in FakeFilter.loaded], [False, True])
        self.assertTrue(self.filtered()[0]["filter"]["bf16"])

    def test_a_filter_without_trained_weights_stops_with_the_way_out(self):
        with self.assertRaises(SystemExit) as caught:
            self.apply()
        self.assertIn("filter-train", str(caught.exception))

    def cross_validate(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--folds", "2", "--epochs", "2", *args])

    def cv_record(self, name="cv.json"):
        with open(os.path.join(self.folder, name), encoding="utf-8") as f:
            return json.load(f)

    def test_cross_validation_scores_every_pair_once_by_a_model_that_never_saw_its_question_and_writes_no_model(self):
        self.label_by_aspirin(discard=2)
        self.cross_validate()
        record = self.cv_record()
        self.assertEqual((record["out_of_fold"]["auc"], record["out_of_fold"]["reading"]), (1.0, "above 0.5"))     # the fake ranks the labels perfectly
        self.assertEqual(record["settings"]["folds"], 2)
        by_pair = {r["id"]: r for r in self.usable}                                                          # discarded pairs are neither trained on nor scored
        scored = [pair for fold in (0, 1) for pair in self.cv_record(f"cv/fold{fold}.json")["pairs"]]
        self.assertEqual(sorted(scored), sorted(by_pair))                                                   # every pair exactly once
        questions = [{by_pair[pair]["question_id"] for pair in self.cv_record(f"cv/fold{fold}.json")["pairs"]} for fold in (0, 1)]
        self.assertFalse(questions[0] & questions[1])                                                        # a question is never split between two folds
        self.assertTrue(all(questions))
        self.assertEqual(len(FakeFilter.trained), 2)                                                        # one fresh model per fold
        for call in FakeFilter.trained:
            self.assertFalse({e[2] for e in call["train"]} & {e[2] for e in call["held"]})                  # nothing is trained on the questions it scores
            self.assertEqual(len(call["train"]) + len(call["held"]), len(self.usable))                      # and the other folds' pairs are all used
        self.assertFalse(os.path.exists(os.path.join(self.folder, "model")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "training.json")))
        self.assertEqual([r["fold"] for r in record["folds"]], [0, 1])
        self.assertEqual(len(record["folds"][0]["auc_per_epoch"]), 2)                                       # the learning curve of each fold, not used to choose anything

    def test_a_cut_short_night_continues_with_the_unfinished_folds_only(self):
        self.label_by_aspirin()
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 2)
        os.remove(os.path.join(self.folder, "cv.json"))
        os.remove(os.path.join(self.folder, "cv", "fold1.json"))                                              # the second fold never finished
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 3)                                                         # one more training, not two
        self.assertEqual(self.cv_record()["out_of_fold"]["auc"], 1.0)
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 3)                                                         # all folds done: nothing is trained again

    def test_saved_folds_made_with_other_settings_or_other_labels_are_never_mixed_in(self):
        self.label_by_aspirin()
        self.cross_validate()
        with self.assertRaises(SystemExit) as caught:
            flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--folds", "2", "--epochs", "3"])
        self.assertIn("other settings", str(caught.exception))
        self.labels = [dict(r, label="helpful" if i % 2 else "not_helpful") for i, r in enumerate(self.labels)]
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        with self.assertRaises(SystemExit):
            self.cross_validate()

    def test_folds_that_cannot_be_trained_say_why_in_plain_words(self):
        self.label_by_aspirin()
        with self.assertRaises(SystemExit) as caught:
            self.cross_validate("--folds", "4", "--limit-examples", "4")                              # 4 pairs of 2 questions in 4 folds: a fold is empty
        message = str(caught.exception)
        self.assertIn("too few questions", message)
        self.assertIn("label kind", message)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "cv_check")))                       # nothing was saved

    def test_a_quick_check_writes_its_own_files_and_needs_at_least_two_folds(self):
        self.label_by_aspirin()
        self.cross_validate("--limit-examples", "8")
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "cv_check.json")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "cv.json")))
        self.assertEqual(self.cv_record("cv_check.json")["settings"]["pairs"], 8)
        with self.assertRaises(SystemExit) as caught:
            flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--folds", "1"])
        self.assertIn("--folds at least 2", str(caught.exception))                                        # stopped by that rule, not by a later check

    def test_the_untrained_models_of_filter_check_are_shown_beside_the_cross_validation(self):
        self.label_by_aspirin()
        write_json(os.path.join(self.folder, "check.json"), {"features": [{"feature": "zero-shot google/flan-t5-large (no training): P(yes)", "auc": 0.55, "ci95": [0.5, 0.6]},
                                                                            {"feature": "passage length in words", "auc": 0.51, "ci95": [0.5, 0.52]}]})
        self.cross_validate()
        self.assertEqual([r["feature"] for r in self.cv_record()["untrained_reference_from_check_json"]], ["zero-shot google/flan-t5-large (no training): P(yes)"])

    def test_applying_a_trained_filter_also_reports_its_progress(self):
        self.train()
        logging.disable(logging.NOTSET)
        try:
            with self.assertLogs("filter-apply", "INFO") as logs:
                self.apply()
        finally:
            logging.disable(logging.INFO)
        self.assertTrue(any("pairs judged" in line for line in logs.output))

    def test_a_stopped_pass_goes_on_from_the_chunks_already_judged_and_gives_the_same_search(self):
        self.train()
        self.apply("--batch-size", "2")
        out = search_dir(self.d, "medcpt+filter")
        whole = read_jsonl(os.path.join(out, "validation.jsonl"))
        pairs = sum(len(r["hits"]) for r in whole)
        self.assertGreater(pairs, 4)
        os.remove(os.path.join(out, "validation.jsonl"))
        calls, crash = [], [True]

        class Crashing(FakeFilter):
            def probabilities(self, inputs, batch_size=16, log=None):
                calls.append(len(inputs))
                if len(calls) == 2 and crash[0]:
                    crash[0] = False                                                              # it crashes once, then works
                    raise RuntimeError("the GPU ran out of memory")
                return super().probabilities(inputs, batch_size, log)
        with mock.patch.object(flt, "JUDGE_BATCHES", 1), mock.patch.object(flt, "Filter", Crashing):
            with self.assertRaises(RuntimeError):                                              # stops on the second chunk of 2 pairs
                flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", "medcpt", "--batch-size", "2", "--data", self.d])
            checkpoint = os.path.join(out, "validation.partial.jsonl")
            self.assertEqual(len(read_jsonl(checkpoint)), 1 + 1)                                 # the header and the one finished chunk
            calls.clear()
            flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", "medcpt", "--batch-size", "2", "--data", self.d])
        self.assertEqual(sum(calls), pairs - 2)                                                  # only the pairs after the saved chunk were judged
        self.assertEqual(read_jsonl(os.path.join(out, "validation.jsonl")), whole)
        self.assertFalse(os.path.exists(checkpoint))                                             # a finished pass leaves no checkpoint

    def test_the_checkpoint_of_another_pass_is_never_used(self):
        self.train()
        self.apply("--batch-size", "2")
        out = search_dir(self.d, "medcpt+filter")
        whole = read_jsonl(os.path.join(out, "validation.jsonl"))
        write_jsonl(os.path.join(out, "validation.partial.jsonl"), [{"fingerprint": "another pass"}, {"p": [0.99, 0.99]}])
        self.apply("--batch-size", "2")
        self.assertEqual(read_jsonl(os.path.join(out, "validation.jsonl")), whole)             # the wrong numbers were not taken

    def test_apply_uses_the_cut_off_saved_by_training_unless_one_is_given(self):
        self.train()
        path = os.path.join(self.folder, "training.json")
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
        out = os.path.join(self.d, "processed", "retrieval", "medcpt+filter", "validation.json")

        def helpful():
            with open(out, encoding="utf-8") as f:
                return json.load(f)["filter"]

        for cut, everything in ((0.05, True), (0.95, False)):                       # the filter's probabilities are 0.1 and 0.9
            write_json(path, {**record, "threshold": cut})
            self.apply()
            info = helpful()
            self.assertEqual(info["threshold"], cut)
            self.assertEqual(info["helpful"] == info["pairs"], everything)
        self.apply("--threshold", "0.5")                                            # an explicit cut-off wins
        self.assertEqual(helpful()["threshold"], 0.5)
        os.remove(path)                                                             # no training record: the old default
        self.apply()
        self.assertEqual(helpful()["threshold"], 0.5)

    def test_a_check_run_keeps_nothing_and_bad_labels_stop_the_command(self):
        self.train("--limit-examples", "3", "--epochs", "1")
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "training_check.json")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "training.json")) or os.path.exists(os.path.join(self.folder, "model")))
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), [{**r, "label": "helpful"} for r in self.labels])           # one kind of label only
        with self.assertRaises(SystemExit):
            self.train()
        os.remove(os.path.join(self.folder, "labels.jsonl"))
        with self.assertRaises(SystemExit):
            self.train()
        with self.assertRaises(SystemExit):
            self.train("--epochs", "0")

    def test_the_filter_marks_every_hit_and_baseline_asks_only_with_the_helpful_ones_of_the_first_k(self):
        with self.assertRaises(SystemExit):
            self.apply()                                                                                # not trained yet
        self.train()
        self.apply()
        out = os.path.join(self.d, "processed", "retrieval", "medcpt+filter")
        rows = read_jsonl(os.path.join(out, "validation.jsonl"))
        base = {r["id"]: r["hits"] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "validation.jsonl"))}
        passage = {c["id"]: c["text"] for c in SEARCH_CHUNKS}
        for r in rows:
            self.assertEqual([h["id"] for h in r["hits"]], [h["id"] for h in base[r["id"]]])             # the same hits in the same order
            self.assertEqual([h["helpful"] for h in r["hits"]], [passage[h["id"]].startswith("Aspirin") for h in r["hits"]])
            self.assertTrue(all(h["p_helpful"] in (0.9, 0.1) for h in r["hits"]))
        with open(os.path.join(out, "validation.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual((meta["method"], meta["source_search"]["sha256"], meta["filter"]["weights"]["sha256"]),
                         ("medcpt+filter", file_sha256(os.path.join(self.d, "processed", "retrieval", "medcpt", "validation.jsonl")),
                          file_sha256(os.path.join(self.folder, "model", "model.safetensors"))))
        self.assertEqual(meta["filter"]["helpful"], sum(h["helpful"] for r in rows for h in r["hits"]))
        self.apply("--threshold", "0.9")                                                                  # "above" the threshold: 0.9 is not above 0.9
        with open(os.path.join(out, "validation.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["filter"]["helpful"], 0)
        self.apply()
        for k in (1, 2, 3):
            kept, info = retriever.load_hits(self.d, "medcpt+filter", "validation", k)
            self.assertEqual(kept, {r["id"]: [h["id"] for h in r["hits"][:k] if h["helpful"]] for r in rows})
            self.assertEqual(info["method"], "medcpt+filter")
        kept, _ = retriever.load_hits(self.d, "medcpt+filter", "validation", 1)
        self.assertTrue(any(not ids for ids in kept.values()) and any(ids for ids in kept.values()))        # with k = 1 both cases occur in this test
        sent = []

        class Recording(FakeClient):
            def ask(client, text):
                sent.append(text)
                return FakeClient.ask(client, text)
        with mock.patch.object(models, "Client", Recording), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            runner.rag_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt+filter", "--k", "1", "--allow-paid", "--data", self.d,
                             "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file"], system="baseline", command="baseline",
                            description="", method_help="", default_method="medcpt+filter", check_method=lambda method: None)   # the method guard is tested apart
        self.assertEqual(sum("retrieved documents" in text for text in sent), sum(1 for ids in kept.values() if ids))
        self.assertEqual(sum("retrieved documents" not in text and text.startswith(runner.PAPER_PROMPT.split("{")[0]) for text in sent),
                         sum(1 for ids in kept.values() if not ids))                                     # no helpful passage: the closed-book prompt
        folder = os.path.join(self.d, "results", "baseline", "medqa", "validation", "llama-3.1-8b-instruct__medcpt+filter-k1")
        self.assertEqual({p["id"]: p["context_ids"] for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))}, kept)

    def test_a_filtered_search_goes_stale_with_its_search_or_its_filter_and_cannot_be_made_by_retrieve(self):
        self.train()
        self.apply()
        retriever.load_hits(self.d, "medcpt+filter", "validation", 2)
        with self.assertRaises(SystemExit):
            self.apply(method="medcpt+filter")
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt+filter")
        with open(os.path.join(self.d, "processed", "medqa", "validation.jsonl"), "ab") as f:            # the questions of the search changed
            f.write(b"\n")
        with self.assertRaises(SystemExit):
            self.apply()
        with open(os.path.join(self.d, "processed", "medqa", "validation.jsonl"), "rb") as f:
            text = f.read()
        with open(os.path.join(self.d, "processed", "medqa", "validation.jsonl"), "wb") as f:
            f.write(text[:-1])
        weights = os.path.join(self.folder, "model", "model.safetensors")
        with open(weights, "a", encoding="utf-8") as f:
            f.write("changed\n")
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medcpt+filter", "validation", 2)                           # another filter than the one that judged
        self.train()
        search(self.d, "--method", "medcpt", "--split", "validation", "--k", "4")                       # the search changes: the filtered one is stale
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medcpt+filter", "validation", 2)
        self.apply()
        self.assertEqual(len(retriever.load_hits(self.d, "medcpt+filter", "validation", 2)[0]), 6)


@NEEDS_NUMPY
class PerModelSearchTests(unittest.TestCase):
    """The base paper lets the SAME model write the reasoning and answer, so each model keeps its own saved search: one never replaces or stands in
    for another's."""
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        self.results = os.path.join(self.d, "results")
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        build_fake_index(self.d)
        self.closed = self.closed_run("llama-3.1-8b-instruct", "Reasoning about case")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))

    def closed_run(self, model, words):
        folder = os.path.join(self.results, "no_retrieval", "medqa", "validation", model)
        write_replies(os.path.join(folder, "predictions.jsonl"),
                      [{"id": q["id"], "raw_output": f"{words} {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)], model)
        return folder

    def tearDown(self):
        self.dir.cleanup()

    def dry_run(self, model, method="medcpt.baseline"):
        return baseline.baseline_main(["--model", model, "--method", method, "--k", "2", "--dry-run", "--data", self.d, "--results", self.results])

    def hits_file(self, model):
        return os.path.join(search_dir(self.d, "medcpt.baseline", model), "validation.jsonl")

    def test_each_model_has_its_own_search_and_making_one_never_replaces_another(self):
        llama = file_sha256(self.hits_file("llama-3.1-8b-instruct"))
        with self.assertRaises(SystemExit) as caught:                                    # Mistral has no search yet: it is told how to make one
            retriever.load_hits(self.d, "medcpt.baseline", "validation", 2, model="mistral-small-3.2-24b-instruct")
        self.assertIn("retrieve", str(caught.exception))
        self.assertIn("--rationales", str(caught.exception))
        mistral = self.closed_run("mistral-small-3.2-24b-instruct", "Mistral's own reasoning about case")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(mistral, "predictions.jsonl"))
        self.assertEqual(file_sha256(self.hits_file("llama-3.1-8b-instruct")), llama)       # Llama's search is untouched
        self.assertTrue(os.path.isfile(self.hits_file("mistral-small-3.2-24b-instruct")))
        for model in ("llama-3.1-8b-instruct", "mistral-small-3.2-24b-instruct"):
            self.assertEqual(utils.read_json(os.path.join(search_dir(self.d, "medcpt.baseline", model), "validation.json"))["model"], model)
            self.assertEqual(retriever.load_hits(self.d, "medcpt.baseline", "validation", 2, model=model)[1]["method"], "medcpt.baseline")

    def test_a_reasoning_search_names_its_model_and_a_bare_replies_file_cannot_make_one(self):
        with self.assertRaises(SystemExit) as caught:
            retriever.search_folder(self.d, "medcpt.baseline")                              # a reasoning search needs a model
        self.assertIn("which model", str(caught.exception))
        self.assertEqual(retriever.search_folder(self.d, "medcpt"), retriever.search_folder(self.d, "medcpt", "any-model"))   # a plain search is the same for every model
        os.remove(os.path.join(self.closed, "run.json"))                                    # replies with no run.json: whose reasoning is it?
        with self.assertRaises(SystemExit) as caught:
            search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))
        self.assertIn("run.json", str(caught.exception))

    def test_a_renamed_closed_book_run_is_still_known_by_its_content(self):
        moved = os.path.join(self.results, "no_retrieval", "medqa", "validation", "renamed-folder")
        os.rename(self.closed, moved)
        self.assertEqual(retriever.load_hits(self.d, "medcpt.baseline", "validation", 2, results=self.results, model="llama-3.1-8b-instruct")[1]["k"], 2)

    def test_the_standard_rag_has_no_reasoning_so_any_model_may_answer_with_the_one_plain_search(self):
        search(self.d, "--method", "medcpt", "--k", "2")
        self.assertEqual(standard.standard_main(["--model", "mistral-small-3.2-24b-instruct", "--method", "medcpt", "--k", "2", "--dry-run", "--data", self.d,
                                                 "--results", self.results]), 0)


class CountingCrossEncoder(FakeCrossEncoder):
    """The fake cross-encoder that counts its calls (one per question here) and can stop the run at a given call, like a crash."""
    calls, crash_at = 0, None

    def score(self, query, passages):
        CountingCrossEncoder.calls += 1
        if CountingCrossEncoder.calls == CountingCrossEncoder.crash_at:
            raise RuntimeError("the GPU ran out of memory")
        return super().score(query, passages)


@NEEDS_NUMPY
class RerankCheckpointTests(unittest.TestCase):
    """A re-ranking that stops goes on from the questions already finished, gives the same search as one that never stopped, and never mixes in
    the checkpoint of another search."""
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        build_fake_index(self.d)
        self.replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        self.out = search_dir(self.d, "medcpt.baseline")
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, None

    def tearDown(self):
        self.dir.cleanup()

    def baseline(self, k="2"):
        return search(self.d, "--method", "medcpt.baseline", "--k", k, "--rationales", self.replies, reranker=CountingCrossEncoder)

    def partial(self):
        return os.path.join(self.out, "validation.partial.jsonl")

    def test_a_stopped_rerank_goes_on_from_the_finished_questions_and_gives_the_search_that_never_stopped(self):
        self.baseline()
        whole = read_jsonl(os.path.join(self.out, "validation.jsonl"))
        asked = CountingCrossEncoder.calls
        self.assertEqual(asked, len(QUESTIONS))
        self.assertFalse(os.path.exists(self.partial()))                                      # a finished search leaves no checkpoint
        os.remove(os.path.join(self.out, "validation.jsonl"))
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, 3
        with self.assertRaises(RuntimeError):
            self.baseline()                                                                    # stops at the third question
        self.assertEqual(len(read_jsonl(self.partial())), 1 + 2)                              # the header and the two finished questions
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, None
        self.baseline()
        self.assertEqual(CountingCrossEncoder.calls, len(QUESTIONS) - 2)                      # only the rest is re-ranked
        self.assertEqual(read_jsonl(os.path.join(self.out, "validation.jsonl")), whole)
        self.assertFalse(os.path.exists(self.partial()))

    def test_a_half_written_last_line_is_cut_off_and_the_checkpoint_of_another_search_is_not_used(self):
        CountingCrossEncoder.crash_at = 3
        with self.assertRaises(RuntimeError):
            self.baseline()
        with open(self.partial(), "a", encoding="utf-8") as f:
            f.write('{"id": "half-writ')                                                       # a kill in the middle of a write
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, None
        self.baseline()
        self.assertEqual(CountingCrossEncoder.calls, len(QUESTIONS) - 2)
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, 3
        with self.assertRaises(RuntimeError):
            self.baseline("2")
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, None
        self.baseline("3")                                                                     # another k: the saved questions are another search
        self.assertEqual(CountingCrossEncoder.calls, len(QUESTIONS))
        self.assertTrue(all(len(r["hits"]) == 3 for r in read_jsonl(os.path.join(self.out, "validation.jsonl"))))


@NEEDS_NUMPY
class FilterCheckCommandTests(unittest.TestCase):
    """filter-check on a small labelled set: every signal is scored against the labels, with an interval, and nothing but check.json is written."""
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = self.dir.name
        FakeFilter.created = []
        write_corpus(self.d, SEARCH_CORPUS)
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        build_fake_index(self.d)
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")
        hits = read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "train.jsonl"))
        texts = corpus.load_passages(self.d, {h["id"] for r in hits for h in r["hits"]})
        self.labels = [{"id": f"{r['id']}#{k}", "question_id": r["id"], "chunk_id": h["id"], "rank": k,
                        "label": "helpful" if texts[h["id"]].startswith("Aspirin") else "not_helpful"} for r in hits for k, h in enumerate(r["hits"], 1)]
        self.assertEqual({r["label"] for r in self.labels}, {"helpful", "not_helpful"})          # both kinds, or there is nothing to check
        self.folder = os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")
        discarded = [{**r, "id": r["id"] + "-discarded", "label": "discard"} for r in self.labels[:3]]       # in the file, but not to be scored
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels + discarded)
        write_json(os.path.join(self.folder, "report.json"), {"questions": 4, "per_question": 3})
        write_jsonl(os.path.join(self.folder, "closed", "predictions.jsonl"),
                    [{"id": f"q{i}", "logprob_sum": -1.0 * (i + 1), "logprob_tokens": 4} for i in range(4)])

    def tearDown(self):
        self.dir.cleanup()

    def check(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter), mock.patch.dict(flt.RERANKERS, {"medcpt": FakeCrossEncoder}):
            flt.filter_check_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--draws", "50", *args])
        with open(os.path.join(self.folder, "check.json"), encoding="utf-8") as f:
            return json.load(f)

    def rows(self, record):
        return {r["feature"]: r for r in record["features"]}

    def test_every_signal_gets_an_auc_with_an_interval_and_a_filter_that_separates_the_labels_reads_above_0_5(self):
        FakeFilter.logs = []
        record = self.check("--bases", "google/flan-t5-base,google/flan-t5-large")
        self.assertEqual(len(FakeFilter.logs), 2)
        self.assertTrue(all(log is not None for log in FakeFilter.logs))                              # each zero-shot pass reports its progress
        rows = self.rows(record)
        self.assertEqual((record["pairs"], record["questions"], record["draws"], record["not_checked"]), (len(self.labels), 4, 50, {}))
        self.assertIn("not corrected", record["note"])                                                  # eight signals looked at: one may show by chance
        self.assertEqual(record["helpful"] + record["not_helpful"], len(self.labels))
        for name in ("search position (rank 1 = best)", "passage length in words", flt.CONTROL, "MedCPT cross-encoder score against the question",
                     "MedCPT search score (higher = closer to the question)", "closed-book perplexity of the reply (higher = the model is less sure)"):
            self.assertIn(name, rows)
            self.assertLessEqual(rows[name]["ci95"][0], rows[name]["auc"] + 1e-9)
            self.assertGreaterEqual(rows[name]["ci95"][1], rows[name]["auc"] - 1e-9)
        for base in ("google/flan-t5-base", "google/flan-t5-large"):                              # the fake says 0.9 for an Aspirin passage, 0.1 for others
            row = rows[f"zero-shot {base} (no training): P(yes)"]
            self.assertEqual((row["auc"], row["ci95"], row["reading"]), (1.0, [1.0, 1.0], "above 0.5"))
        self.assertEqual(FakeFilter.created, [("google/flan-t5-base", True), ("google/flan-t5-large", True)])         # no training, half the memory
        self.assertEqual(record["zero_shot_models"], ["google/flan-t5-base", "google/flan-t5-large"])

    def test_each_signal_is_the_value_of_its_own_pair_not_of_another_row_or_question(self):
        for r in self.labels:                                   # questions of different make-up (q0 all helpful, q3 none), or a per-question signal cannot differ from chance
            r["label"] = "helpful" if r["question_id"] == "q0" else "not_helpful" if r["question_id"] == "q3" else r["label"]
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        rows = self.rows(self.check("--bases", ""))
        targets = [1 if r["label"] == "helpful" else 0 for r in self.labels]
        texts = corpus.load_passages(self.d, {r["chunk_id"] for r in self.labels})
        saved = {(r["id"], h["id"]): h["score"] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medcpt", "train.jsonl")) for h in r["hits"]}
        expected = {"passage length in words": [len(texts[r["chunk_id"]].split()) for r in self.labels],
                    "MedCPT cross-encoder score against the question": [len(texts[r["chunk_id"]].split()) for r in self.labels],      # the fake's score
                    "MedCPT search score (higher = closer to the question)": [saved[(r["question_id"], r["chunk_id"])] for r in self.labels],
                    "closed-book perplexity of the reply (higher = the model is less sure)":
                        [math.exp((int(r["question_id"][1:]) + 1) / 4) for r in self.labels]}              # the fixture's log-probabilities: -(i + 1) over 4 tokens
        for name, scores in expected.items():
            with self.subTest(signal=name):
                self.assertEqual(rows[name]["auc"], round(flt.auc_rank(scores, targets), 4))

    def test_a_discarded_pair_is_never_scored(self):
        record = self.check("--bases", "")
        self.assertEqual(record["pairs"], len(self.labels))                                         # the three discarded rows are in the file, not in the check

    def test_the_search_position_is_scored_with_rank_1_as_the_best(self):
        row = self.rows(self.check("--bases", ""))["search position (rank 1 = best)"]
        expected = flt.auc_rank([-r["rank"] for r in self.labels], [1 if r["label"] == "helpful" else 0 for r in self.labels])
        self.assertEqual(row["auc"], round(expected, 4))

    def test_no_models_reads_the_saved_files_only(self):
        with mock.patch.object(flt, "Filter", side_effect=AssertionError("no model may be loaded")), \
                mock.patch.dict(flt.RERANKERS, {"medcpt": lambda: self.fail("no cross-encoder may be loaded")}):
            flt.filter_check_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--draws", "20", "--no-models"])
        with open(os.path.join(self.folder, "check.json"), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual(record["zero_shot_models"], [])
        self.assertFalse(any("cross-encoder" in r["feature"] or "zero-shot" in r["feature"] for r in record["features"]))
        self.assertIn("passage length in words", self.rows(record))

    def test_a_missing_closed_book_run_or_a_stale_search_is_reported_not_guessed(self):
        os.remove(os.path.join(self.folder, "closed", "predictions.jsonl"))
        write_questions(self.d, "medqa", [{**q, "question": f"Another train question {i}"} for i, q in enumerate(QUESTIONS)], "train")      # the search is now stale
        record = self.check("--bases", "")
        self.assertEqual(set(record["not_checked"]), {"closed-book perplexity", "MedCPT search score"})
        rows = self.rows(record)
        self.assertNotIn("MedCPT search score (higher = closer to the question)", rows)
        self.assertNotIn("closed-book perplexity of the reply (higher = the model is less sure)", rows)

    def test_the_control_is_the_same_numbers_for_the_same_seed_and_a_different_one_for_another(self):
        first = self.rows(self.check("--bases", "", "--seed", "1"))[flt.CONTROL]
        again = self.rows(self.check("--bases", "", "--seed", "1"))[flt.CONTROL]
        other = self.rows(self.check("--bases", "", "--seed", "2"))[flt.CONTROL]
        self.assertEqual(first, again)
        self.assertNotEqual(first["auc"], other["auc"])

    def test_labels_of_one_kind_or_no_labels_stop_the_command(self):
        for row in self.labels:
            row["label"] = "helpful"
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        with self.assertRaises(SystemExit):
            flt.filter_check_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--no-models"])
        os.remove(os.path.join(self.folder, "labels.jsonl"))
        with self.assertRaises(SystemExit):
            flt.filter_check_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--no-models"])


class PipelineCheckTests(unittest.TestCase):
    def build(self, d):
        """A small but complete pipeline in d: questions with their report, corpus, MedCPT index, search, leakage report, one finished run."""
        self.results = os.path.join(d, "results")
        questions = [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)]
        report = {"splits": {}}
        for split in ("train", "validation", "test"):
            path = write_questions(d, "medqa", questions, split)
            report["splits"][split] = {"sha256": file_sha256(path), "written": len(questions)}
        write_json(os.path.join(d, "processed", "medqa", "report.json"), report)
        write_corpus(d, SEARCH_CORPUS)
        build_fake_index(d)
        search(d, "--method", "medcpt", "--k", "3")
        corpus.check_leakage_main(["--data", d])
        with mock.patch.object(models, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt", "--k", "2", "--allow-paid", "--data", d,
                                            "--results", self.results, "--env-file", "no-such-file"])
        self.run_folder = os.path.join(self.results, "standard", "medqa", "validation", "llama-3.1-8b-instruct__medcpt-k2")

    def levels(self, d, **kwargs):
        return {stage: level for level, stage, _ in check_pipeline(d, self.results, **kwargs)}

    def test_a_complete_pipeline_has_nothing_to_do_and_no_problem(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            self.assertEqual({s: level for s, level in self.levels(d).items() if level != "ok"}, {})
            self.assertEqual(print_status(d, self.results, out=lambda line: None), 0)

    def test_each_kind_of_damage_is_reported_as_a_problem_or_a_job_to_do(self):
        def append(path, data=b"\n"):
            with open(path, "ab") as f:
                f.write(data)
        corpus_file = lambda d: os.path.join(d, "processed", "corpus", "cpg.jsonl")                  # noqa: E731
        damage = {
            "a changed question file": (lambda d: append(os.path.join(d, "processed", "medqa", "test.jsonl"), b" "),
                                        {"medqa test": "PROBLEM", "leakage check": "PROBLEM", "search medcpt validation": "ok"}),
            "a changed corpus file": (lambda d: append(corpus_file(d), b" "), {"corpus cpg": "PROBLEM"}),
            "a changed index file": (lambda d: append(os.path.join(d, "processed", "index", "medcpt", "ids.txt"), b"x"),
                                     {"index medcpt": "PROBLEM"}),
            "a missing index file": (lambda d: os.remove(os.path.join(d, "processed", "index", "medcpt", "ids.txt")), {"index medcpt": "PROBLEM"}),
            "a corpus rebuilt after the index": (lambda d: update_corpus_sha(d), {"index medcpt": "PROBLEM", "leakage check": "PROBLEM"}),
            "a partial search": (lambda d: search(d, "--method", "medcpt", "--limit", "2"),
                                 {"search medcpt validation": "TODO"}),
            "a search of other questions": (lambda d: edit_search_meta(d), {"search medcpt validation": "PROBLEM"}),
            "a half-written answer": (lambda d: append(os.path.join(self.run_folder, "predictions.jsonl"), b'{"id": "q9", "pr'),
                                      {"run standard/medqa/validation/llama-3.1-8b-instruct__medcpt-k2": "PROBLEM"}),
            "a stopped run": (lambda d: stop_run(self.run_folder), {"run standard/medqa/validation/llama-3.1-8b-instruct__medcpt-k2": "TODO"}),
        }

        def update_corpus_sha(d):
            path = os.path.join(d, "processed", "corpus", "report.json")
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
            report["cpg"]["sha256"] = "0" * 64
            write_json(path, report)

        def edit_search_meta(d):
            path = os.path.join(d, "processed", "retrieval", "medcpt", "validation.json")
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
                self.assertEqual(print_status(d, self.results, out=lambda line: None),
                                 1 if "PROBLEM" in expected.values() else 0)

    def test_quick_does_not_hash_the_large_index_files(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            with open(os.path.join(d, "processed", "index", "medcpt", "embeddings.npy"), "ab") as f:
                f.write(b"\x00")
            self.assertEqual(self.levels(d, quick=True)["index medcpt"], "ok")
            self.assertEqual(self.levels(d)["index medcpt"], "PROBLEM")
