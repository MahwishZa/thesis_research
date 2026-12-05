"""Integration tests: the modules working together through the command functions, on temporary files (prepare and
prepare-medqa and build-corpus -> raw files, processed files and reports, with the downloads replaced by local fakes; the llm-only command -> its guard against paid calls and its dry run; run folders -> evaluate and compare).
No network, no key, no credit."""
import json
import os
import tempfile
import unittest
from unittest import mock

from src import utils
from src.data import preprocessing
from src.evaluation import evaluate
from src.pipelines import llm_only
from src.retrieval import corpus
from src.utils import file_sha256, read_jsonl, text_sha256, write_json
from tests.unit import medqa_row

QUESTIONS = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]


def write_questions(folder, name, questions):
    path = preprocessing.question_file(folder, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(q) + "\n" for q in questions)
    return path


class LlmOnlyCommandTests(unittest.TestCase):
    def test_a_paid_run_needs_allow_paid_and_a_dry_run_needs_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS)
            with self.assertRaises(SystemExit):
                llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--data", d])
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(llm_only.llm_only_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--dry-run"]), 0)


class EvaluateAndCompareTests(unittest.TestCase):
    def test_evaluate_refuses_an_unfinished_run_or_changed_questions_and_compare_needs_the_same_questions(self):
        with tempfile.TemporaryDirectory() as d:
            qs = [{"id": f"q{i}", "dataset": "medqa", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(4)]
            qpath = write_questions(d, "medqa", qs)
            settings = {"system": "llm_only", "dataset": "medqa", "questions_sha256": text_sha256(qpath), "model": "m"}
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
                self.assertEqual([(c["id"], c["word_start"], c["word_end"]) for c in chunks],
                                 [("textbook-anatomy_gray-00000", 0, 128), ("textbook-anatomy_gray-00001", 96, 224),
                                  ("textbook-anatomy_gray-00002", 192, 300)])
                with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                    report = json.load(f)["textbooks"]
                self.assertEqual((report["books"], report["chunks"], report["empty_books"], report["words_in_books"]), (2, 3, ["empty"], 300))
                self.assertEqual(report["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "textbooks.jsonl")))
                self.assertEqual(report["source"]["revision"], hub.REVISION)
                with mock.patch.object(corpus, "TEXTBOOKS_SHA256", {"textbooks": "0" * 64}), self.assertRaises(SystemExit):
                    corpus.build_corpus_main(["--data", d])
