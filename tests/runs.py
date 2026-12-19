"""Tests of src/runner.py, src/pipelines/, src/models/model.py, src/utils.py, src/main.py and src/evaluation/: the run loop and the system commands, the OpenRouter client, the shared helpers, accuracy, comparisons, Hit@k and duplicates. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
import contextlib
import http.client
import io
import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

from src import main, runner, utils
from src.evaluation import evaluate, metrics, semantic, show
from src.models import model
from src.models import model as models
from src.pipelines import no_retrieval, standard
from src.retrieval import corpus
from src.utils import (
    read_json,
    read_jsonl,
    text_sha256,
    write_json,
    write_jsonl,
    write_text,
)
from tests.offline import (
    NEEDS_NUMPY,
    QUESTIONS,
    SEARCH_CHUNKS,
    SEARCH_QUERIES,
    FakeClient,
    Library,
    expected_hits,
    logs_of,
    search,
    write_questions,
)


def run_closed(*args, **kwargs):
    """runner.run with the closed-book prompt, as the closed command uses it."""
    return runner.run(*args, make_prompt=runner.no_retrieval_prompt, **kwargs)


class PromptAndAnswerTests(unittest.TestCase):
    q = {"id": "medqa-1", "dataset": "medqa", "question": "Which one?", "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
         "answer": "C"}

    def test_the_prompt_is_the_papers_prompt_with_the_question_options_and_one_format_line(self):
        text = runner.no_retrieval_prompt(self.q)
        self.assertTrue(text.startswith("The following are multiple choice questions about medical knowledge. Solve them in a "
                                        "step-by-step fashion, starting by summarizing the available information. Output your "
                                        "explanation and single option from the given options as the final answer. Here is the "
                                        "question: Which one?\nA. one\nB. two\nC. three\nD. four"))
        self.assertTrue(text.endswith('End your reply with one last line of the form "Answer: <letter>".'))

    def test_the_answer_rule(self):
        letters = list("ABCD")
        cases = {"Some reasoning.\nAnswer: C": "C", "answer: (b)": None, "**Answer:** B": "B", "Answer: **D**": "D",
                 "Answer: C. Intubation": "C", "Answer: A\nWait.\nAnswer: D (four)": "D", "Therefore, the answer is (C) Intubation.": "C",
                 "The answer is B.\nAnswer: A": "A", "Answer: E": None, "Answer: Intubation (C)": None, "": None,
                 "The answer is a combination of factors.": None, "Final answer: B": "B"}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(runner.parse_answer(text, letters), expected)

    def test_the_answer_rule_reads_a_doubled_label_and_lets_a_clear_last_line_win(self):
        letters = list("ABCD")
        cases = {"Reasoning.\nFinal answer: Answer: B": "B", "Therefore, the final answer is: Answer: D": "D",
                 "I think Answer: C is right.": "C", "Final answer: Answer: B\nNote. Answer: D": "D", "Final answer: Answer: E": None,
                 "Answer: Anaemia is likely": None, "": None, "Answer: C. Intubation. Earlier: Answer: A": "C",
                 "Some reasoning.\nAnswer: C": "C", "The answer is B.\nAnswer: A": "A", "Answer: Intubation (C)": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(runner.parse_answer(text, letters), expected)
        self.assertEqual(sorted(runner.ANSWER_RULES), ["standard"])
        self.assertEqual(runner.STUDY_RULE, "standard")                                              # the study's one rule


class RunnerTests(unittest.TestCase):
    def test_the_fingerprint_does_not_depend_on_the_order_of_the_settings(self):
        self.assertEqual(runner.config_sha256({"a": 1, "b": {"x": 1, "y": 2}}), runner.config_sha256({"b": {"y": 2, "x": 1}, "a": 1}))
        self.assertNotEqual(runner.config_sha256({"a": 1}), runner.config_sha256({"a": 2}))

    def test_a_run_without_a_prompt_function_is_refused_before_anything_is_asked(self):
        asked = []
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            runner.run([{"id": "q", "question": "Q", "options": {"A": "x"}, "answer": "A"}], asked.append, d, {"model": "m", "dataset": "d"})
        self.assertEqual(asked, [])


class RunTests(unittest.TestCase):
    questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]
    settings = {"system": "no_retrieval", "dataset": "medqa", "model": "fake", "prompt": runner.NO_RETRIEVAL_NAME}

    def fake(self, calls, fail_on=None, refuse_on=None):
        def ask(text):
            qid = text.split("question: ")[1].split("\n")[0]
            calls.append(qid)
            if qid == fail_on:
                raise model.ApiError("HTTP 402: no credit")
            if qid == refuse_on:
                raise model.Refused("flagged")
            return {"text": "Reasoning.\nAnswer: A", "finish_reason": "stop", "served_by": "fake@host", "tokens_in": 10, "tokens_out": 5}
        return ask

    def test_a_second_command_on_a_folder_being_written_is_refused_and_a_stale_or_removed_lock_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            lock = os.path.join(d, runner.LOCK_FILE)
            calls = []
            seen = []

            def ask(text):
                seen.append(os.path.exists(lock))                       # the lock is there while the run asks
                return self.fake(calls)(text)
            run_closed(self.questions, ask, d, self.settings, limit=2)
            self.assertTrue(all(seen))
            self.assertFalse(os.path.exists(lock))                      # removed at the end
            with open(lock, "w", encoding="utf-8") as f:
                f.write("1\n")
            calls.clear()
            with self.assertRaises(SystemExit) as stop:
                run_closed(self.questions, self.fake(calls), d, self.settings)
            self.assertIn("another run", str(stop.exception))
            self.assertEqual(calls, [])
            old = time.time() - runner.LOCK_SECONDS - 5                 # a killed run's lock goes stale
            os.utime(lock, (old, old))
            run_closed(self.questions, self.fake(calls), d, self.settings)
            self.assertEqual(len(read_jsonl(os.path.join(d, "predictions.jsonl"))), 6)

    def test_a_run_answers_every_question_once_and_a_resumed_run_asks_only_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            with self.assertRaises(SystemExit):
                run_closed(self.questions, self.fake(calls, fail_on="Q3"), d, self.settings)
            saved = read_jsonl(os.path.join(d, "predictions.jsonl"))
            self.assertEqual(sorted(p["id"] for p in saved), ["q0", "q1", "q2"])
            with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "stopped")
            calls.clear()
            run_closed(self.questions, self.fake(calls), d, self.settings)
            self.assertEqual(calls, ["Q3", "Q4", "Q5"])
            saved = read_jsonl(os.path.join(d, "predictions.jsonl"))
            self.assertEqual(sorted(p["id"] for p in saved), [f"q{i}" for i in range(6)])
            self.assertTrue(all(p["pred"] == "A" and p["valid"] for p in saved))
            with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "complete")

    def test_a_run_cut_in_the_middle_of_a_write_resumes_and_asks_the_half_written_question_again(self):
        with tempfile.TemporaryDirectory() as d:
            run_closed(self.questions, self.fake([]), d, self.settings)
            path = os.path.join(d, "predictions.jsonl")
            with open(path, "rb") as f:
                lines = f.read().splitlines(keepends=True)
            with open(path, "wb") as f:
                f.write(b"".join(lines[:4]) + lines[4][:30])                      # the power failed while q4 was being written
            calls = []
            run_closed(self.questions, self.fake(calls), d, self.settings)
            self.assertEqual(calls, ["Q4", "Q5"])
            self.assertEqual(sorted(p["id"] for p in read_jsonl(path)), [f"q{i}" for i in range(6)])

    def test_a_finished_run_asked_again_asks_nothing_and_leaves_its_record_and_registry_as_they_are(self):
        with tempfile.TemporaryDirectory() as d:
            folder, registry = os.path.join(d, "run"), os.path.join(d, "experiments.jsonl")
            files = (os.path.join(folder, "run.json"), os.path.join(folder, "predictions.jsonl"), registry)
            def snapshot():
                return [Path(f).read_bytes() for f in files]
            run_closed(self.questions, self.fake([]), folder, self.settings, registry=registry)
            before, calls = snapshot(), []
            self.assertEqual(run_closed(self.questions, self.fake(calls), folder, self.settings, registry=registry), 6)
            self.assertEqual(calls, [])
            self.assertEqual(snapshot(), before)                                             # no new registry line, no rewritten run.json
            with self.assertRaises(SystemExit):                                              # other settings in the folder are still refused
                run_closed(self.questions, self.fake([]), folder, {**self.settings, "model": "other"}, registry=registry)

    def test_a_refusal_is_saved_as_an_invalid_answer_and_the_run_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            run_closed(self.questions, self.fake([], refuse_on="Q2"), d, self.settings)
            saved = {p["id"]: p for p in read_jsonl(os.path.join(d, "predictions.jsonl"))}
            self.assertEqual(len(saved), 6)
            self.assertIsNone(saved["q2"]["pred"])
            self.assertTrue(saved["q2"]["finish_reason"].startswith("refused"))

    def test_several_workers_give_the_same_answers(self):
        with tempfile.TemporaryDirectory() as d:
            run_closed(self.questions, self.fake([]), d, self.settings, workers=3)
            self.assertEqual(sorted(p["id"] for p in read_jsonl(os.path.join(d, "predictions.jsonl"))), [f"q{i}" for i in range(6)])

    def test_a_run_with_other_settings_in_the_same_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            run_closed(self.questions[:1], self.fake([]), d, self.settings)
            with self.assertRaises(SystemExit):
                run_closed(self.questions, self.fake([]), d, {**self.settings, "model": "other"})


class PassagesPromptTests(unittest.TestCase):
    def test_the_papers_prompt_is_kept_word_for_word_with_the_numbered_passages_in_front_of_the_question(self):
        q = {"question": "Which drug?", "options": {"A": "Aspirin", "B": "Insulin"}}
        prompt = runner.passages_prompt(q, ["First {passage} text.", "Second text."])
        start, end = runner.PAPER_PROMPT.split("Here is the question:")
        self.assertTrue(prompt.startswith(start))
        self.assertIn("[1] First {passage} text.\n[2] Second text.\n\nHere is the question: Which drug?\nA. Aspirin\nB. Insulin", prompt)
        self.assertTrue(prompt.endswith(runner.ANSWER_FORMAT))
        self.assertEqual(prompt.count("Here is the question:"), 1)
        self.assertNotEqual(runner.passages_sha256(), runner.no_retrieval_sha256())


class NoRetrievalCommandTests(unittest.TestCase):
    def test_a_paid_run_needs_allow_paid_and_a_dry_run_needs_no_key(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            with self.assertRaises(SystemExit):
                no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d])
            with mock.patch.dict(os.environ, {}, clear=True):
                self.assertEqual(no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--dry-run"]), 0)


class TestLockAndRecordTests(unittest.TestCase):
    def command(self, d, *args):
        with mock.patch.object(models, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--data", d, "--results", os.path.join(d, "results"),
                                           "--env-file", "no-such-file", *args])

    def config(self, d, split):
        with logs_of(self, "no_retrieval") as logs:
            self.command(d, "--split", split, "--dry-run")
        return logs.output[0].split("config_sha256 ")[1].split()[0], logs.output

    def test_the_train_split_can_be_asked_for_a_format_check_without_the_test_lock(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "train")
            self.command(d, "--split", "train", "--limit", "2", "--allow-paid")
            folder = os.path.join(d, "results", "no_retrieval", "medqa", "train", "llama")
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
            self.assertEqual(len(read_jsonl(os.path.join(d, "results", "no_retrieval", "medqa", "validation", "llama", "predictions.jsonl"))), 3)

    def test_the_test_split_runs_only_a_frozen_configuration_and_only_once_and_every_run_is_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", QUESTIONS, "validation")
            write_questions(d, "medqa", [{**q, "question": f"Secret test question {i}"} for i, q in enumerate(QUESTIONS)], "test")
            self.command(d, "--split", "validation", "--allow-paid")
            validation_run = os.path.join(d, "results", "no_retrieval", "medqa", "validation", "llama")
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
            self.assertTrue(os.path.isfile(os.path.join(d, "results", "no_retrieval", "medqa", "test", "llama", "run.json")))

    def test_a_stopped_run_is_recorded_too(self):
        with tempfile.TemporaryDirectory() as d:
            registry = os.path.join(d, "experiments.jsonl")
            def failing(text):
                raise runner.ApiError("HTTP 402: no credit")
            with self.assertRaises(SystemExit):
                run_closed(QUESTIONS, failing, os.path.join(d, "run"), {"system": "no_retrieval", "dataset": "medqa", "split": "validation", "model": "m"},
                             registry=registry)
            self.assertEqual([(r["status"], r["answered"]) for r in read_jsonl(registry)], [("stopped", 0)])
            line = read_jsonl(registry)[0]                                  # every field of a record line is there and named for its run
            self.assertEqual({k: line[k] for k in ("system", "dataset", "split", "model", "of")},
                             {"system": "no_retrieval", "dataset": "medqa", "split": "validation", "model": "m", "of": len(QUESTIONS)})
            self.assertEqual(line["folder"], os.path.join(d, "run").replace("\\", "/"))
            self.assertRegex(line["time"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d")
            self.assertEqual(len(line["config_sha256"]), 64)
            self.assertIn("code_commit", line)                              # the commit the run was made with (or "unknown" outside a repository)


@NEEDS_NUMPY
class RagCommandTests(Library):
    def setUp(self):
        super().setUp()
        self.sent = []
        self.retrieve("--k", "3")
        self.passage = {c["id"]: c["text"] for c in SEARCH_CHUNKS}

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
        with logs_of(self, "standard") as logs, mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.command("--dry-run"), 0)
        text = "\n".join(logs.output)
        self.assertIn("medcpt k=1)", text)
        self.assertIn("llama_standard_k1", text)
        self.assertNotIn("[2]", text)                                                        # one passage per question

    def test_a_dry_run_shows_the_prompt_with_the_retrieved_passages_and_needs_no_key_or_money(self):
        with logs_of(self, "standard") as logs, mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.command("--k", "2", "--dry-run"), 0)
        text = "\n".join(logs.output)
        self.assertIn("config_sha256", text)
        first = expected_hits(SEARCH_QUERIES[0], 1)[0]
        self.assertIn(f"[1] {self.passage[first]}", text)                                    # the best hit for the first question
        self.assertNotIn("[3]", text)
        with self.assertRaises(SystemExit):
            self.command("--k", "2")                                                           # no --allow-paid
        self.assertFalse(os.path.exists(os.path.join(self.d, "results", "experiments.jsonl")))

    def test_a_run_on_the_second_questions_reads_the_second_search_and_a_run_without_one_is_refused(self):
        second = [{**q, "id": f"c{i}", "dataset": "second", "question": f"Second case {i} {text}", "options": {k: "v" for k in "ABCDE"}}
                  for i, (q, text) in enumerate(zip(QUESTIONS, SEARCH_QUERIES, strict=True))]
        write_questions(self.d, "second", second, "validation")
        with self.assertRaises(SystemExit) as stop:                                          # only MedQA has been searched
            self.command("--dataset", "second", "--k", "2", "--dry-run")
        self.assertIn("--dataset second", str(stop.exception))
        search(self.d, "--dataset", "second", "--method", "medcpt", "--k", "3")
        with logs_of(self, "standard") as logs:
            self.assertEqual(self.command("--dataset", "second", "--k", "2", "--dry-run"), 0)
        text = "\n".join(logs.output)
        self.assertIn(f"[1] {self.passage[expected_hits(second[0]['question'], 1)[0]]}", text)      # the best hit for the first second question
        self.assertIn("Second case 0", text)
        self.assertIn(os.path.join("standard", "second", "validation").replace("\\", "/"), text.replace("\\", "/"))

    def test_the_test_split_runs_only_a_frozen_configuration_once_and_a_dry_run_never_shows_its_questions(self):
        write_questions(self.d, "medqa", [{**q, "question": f"Secret test question {i} aspirin"} for i, q in enumerate(QUESTIONS)], "test")
        results = os.path.join(self.d, "results")
        with self.assertRaises(SystemExit):                                                    # not searched yet
            self.command("--split", "test", "--k", "2", "--dry-run")
        self.retrieve("--k", "3", "--split", "test")
        with logs_of(self, "standard") as logs:
            self.command("--split", "test", "--k", "2", "--dry-run")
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
        folder = os.path.join(results, "standard", "medqa", "test", "llama_standard_k2")
        self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), 6)
        self.assertEqual([(r["split"], r["status"], r["config_sha256"]) for r in read_jsonl(os.path.join(results, "experiments.jsonl"))],
                         [("test", "complete", frozen)])

    def test_a_run_saves_each_answer_with_its_chunks_in_a_folder_named_by_model_method_and_k_and_is_recorded(self):
        self.command("--k", "2", "--allow-paid")
        folder = os.path.join(self.d, "results", "standard", "medqa", "validation", "llama_standard_k2")
        predictions = read_jsonl(os.path.join(folder, "predictions.jsonl"))
        hits = {r["id"]: [h["id"] for h in r["hits"]][:2] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "validation.jsonl"))}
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
        folder = os.path.join(results, "standard", "medqa", "validation", "llama_standard_k2")
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["answer_rule_at_run"], runner.STUDY_RULE)
        self.assertEqual(runner.STUDY_RULE, "standard")
        self.assertTrue(all(p["valid"] and p["pred"] == "A" for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))))
        with mock.patch.object(models, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):    # closed-book: the same rule
            no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--allow-paid", "--data", self.d, "--results", results, "--env-file", "no-such-file"])
        closed_folder = os.path.join(results, "no_retrieval", "medqa", "validation", "llama")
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
        folder = os.path.join(self.d, "results", "standard", "medqa", "validation", "llama_standard_k2")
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
        with logs_of(self, "standard") as logs:
            self.command("--split", "train", "--k", "2", "--limit", "2", "--dry-run")      # a dry run of a partial search does not fail
        self.assertIn("(train split, 2 questions", "\n".join(logs.output))
        for args in (["--k", "2"], ["--k", "2", "--limit", "4"]):                                 # all questions, or more than were searched
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.command("--split", "train", "--allow-paid", *args)
        self.assertEqual(self.sent, [])
        self.command("--split", "train", "--k", "2", "--limit", "3", "--allow-paid")
        self.assertEqual(len(self.sent), 3)
        folder = os.path.join(results, "standard", "medqa", "train", "llama_standard_k2")
        predictions = read_jsonl(os.path.join(folder, "predictions.jsonl"))
        self.assertEqual([p["id"] for p in predictions], [q["id"] for q in QUESTIONS[:3]])
        self.assertTrue(all(len(p["context_ids"]) == 2 for p in predictions))
        with self.assertRaises(SystemExit):                                                    # the train search is partial: the whole split is refused
            self.command("--split", "train", "--k", "2", "--allow-paid")

    def test_each_check_of_the_search_results_stops_the_command_on_its_own(self):
        retrieval = os.path.join(self.d, "processed", "retrieval", "medqa", "question")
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


class LlmTests(unittest.TestCase):
    def test_the_request_is_one_user_message_with_greedy_decoding_and_a_pinned_host_when_one_is_named(self):
        body = model.chat_request(model.MODELS["llama-3.1-8b-instruct"], "hello")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual((body["model"], body["temperature"], body["seed"]), ("meta-llama/llama-3.1-8b-instruct", 0.0, 0))
        self.assertEqual(body["provider"], {"order": ["deepinfra/fp8"], "allow_fallbacks": False})
        self.assertNotIn("provider", model.chat_request({k: v for k, v in model.MODELS["llama-3.1-8b-instruct"].items() if k != "route"}, "x"))
        pinned = model.chat_request({**model.MODELS["llama-3.1-8b-instruct"], "route": ["deepinfra"]}, "hello")
        self.assertEqual(pinned["provider"], {"order": ["deepinfra"], "allow_fallbacks": False})

    def test_the_reply_is_read_and_errors_are_told_apart(self):
        r = model.chat_reply({"model": "m", "provider": "p", "choices": [{"message": {"content": "Answer: A"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
        self.assertEqual(r, {"text": "Answer: A", "finish_reason": "stop", "served_by": "m@p", "tokens_in": 7, "tokens_out": 3})
        with_probs = model.chat_reply({"model": "m", "provider": "p", "usage": {"prompt_tokens": 7, "completion_tokens": 3},
                                       "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop",
                                                    "logprobs": {"content": [{"token": "H", "logprob": -0.5}, {"token": "i", "logprob": -1.5}]}}]})
        self.assertEqual((with_probs["logprob_sum"], with_probs["logprob_tokens"]), (-2.0, 2))
        broken = model.chat_reply({"choices": [{"message": {"content": "Hi"}, "logprobs": {"content": [{"token": "H", "logprob": None}]}}]})
        self.assertNotIn("logprob_sum", broken)                                   # a missing number: no perplexity rather than a wrong one
        self.assertNotIn("logprobs", model.chat_request(model.MODELS["llama-3.1-8b-instruct"], "q"))
        self.assertTrue(model.chat_request(model.MODELS["llama-3.1-8b-instruct"], "q", logprobs=True)["logprobs"])
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            self.assertEqual(model.Client("llama-3.1-8b-instruct").cfg["route"], ["deepinfra/fp8"])
            self.assertEqual(model.Client("llama-3.1-8b-instruct", route="coreweave/bf16").cfg["route"], ["coreweave/bf16"])
            self.assertEqual(model.MODELS["llama-3.1-8b-instruct"]["route"], ["deepinfra/fp8"])               # the pinned host itself is never changed
        with self.assertRaises(model.Refused):
            model.chat_reply({"error": {"message": "Your input was flagged"}})
        with self.assertRaises(model.ApiError):
            model.chat_reply({"error": {"message": "Insufficient credits"}})

    def test_a_busy_server_is_retried_and_other_errors_stop_at_once(self):
        busy = urllib.error.HTTPError("u", 429, "busy", {"Retry-After": "0"}, io.BytesIO(b"busy"))
        good = mock.MagicMock()
        good.__enter__.return_value.read.return_value = b'{"ok": 1}'
        log = mock.MagicMock()
        with mock.patch("urllib.request.urlopen", side_effect=[busy, good]), mock.patch("time.sleep"):
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}, log=log), {"ok": 1})
        self.assertIn("HTTP 429", log.warning.call_args[0][0])                            # the retry message says why the call failed
        html = mock.MagicMock()
        html.__enter__.return_value.read.return_value = b"<html>gateway</html>"
        cut = mock.MagicMock()
        cut.__enter__.return_value.read.side_effect = http.client.IncompleteRead(b"x")
        with mock.patch("urllib.request.urlopen", side_effect=[html, cut, good]), mock.patch("time.sleep") as slept:
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), {"ok": 1})       # a non-JSON and a cut reply are retried
            self.assertEqual(slept.call_count, 2)
        bad = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key"))
        with mock.patch("urllib.request.urlopen", side_effect=[bad]), self.assertRaises(model.ApiError):
            model.post_json("https://example.invalid/x", {}, {})
        flagged = urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO(b"input was flagged by moderation"))
        with mock.patch("urllib.request.urlopen", side_effect=[flagged]), self.assertRaises(model.Refused):
            model.post_json("https://example.invalid/x", {}, {})

    def test_a_rate_limit_is_waited_out_much_longer_than_other_busy_errors(self):
        def limited():
            return urllib.error.HTTPError("u", 429, "limited", {}, io.BytesIO(b"rate limited"))

        def failing():
            return urllib.error.HTTPError("u", 503, "down", {}, io.BytesIO(b"down"))
        good = mock.MagicMock()
        good.__enter__.return_value.read.return_value = b'{"ok": 1}'
        with mock.patch("urllib.request.urlopen", side_effect=[limited() for _ in range(15)] + [good]), mock.patch("time.sleep") as slept:
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), {"ok": 1})        # 15 limits in a row, then it works
            self.assertEqual(slept.call_count, 15)
            self.assertLessEqual(max(c.args[0] for c in slept.call_args_list), 120)
        with mock.patch("urllib.request.urlopen", side_effect=[limited() for _ in range(model.RATE_LIMIT_RETRIES + 1)]), mock.patch("time.sleep"):
            with self.assertRaises(model.ApiError) as caught:                                          # a limit that never clears stops in the end
                model.post_json("https://example.invalid/x", {}, {})
            self.assertIn("HTTP 429", str(caught.exception))
        with mock.patch("urllib.request.urlopen", side_effect=[failing() for _ in range(7)]), mock.patch("time.sleep") as slept:
            with self.assertRaises(model.ApiError):                                                    # any other busy error still stops after 6 retries
                model.post_json("https://example.invalid/x", {}, {})
            self.assertEqual(slept.call_count, 6)

    def test_passing_host_failures_are_retried_whatever_form_they_take(self):
        def reply(body):
            r = mock.MagicMock()
            r.__enter__.return_value.read.return_value = json.dumps(body).encode("utf-8")
            return r
        good = {"choices": [{"message": {"content": "Answer: A"}, "finish_reason": "stop"}]}
        cloudflare = urllib.error.HTTPError("u", 520, "unknown", {}, io.BytesIO(b"web server returned an unknown error"))
        dated = urllib.error.HTTPError("u", 503, "down", {"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, io.BytesIO(b"down"))
        endless = urllib.error.HTTPError("u", 503, "down", {"Retry-After": "86400"}, io.BytesIO(b"down"))
        in_body = reply({"error": {"code": 502, "message": "Provider returned error"}})
        cut_off = reply({"choices": [{"message": {"content": "Half an ans"}, "finish_reason": "error"}]})
        with mock.patch("urllib.request.urlopen", side_effect=[cloudflare, dated, endless, in_body, cut_off, reply(good)]), \
                mock.patch("time.sleep") as slept:
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), good)
        waits = [c.args[0] for c in slept.call_args_list]
        self.assertEqual(len(waits), 5)                                         # each of the five failures was waited out once
        self.assertEqual(waits[2], model.LONGEST_WAIT)                          # a day-long Retry-After is capped
        with mock.patch("urllib.request.urlopen", side_effect=[reply({"error": {"code": 502}}) for _ in range(7)]), mock.patch("time.sleep"):
            with self.assertRaises(model.ApiError):                             # a failure that never clears stops the run (it resumes later)
                model.post_json("https://example.invalid/x", {}, {})
        for final in ({"error": {"code": 402, "message": "Insufficient credits"}}, {"error": {"message": "Your input was flagged"}}):
            with mock.patch("urllib.request.urlopen", side_effect=[reply(final)]), mock.patch("time.sleep") as slept:
                self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), final)     # not passing: no retry, chat_reply decides
                self.assertEqual(slept.call_count, 0)

    def test_the_model_listing_gives_the_price_per_million_tokens(self):
        rows = model.model_rows({"data": [{"id": "meta-llama/llama-3.1-8b-instruct", "pricing": {"prompt": "0.00000005",
                                          "completion": "0.00000008"}, "context_length": 131072}]})
        by_model = {r["model"]: r for r in rows}
        self.assertEqual((by_model["llama-3.1-8b-instruct"]["usd_per_million_in"], by_model["llama-3.1-8b-instruct"]["usd_per_million_out"]),
                         (0.05, 0.08))
        self.assertFalse(model.model_rows({"data": []})[0]["found"])

    def test_the_three_models_are_listed_and_their_hosts_are_read(self):
        self.assertEqual({n: c["id"] for n, c in model.MODELS.items()},
                         {"llama-3.1-8b-instruct": "meta-llama/llama-3.1-8b-instruct",
                          "mistral-small-3.2-24b-instruct": "mistralai/mistral-small-3.2-24b-instruct",
                          "gpt-4o-mini-2024-07-18": "openai/gpt-4o-mini-2024-07-18"})
        self.assertEqual({n: c["route"] for n, c in model.MODELS.items()},                   # the fp8 hosts she chose; GPT-4o-mini: OpenAI itself
                         {"llama-3.1-8b-instruct": ["deepinfra/fp8"], "mistral-small-3.2-24b-instruct": ["deepinfra/fp8/flex"],
                          "gpt-4o-mini-2024-07-18": ["openai"]})
        self.assertEqual(model.chat_request(model.MODELS["gpt-4o-mini-2024-07-18"], "q")["provider"],
                         {"order": ["openai"], "allow_fallbacks": False})
        reply = {"data": {"id": "x", "endpoints": [
            {"provider_name": "HostA", "tag": "hosta/bf16", "quantization": "bf16", "pricing": {"prompt": "0.0000001", "completion": "0.0000003"},
             "context_length": 262144, "supported_parameters": ["temperature", "seed", "logprobs"]},
            {"provider_name": "HostB", "quantization": "fp8", "pricing": {"prompt": "0.00000008"}, "supported_parameters": ["temperature"]}]}}
        self.assertEqual(model.endpoint_rows(reply), [
            {"provider": "HostA", "tag": "hosta/bf16", "quantization": "bf16", "usd_per_million_in": 0.1, "usd_per_million_out": 0.3, "context": 262144, "seed": True, "logprobs": True},
            {"provider": "HostB", "tag": None, "quantization": "fp8", "usd_per_million_in": 0.08, "usd_per_million_out": None, "context": None, "seed": False, "logprobs": False}])
        self.assertEqual(model.endpoint_rows({}), [])

    def test_the_search_lists_every_model_whose_id_or_name_matches_in_any_case(self):
        listing = {"data": [{"id": "meta-llama/llama-3.1-8b-instruct", "name": "Meta: Llama 3.1 8B Instruct", "pricing": {"prompt": "0.00000002"}},
                            {"id": "x/other", "name": "Llama-3 based model"}, {"id": "openai/gpt-4o", "name": "GPT-4o"}]}
        self.assertEqual([r["id"] for r in model.search_rows(listing, "LLAMA-3")], ["meta-llama/llama-3.1-8b-instruct", "x/other"])
        self.assertEqual(model.search_rows(listing, "llama-3.1")[0]["usd_per_million_in"], 0.02)
        self.assertEqual(model.search_rows(listing, "claude"), [])


class OpenPaidClientTests(unittest.TestCase):
    def test_no_client_without_allow_paid_and_the_options_reach_the_client(self):
        log = mock.Mock()
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            with self.assertRaises(SystemExit) as caught:
                model.open_paid_client("llama-3.1-8b-instruct", False, "no-such-file", log)
            self.assertIn("--allow-paid", str(caught.exception))
            client = model.open_paid_client("llama-3.1-8b-instruct", True, "no-such-file", log, logprobs=True, route="coreweave/bf16")
        self.assertEqual(client.cfg["route"], ["coreweave/bf16"])
        log.warning.assert_not_called()

    def test_lines_of_the_env_file_that_are_not_name_value_are_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            write_text(path, "OPENROUTER_API_KEY=k\nnot a setting\n")
            log = mock.Mock()
            with mock.patch.dict(os.environ, {}, clear=True):
                model.open_paid_client("llama-3.1-8b-instruct", True, path, log)
        self.assertIn("2", log.warning.call_args[0][0])


class GluedWordsTests(unittest.TestCase):
    def test_a_rare_word_made_of_a_function_word_and_a_frequent_word_is_glued_looking_and_nothing_else_is(self):
        counts = {"antibiotic": 100, "ofantibiotic": 1, "andantibiotic": 19, "withantibiotic": 20, "ofzzzzzzz": 1, "ofdrug": 1, "drug": 500,
                  "theory": 3, "fromory": 1, "ory": 900, "inabcd": 1, "abcd": 100, "xxantibiotic": 1}
        self.assertEqual(corpus.glued_types(counts), {"ofantibiotic", "andantibiotic"})        # 20 uses is no longer rare; "ofdrug" is too short
        self.assertEqual(corpus.glued_types(counts, frequent=101), set())                       # "antibiotic" is not frequent enough then
        self.assertEqual(corpus.glued_types({}), set())


class UtilsTests(unittest.TestCase):
    def test_read_json_reads_a_file_and_names_a_missing_or_damaged_one(self):
        with tempfile.TemporaryDirectory() as d:
            good, bad = os.path.join(d, "good.json"), os.path.join(d, "bad.json")
            utils.write_json(good, {"a": [1, 2]})
            with open(bad, "w", encoding="utf-8") as f:
                f.write('{"a": [1, 2')                                                    # a write that was cut off
            self.assertEqual(utils.read_json(good), {"a": [1, 2]})
            for path in (bad, os.path.join(d, "missing.json")):
                with self.assertRaises(SystemExit) as caught:
                    utils.read_json(path)
                self.assertIn(path, str(caught.exception))
            with self.assertRaises(SystemExit):
                utils.update_json(bad, "k", 1)                                            # no section is written over a damaged report
            with open(bad, encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"a": [1, 2')


    def test_files_are_written_with_lf_and_a_windows_copy_has_the_same_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            lf, crlf = os.path.join(d, "lf.jsonl"), os.path.join(d, "crlf.jsonl")
            write_text(lf, "a\nb\n")
            with open(lf, "rb") as f:
                self.assertEqual(f.read(), b"a\nb\n")
            with open(crlf, "wb") as f:
                f.write(b"a\r\nb\r\n")
            self.assertEqual(text_sha256(crlf), text_sha256(lf))

    def test_a_cut_download_is_retried_and_a_short_one_is_never_taken_for_whole(self):
        def reply(parts, length, status=200):
            r = mock.MagicMock()
            r.__enter__.return_value.status, r.__enter__.return_value.headers = status, {"Content-Length": str(length)}
            r.__enter__.return_value.read.side_effect = [*parts, b""]
            return r
        with tempfile.TemporaryDirectory() as d, mock.patch("time.sleep") as slept:
            path = os.path.join(d, "raw", "file.jsonl")
            with mock.patch("urllib.request.urlopen", side_effect=[reply([b"part", ConnectionError("cut")], 10), reply([b"whole file"], 10)]) as opened:
                utils.fetch("https://example.invalid/file.jsonl", path)
            self.assertEqual((opened.call_count, slept.call_count, os.listdir(os.path.dirname(path))), (2, 1, ["file.jsonl"]))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), b"whole file")
            os.unlink(path)
            with mock.patch("urllib.request.urlopen", side_effect=lambda *a, **k: reply([b"part"], 10)) as opened, \
                    self.assertRaises(http.client.IncompleteRead):
                utils.fetch("https://example.invalid/file.jsonl", path)               # 4 bytes of 10, every time
            self.assertEqual((opened.call_count, os.listdir(os.path.dirname(path))), (4, []))
            big = os.path.join(d, "big.tar.gz")                                      # a resumed download keeps what it has and goes on
            with mock.patch("urllib.request.urlopen", side_effect=[reply([b"hello "], 11), reply([b"world"], 5, 206)]) as opened:
                utils.fetch("https://example.invalid/big.tar.gz", big, resume=True)
            self.assertEqual(opened.call_args[0][0].get_header("Range"), "bytes=6-")
            with open(big, "rb") as f:
                self.assertEqual(f.read(), b"hello world")

    def test_only_network_failures_and_busy_servers_are_retried(self):
        def http_error(code):
            return urllib.error.HTTPError("u", code, "x", {}, io.BytesIO(b""))
        with mock.patch("time.sleep"):
            calls = iter([http_error(503), http_error(429), "ok"])
            def flaky():
                outcome = next(calls)
                if outcome != "ok":
                    raise outcome
                return outcome
            self.assertEqual(utils.retrying(flaky), "ok")
            with self.assertRaises(ValueError):
                utils.retrying(flaky, tries=0)                                           # no attempt at all is a mistake, not a silent None
            for error in (http_error(404), PermissionError("disk")):
                count = []
                def failing(count=count, error=error):
                    count.append(1)
                    raise error
                with self.subTest(error=repr(error)), self.assertRaises(type(error)):
                    utils.retrying(failing)
                self.assertEqual(len(count), 1)                                       # not retried
            count = []
            def always_down():
                count.append(1)
                raise ConnectionError("down")
            with self.assertRaises(ConnectionError):
                utils.retrying(always_down)
            self.assertEqual(len(count), 4)

    def test_a_jsonl_file_is_written_whole_or_not_at_all_and_a_torn_last_line_is_cut_off(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.jsonl")
            utils.write_jsonl(path, ({"i": i} for i in range(3)))                    # records from a generator are streamed
            self.assertEqual(read_jsonl(path), [{"i": 0}, {"i": 1}, {"i": 2}])
            def broken():
                yield {"i": 9}
                raise RuntimeError("stopped")
            with self.assertRaises(RuntimeError):
                utils.write_jsonl(path, broken())
            self.assertEqual((read_jsonl(path), os.listdir(d)), ([{"i": 0}, {"i": 1}, {"i": 2}], ["x.jsonl"]))
            with open(path, "ab") as f:
                f.write(b'{"i": 3, "tex')                                            # a write cut by a power failure
            self.assertEqual(utils.repair_jsonl(path), 13)
            self.assertEqual(read_jsonl(path), [{"i": 0}, {"i": 1}, {"i": 2}])
            self.assertEqual((utils.repair_jsonl(path), utils.repair_jsonl(os.path.join(d, "none.jsonl"))), (0, 0))
            with open(path, "wb") as f:
                f.write(b'{"i": 0')                                                   # only a torn line: nothing is kept
            self.assertEqual((utils.repair_jsonl(path), os.path.getsize(path)), (7, 0))

    def test_one_section_of_a_report_is_set_and_the_others_are_kept(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "report.json")
            utils.update_json(path, "a", {"n": 1})
            utils.update_json(path, "b", {"n": 2})
            utils.update_json(path, "a", {"n": 3})
            with open(path, encoding="utf-8") as f:
                self.assertEqual(json.load(f), {"a": {"n": 3}, "b": {"n": 2}})


class LargeFileHashTests(unittest.TestCase):
    def test_a_large_file_is_hashed_once_while_its_size_and_time_stay_and_again_when_either_changes(self):
        with tempfile.TemporaryDirectory() as d:
            big, small = os.path.join(d, "big.npy"), os.path.join(d, "small.json")
            for path in (big, small):
                with open(path, "wb") as f:
                    f.write(b"x" * 100)
            calls = []
            real = utils.file_digest

            def counting(path, algorithm="sha256"):
                calls.append(os.path.basename(path))
                return real(path, algorithm)
            with mock.patch.object(utils, "LARGE_FILE", 50), mock.patch.object(utils, "file_digest", counting), mock.patch.dict(utils._large_hashes, clear=True):
                first = utils.file_sha256(big)
                self.assertEqual(utils.file_sha256(big), first)
                self.assertEqual(calls, ["big.npy"])                                        # read once
                with open(big, "r+b") as f:
                    f.write(b"y")                                                            # same size ...
                os.utime(big, ns=(1, 1))                                                     # ... another time
                self.assertNotEqual(utils.file_sha256(big), first)
                with open(big, "ab") as f:
                    f.write(b"z")                                                            # another size
                os.utime(big, ns=(1, 1))
                utils.file_sha256(big)
                self.assertEqual(calls, ["big.npy"] * 3)
                with mock.patch.object(utils, "LARGE_FILE", 1000):
                    utils.file_sha256(small)
                    utils.file_sha256(small)
                self.assertEqual(calls[3:], ["small.json", "small.json"])                   # a small file is always read again


class TimeLeftTests(unittest.TestCase):
    def test_the_time_left_follows_the_speed_so_far(self):
        self.assertEqual(utils.time_left(50, 500, 300), "; about 45 min left")           # 50 answers in 5 minutes: 450 more take 45 minutes
        self.assertEqual(utils.time_left(50, 1272, 300), "; about 2.0 h left")            # from 90 minutes on, in hours
        self.assertEqual(utils.time_left(100, 10000, 600), "; about 16.5 h left")
        self.assertEqual(utils.time_left(99, 100, 1), "; about 1 min left")
        self.assertEqual((utils.time_left(0, 100, 5), utils.time_left(100, 100, 5)), ("", ""))


class MainTests(unittest.TestCase):
    def test_an_unknown_command_is_named_on_stderr_and_the_help_alone_is_not_an_error(self):
        with mock.patch("builtins.print") as shown:
            main.main(["no-such-command"])
        self.assertTrue(any(c.args == ("unknown command 'no-such-command'",) and c.kwargs.get("file") is sys.stderr for c in shown.call_args_list))
        with mock.patch("builtins.print") as shown:
            main.main(["--help"])
        self.assertFalse(any("unknown command" in str(c) for c in shown.call_args_list))


class RetrievalCheckTests(unittest.TestCase):
    def question(self, qid, options, answer):
        return {"id": qid, "options": dict(zip("ABCD", options, strict=True)), "answer": answer}

    def test_precision_control_margin_and_any_hit(self):
        q = self.question("q1", ["Gentamicin", "Ciprofloxacin", "Ceftriaxone", "Nitrofurantoin"], "D")
        passages = {"p1": "Use nitrofurantoin.", "p2": "Gentamicin and ciprofloxacin are unsafe.", "p3": "Nothing here."}
        figures = evaluate.answer_mention([q], {"q1": ["p1", "p2", "p3"]}, passages, [1, 2], draws=20)
        self.assertEqual((figures[1]["precision"], figures[1]["control"], figures[1]["any_hit"]), (1.0, 0.0, 1.0))
        self.assertAlmostEqual(figures[2]["precision"], 0.5)
        self.assertAlmostEqual(figures[2]["control"], (0.5 + 0.5 + 0.0) / 3)         # gentamicin, ciprofloxacin, ceftriaxone in the top two
        self.assertAlmostEqual(figures[2]["margin"], 0.5 - 1 / 3)


class SplitByAnswerTests(unittest.TestCase):
    def test_questions_are_split_by_the_study_rule_reading_of_the_saved_reply(self):
        qs = [{"id": f"q{i}", "options": {"A": "x", "B": "y", "C": "z", "D": "w"}, "answer": "B"} for i in range(4)]
        preds = {"q0": {"id": "q0", "raw_output": "so\nAnswer: B", "pred": "A"},         # the saved letter is wrong, the reply says B: the reply counts
                 "q1": {"id": "q1", "raw_output": "so\nAnswer: C", "pred": "C"},
                 "q2": {"id": "q2", "raw_output": "no letter at all", "pred": None}}       # unreadable: wrong; q3 was never answered: wrong
        right, wrong = evaluate.split_by_correct(qs, preds)
        self.assertEqual(([q["id"] for q in right], [q["id"] for q in wrong]), (["q0"], ["q1", "q2", "q3"]))


class RunFixtures:
    """Questions (OPTIONS and ANSWERS of the test class, four options each) and finished runs on them, written to a temporary folder."""

    def question(self, qid):
        return {"id": qid, "question": "Which drug should be given?", "options": dict(zip("ABCD", self.OPTIONS[qid], strict=True)), "answer": self.ANSWERS[qid]}

    def make_run(self, d, name, system, answers, contexts=None, status="complete", sha=None, retrieval=None):
        folder = os.path.join(d, "results", system, "second", "validation", name)
        os.makedirs(folder)
        qpath = os.path.join(d, "data", "processed", "evaluation", "second", "validation.jsonl")
        write_json(os.path.join(folder, "run.json"), {"settings": {"system": system, "dataset": "second", "split": "validation", "questions_sha256": sha or text_sha256(qpath),
                                                                   "model": "m1", **({"retrieval": retrieval} if retrieval else {})},
                                                      "status": status, "answered": len(answers), "of": len(self.OPTIONS)})
        write_jsonl(os.path.join(folder, "predictions.jsonl"), [{"id": i, "pred": a, "raw_output": f"so\nAnswer: {a}", **({"context_ids": contexts[i]} if contexts else {})}
                                                                 for i, a in answers.items()])
        return folder


class EvidenceCheckTests(RunFixtures, unittest.TestCase):
    OPTIONS = {"q1": ("Aspirin", "Warfarin", "Heparin", "Statin"), "q2": ("Aspirin", "Warfarin", "Heparin", "Statin"),
               "q3": ("Aspirin", "Warfarin", "Heparin", "Statin"), "q4": ("Aspirin", "Warfarin", "Heparin", "Statin")}
    ANSWERS = {"q1": "A", "q2": "B", "q3": "C", "q4": "D"}
    PASSAGES = {"p1": "Aspirin is the first line.", "p2": "Warfarin is for valves.", "p3": "Nothing useful here.", "p4": "Heparin is given in the acute phase."}

    def test_an_answer_is_one_of_six_kinds_by_what_its_passages_name(self):
        kinds = {(r, g, c): evaluate.evidence_type(r, g, c) for r in (True, False) for g in (True, False) for c in (True, False)}
        self.assertEqual(kinds[(True, True, True)], "right, option named")
        self.assertEqual(kinds[(True, False, False)], "right, not named")
        self.assertEqual(kinds[(False, True, False)], "wrong, right option named")
        self.assertEqual(kinds[(False, False, True)], "wrong, chosen option named")
        self.assertEqual(kinds[(False, True, True)], "wrong, both named")
        self.assertEqual(kinds[(False, False, False)], "wrong, neither named")
        self.assertEqual(set(evaluate.EVIDENCE_TYPES), {k for k in kinds.values()})

    def test_the_rows_skip_questions_without_passages_and_with_long_options_and_count_an_unreadable_answer_as_wrong(self):
        long_options = {"id": "q5", "options": dict(zip("ABCD", ["a very long option text", "b", "c", "d"], strict=True)), "answer": "A"}
        questions = [self.question("q1"), self.question("q2"), self.question("q3"), long_options]
        predictions = {"q1": {"pred": "A"}, "q2": {"pred": None}, "q3": {"pred": "A"}, "q5": {"pred": "A"}}
        contexts = {"q1": ["p1"], "q2": ["p2"], "q3": ["p1", "p4"], "q5": ["p1"]}                          # q4 has no passages
        rows = evaluate.evidence_rows(questions, predictions, contexts, self.PASSAGES)
        self.assertEqual(rows, {"q1": (True, True, True), "q2": (False, True, False), "q3": (False, True, True)})

    def test_the_overlap_is_the_mean_jaccard_of_the_passage_sets_and_the_mean_number_shared(self):
        a = {"q1": ["p1"], "q2": ["p2"], "q3": ["p1"], "q4": ["p3"]}
        b = {"q1": ["p1", "p4"], "q2": ["p2"], "q3": ["p3"], "q4": ["p3"], "q9": ["p1"]}
        self.assertEqual(evaluate.passage_overlap(a, b), ((0.5 + 1 + 0 + 1) / 4, 0.75))
        self.assertIsNone(evaluate.passage_overlap(a, {"q9": ["p1"]}))

    def check(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(evaluate, "load_passages", return_value=self.PASSAGES), mock.patch("sys.stdout", out):
            evaluate.evidence_check_main([*args, "--data", os.path.join(d, "data")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def test_the_command_counts_the_kinds_the_fixed_and_broken_answers_and_the_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in ("q1", "q2", "q3", "q4")], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "B", "q2": "A", "q3": "C", "q4": "A"})
            first = self.make_run(d, "rag1", "baseline", {"q1": "A", "q2": "B", "q3": "A", "q4": "A"},
                                  {"q1": ["p1"], "q2": ["p2"], "q3": ["p1"], "q4": ["p3"]})
            second = self.make_run(d, "rag2", "proposed", {"q1": "A", "q2": "B", "q3": "C", "q4": "A"},
                                   {"q1": ["p1", "p4"], "q2": ["p2"], "q3": ["p3"], "q4": ["p3"]})
            lines = self.check("--run", first, "--run", second, "--against", none, d=d)
        rows = {line.split()[0].rsplit("/", 1)[-1]: line for line in lines if "(" in line and "%" in line}
        self.assertIn("rag1 4 2 ( 50.0%) 0 ( 0.0%) 0 ( 0.0%) 1 ( 25.0%) 0 ( 0.0%) 1 ( 25.0%)", rows["rag1"])           # q1, q2 right and named; q3 misled; q4 neither
        self.assertIn("rag2 4 2 ( 50.0%) 1 ( 25.0%) 0 ( 0.0%) 0 ( 0.0%) 0 ( 0.0%) 1 ( 25.0%)", [line for line in lines if "rag2 4 " in line][0])     # q3 right without a passage naming it
        fixed_broken = [line for line in lines if line.split()[0].endswith("rag1") and line.count("%") == 0]
        self.assertEqual(fixed_broken[0].split()[1:], ["2", "2", "1", "1", "0"])         # q1 and q2 fixed (the right option named); q3 broken (the chosen option named)
        self.assertTrue(any(line.endswith("rag2 62.5%, 0.8 passages") for line in lines))

    def test_the_command_ranks_the_passages_against_the_right_option_and_a_wrong_option_control(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in ("q1", "q2", "q3", "q4")], "validation")
            first = self.make_run(d, "rag1", "baseline", {"q1": "A", "q2": "B", "q3": "A", "q4": "A"},
                                  {"q1": ["p1"], "q2": ["p2"], "q3": ["p1"], "q4": ["p3"]})
            second = self.make_run(d, "rag2", "proposed", {"q1": "A", "q2": "B", "q3": "C", "q4": "A"},
                                   {"q1": ["p1", "p4"], "q2": ["p2"], "q3": ["p3"], "q4": ["p3"]})
            lines = self.check("--run", first, "--run", second, d=d)
        ranked = {(line.split()[0].rsplit("/", 1)[-1], key): line.split(label, 1)[1].split()
                  for line in lines for label, key in (("right option", "gold"), ("wrong (control)", "control")) if f" {label} " in line}
        # rag1: q1 and q2 have the right option first, q3 and q4 not at all; q3's only passage names a wrong option; one passage each, no redundancy
        self.assertEqual(ranked[("rag1", "gold")], ["0.500"] * 6)
        self.assertEqual(ranked[("rag1", "control")], ["0.250"] * 6)
        # rag2: q1 gets a second passage naming a wrong option (rank 2: hit@3 1, reciprocal rank 0.5, NDCG 1/log2(3)); the two share no 4-gram
        self.assertEqual(ranked[("rag2", "gold")], ["0.500"] * 6 + ["0.000"])
        self.assertEqual(ranked[("rag2", "control")][:6], ["0.000", "0.250", "0.250", "0.125", "0.125", f"{0.25 / math.log2(3):.3f}"])
        self.assertIn("0 questions differ, W+ 0.0, W- 0.0, p 1.0000", [line for line in lines if "Wilcoxon" in line][0])   # the same NDCG on every question

    def similarity(self, *args, d):
        texts = sorted(self.OPTIONS["q1"])
        one_hot = lambda batch: [[1.0 if t == u else 0.0 for u in texts] for t in batch]          # noqa: E731
        out = io.StringIO()
        with mock.patch.object(evaluate, "load_text_encoder", return_value=one_hot), mock.patch("sys.stdout", out):
            evaluate.answer_similarity_main([*args, "--batch-size", "3", "--data", os.path.join(d, "data")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def test_the_answer_similarity_gives_median_accuracy_and_mean_per_measure_and_a_wilcoxon_test(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in ("q1", "q2", "q3", "q4")], "validation")
            first = self.make_run(d, "rag1", "baseline", {"q1": "A", "q2": "B", "q3": "A", "q4": "A"})       # right, right, wrong, wrong
            second = self.make_run(d, "rag2", "proposed", {"q1": "A", "q2": "B", "q3": "C", "q4": "A"})      # right, right, right, wrong
            lines = self.similarity("--run", first, "--run", second, d=d)
            cells = {line.split()[0].rsplit("/", 1)[-1]: line.split()[1:] for line in lines if line.split()[0].endswith(("rag1", "rag2"))}
            # with one-hot vectors the cosine is 1 for the right option and 0 otherwise; the one-word options give Jaccard the same values
            self.assertEqual(cells["rag1"][:6], ["50.00%"] * 6)
            self.assertEqual(cells["rag2"][:6], ["100.00%", "75.00%", "75.00%"] * 2)
            jw = [metrics.jaro_winkler("Aspirin", t) for t in ("Heparin", "Statin")]
            self.assertEqual(cells["rag1"][8], f"{100 * (2 + sum(jw)) / 4:.2f}%")
            self.assertIn("1 questions differ, W+ 1.0, W- 0.0, p 1.0000", [line for line in lines if "Wilcoxon" in line][0])
            stopped = self.make_run(d, "stopped", "baseline", {"q1": "A"}, status="stopped")
            other = self.make_run(d, "other", "baseline", {"q1": "A"}, sha="0" * 64)
            for args, word in (((stopped,), "finish it first"), ((first, other), "same questions")):
                with self.assertRaises(SystemExit) as caught:
                    self.similarity(*[x for run in args for x in ("--run", run)], d=d)
                self.assertIn(word, str(caught.exception))

    def test_a_run_without_passages_an_unfinished_run_and_other_questions_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in ("q1", "q2", "q3", "q4")], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "A"})
            ok = self.make_run(d, "ok", "baseline", {"q1": "A"}, {"q1": ["p1"]})
            stopped = self.make_run(d, "stopped", "baseline", {"q1": "A"}, {"q1": ["p1"]}, status="stopped")
            other = self.make_run(d, "other", "baseline", {"q1": "A"}, {"q1": ["p1"]}, sha="0" * 64)
            for args, word in (((none,), "without retrieval"), ((stopped,), "finish it first"), ((ok, other), "same questions")):
                with self.assertRaises(SystemExit) as caught:
                    self.check(*[x for run in args for x in ("--run", run)], d=d)
                self.assertIn(word, str(caught.exception))


class SemanticMetricsTests(unittest.TestCase):
    """src/evaluation/semantic.py (metrics-report): the figures by hand on one question, the statistics, the tables and the files, and the command on a small tree of runs."""

    def test_the_words_of_a_text_leave_out_the_function_words_and_the_jaccard_is_the_shared_share(self):
        self.assertEqual(semantic.word_set("The patient has a Fever, fever!"), {"patient", "fever"})
        self.assertEqual(semantic.jaccard_words("Aspirin treats fever", "fever aspirin dose"), 0.5)          # {aspirin, treats, fever} against {fever, aspirin, dose}: 2 of 4
        self.assertEqual(semantic.jaccard_words("the of", "a an"), 0.0)                                       # no words at all: no similarity
        self.assertEqual(semantic.explanation_of({"raw_output": "It is a drug.\nAnswer: B"}), "It is a drug.")
        self.assertEqual(semantic.explanation_of(None), "")

    def test_quantiles_and_the_mode_follow_the_stated_rules(self):
        self.assertEqual((semantic.quantile([1, 2, 3, 4], 0.25), semantic.quantile([1, 2, 3, 4], 0.5), semantic.quantile([], 0.5)), (1.75, 2.5, None))
        self.assertAlmostEqual(semantic.mode_of([0.01, 0.02, 0.04, 0.07, 0.26], 0.05), 0.025)            # three values in the first bin
        self.assertAlmostEqual(semantic.mode_of([0.01, 0.07], 0.05), 0.025)                                # a tie goes to the lowest bin
        self.assertEqual((semantic.mode_of([0, 1, 1], 1.0), semantic.mode_of([0, 0, 1], 1.0), semantic.mode_of([], 0.05)), (1.0, 0.0, None))

    def test_the_statistics_of_a_list_are_the_textbook_ones_and_a_missing_value_is_left_out(self):
        got = semantic.describe([1, 2, 3, 4, 5, None], 1.0)
        self.assertEqual((got["n"], got["mean"], got["median"], got["q1"], got["q3"], got["iqr"], got["min"], got["max"]), (5, 3.0, 3.0, 2.0, 4.0, 2.0, 1, 5))
        self.assertAlmostEqual(got["sd"], 2.5 ** 0.5)
        self.assertTrue(got["ci_low"] <= 3.0 <= got["ci_high"])
        self.assertEqual(semantic.describe([1, 2, 3, 4, 5], 1.0), {**got})                                 # the same list without the empty value gives the same numbers
        self.assertEqual(semantic.describe([2.0], 1.0)["sd"], None)
        self.assertEqual(semantic.describe([None], 0.05)["n"], 0)
        self.assertIsNone(semantic.describe([], 0.05)["mean"])

    def test_the_paired_test_uses_only_the_questions_with_both_values_and_gives_the_direction(self):
        n, diff, p, r = semantic.paired_test({"a": 2, "b": 3, "c": 5, "d": None}, {"a": 1, "b": 1, "c": 4, "d": 1, "e": 9})
        self.assertEqual(n, 3)
        self.assertAlmostEqual(diff, 4 / 3)
        self.assertEqual(r, 1.0)                                                                           # higher on every pair
        self.assertIsNotNone(p)
        self.assertEqual(semantic.paired_test({"a": 1, "b": 2}, {"a": 1, "b": 2})[2:], (None, None))          # no pair differs: no p
        self.assertEqual(semantic.paired_test({"a": None}, {"a": 1}), (0, None, None, None))
        self.assertEqual(semantic.paired_test({"a": 1, "b": 1, "c": 1}, {"a": 2, "b": 2, "c": 2})[3], -1.0)

    def fixtures(self):
        questions = [{"id": "q1", "question": "Which drug?", "options": {"A": "aspirin", "B": "insulin"}, "answer": "A"}]
        systems = {"No retrieval": {"q1": {"pred": "B", "raw_output": "so\nAnswer: B", "tokens_in": 10, "tokens_out": 5, "seconds": 1.5}},
                   "RAG": {"q1": {"pred": "A", "raw_output": "aspirin is first\nAnswer: A", "context_ids": ["p1"], "tokens_in": 30, "tokens_out": 8}},
                   "Lost": {"q1": {"pred": None, "raw_output": "no answer here", "context_ids": []}}}
        passages = {"p1": "aspirin dosing"}
        vectors = {"Which drug?": (1.0, 0.0), "aspirin": (1.0, 0.0), "insulin": (0.0, 1.0), "so": (0.0, 1.0), "aspirin is first": (1.0, 0.0), "aspirin dosing": (1.0, 0.0),
                   "no answer here": (0.6, 0.8)}
        return questions, systems, passages, vectors

    def test_the_figures_of_one_question_by_hand_with_missing_values_left_empty(self):
        questions, systems, passages, vectors = self.fixtures()
        rows = {r["system"]: r for r in semantic.question_rows(questions, systems, "No retrieval", passages, vectors)}
        rag, none, lost = rows["RAG"], rows["No retrieval"], rows["Lost"]
        self.assertEqual((rag["correct"], rag["ans_cos"], rag["ans_jac"], rag["expl_correct_cos"], rag["expl_chosen_cos"], rag["expl_selects_correct"]), (1, 1.0, 1.0, 1.0, 1.0, 1))
        self.assertEqual((rag["passages"], rag["ctx_q_cos_mean"], rag["ctx_q_cos_max"], rag["ground_cos_mean"], rag["ground_jac_mean"]), (1, 1.0, 1.0, 1.0, 1 / 3))   # explanation {aspirin, first} against {aspirin, dosing}: 1 of 3
        self.assertEqual((rag["closed_cos"], rag["same_letter"], rag["fixed"], rag["broken"]), (0.0, 0, 1, 0))                            # the two explanations point to different options
        self.assertEqual((none["correct"], none["ans_cos"], none["ans_jac"], none["expl_selects_correct"]), (0, 0.0, 0.0, 0))
        self.assertTrue(all(none[c] is None for c in ("passages", "ctx_q_cos_mean", "ground_cos_mean", "closed_cos", "same_letter", "fixed", "broken")))   # no passages, no comparison with itself: empty, never 0
        self.assertEqual((lost["valid"], lost["ans_cos"], lost["ans_jac"], lost["ans_jw"], lost["expl_chosen_cos"], lost["passages"]), (0, 0.0, 0.0, 0.0, None, None))
        self.assertAlmostEqual(lost["expl_correct_cos"], 0.6)                                                                              # cosine of (0.6, 0.8) with the right option (1, 0)
        lexical = {r["system"]: r for r in semantic.question_rows(questions, systems, "No retrieval", passages, None)}
        self.assertTrue(all(lexical["RAG"][c] is None for c in ("ans_cos", "expl_correct_cos", "ctx_q_cos_mean", "ground_cos_mean", "closed_cos")))
        self.assertEqual(lexical["RAG"]["ground_jac_mean"], 1 / 3)                                                                            # the word measures do not need the encoder

    def test_an_answer_is_fixed_only_when_retrieval_made_it_right_and_broken_only_when_retrieval_made_it_wrong(self):
        questions = [{"id": f"q{i}", "question": "Which?", "options": {"A": "aspirin", "B": "insulin"}, "answer": "A"} for i in range(4)]
        reply = lambda letter: {"pred": letter, "raw_output": f"text\nAnswer: {letter}"}      # noqa: E731
        systems = {"closed": {"q0": reply("A"), "q1": reply("A"), "q2": reply("B"), "q3": reply("B")},
                   "rag": {"q0": reply("A"), "q1": reply("B"), "q2": reply("A"), "q3": reply("B")}}
        rows = [r for r in semantic.question_rows(questions, systems, "closed", {}, None) if r["system"] == "rag"]
        self.assertEqual([(r["fixed"], r["broken"], r["same_letter"]) for r in rows], [(0, 0, 1), (0, 1, 0), (1, 0, 0), (0, 0, 1)])       # right both times, broken, fixed, wrong both times

    def test_the_tables_show_median_and_mean_a_share_for_the_flags_and_the_paired_tests(self):
        questions, systems, passages, vectors = self.fixtures()
        rows = semantic.question_rows(questions, systems, "No retrieval", passages, vectors)
        text, long_rows = semantic.build_tables(rows, ["No retrieval", "RAG"], "No retrieval", "RAG")
        for title in ("Table A. Answer quality", "Table B. Context quality", "Table C. Consistency"):
            self.assertIn(title, text)
        self.assertIn("| Accuracy | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] |", text)
        self.assertIn("| Answer vs right option, cosine (the supervisor's definition) | 0.000 / 0.000 | 1.000 / 1.000 |", text)
        self.assertIn("| Passages per question | - | 1.000 / 1.000 |", text)                       # no retrieval: a dash, not a zero
        self.assertIn("(cell: median / mean)", text)
        self.assertEqual(len([r for r in long_rows if r[1] == "Accuracy"]), 2)
        self.assertEqual(semantic.accuracy_line(rows, ["No retrieval", "RAG"], "No retrieval"),
                         "No retrieval: 0.0% [0.0, 79.3]\nRAG: 100.0% [20.7, 100.0], McNemar p 1.0000 against No retrieval (gained 1, lost 0)")

    def test_a_cell_shows_tokens_as_whole_numbers_seconds_with_one_decimal_and_similarities_with_three(self):
        self.assertEqual([semantic.number(x) for x in (5907.5, 5918.168, 100.0, 99.96, 10.865, 9.99, 0.6712, 0.0, -0.0123)], ["5,908", "5,918", "100", "100.0", "10.9", "9.990", "0.671", "0.000", "-0.012"])
        stats = semantic.describe([5800, 6000, 6100], 100.0)
        self.assertEqual(semantic.cell(stats), "6,000 / 5,967")

    def test_the_files_hold_every_question_of_every_system_with_empty_cells_and_unix_line_ends(self):
        questions, systems, passages, vectors = self.fixtures()
        rows = semantic.question_rows(questions, systems, "No retrieval", passages, vectors)
        with tempfile.TemporaryDirectory() as d:
            paths = semantic.write_outputs(os.path.join(d, "out"), "base", rows, semantic.build_tables(rows, ["No retrieval", "RAG"], "No retrieval", "RAG")[1], "# tables")
            with open(paths[0], "rb") as f:
                raw = f.read()
            self.assertNotIn(b"\r", raw)
            lines = raw.decode("utf-8").split("\n")
            self.assertEqual(lines[0].split(",")[:3], ["system", "question_id", "correct"])
            self.assertEqual(len([line for line in lines[1:] if line]), 3)
            first = dict(zip(lines[0].split(","), lines[1].split(",")))
            self.assertEqual((first["system"], first["passages"], first["closed_cos"], first["correct"]), ("No retrieval", "", "", "0"))    # empty, not 0
            self.assertTrue(Path(paths[1]).read_text(encoding="utf-8").startswith("table,measure,system,n,mean,median,mode,sd,q1,q3,iqr,min,max,ci_low,ci_high"))
            self.assertEqual(Path(paths[2]).read_text(encoding="utf-8"), "# tables")

    @NEEDS_NUMPY
    def test_the_embeddings_are_kept_on_disk_so_that_a_stopped_run_asks_the_encoder_only_for_what_is_missing(self):
        asked = []

        def fake_loader():
            def encode(texts):
                asked.append(list(texts))
                return [(3.0, 4.0) if t == "a" else (0.0, 2.0) for t in texts]
            return encode
        with tempfile.TemporaryDirectory() as d, mock.patch.object(evaluate, "load_text_encoder", fake_loader):
            first = semantic.Embedder(d, batch_size=1).vectors(["a", "b", "a"])
            self.assertEqual(asked, [["a"], ["b"]])                                                    # one text once, in batches of one
            self.assertAlmostEqual(float(first["a"][0]), 0.6, places=3)                               # scaled to length 1
            self.assertAlmostEqual(float(first["b"][1]), 1.0, places=3)
            again = semantic.Embedder(d).vectors(["a", "b", "c"])
            self.assertEqual(asked[2:], [["c"]])                                                       # only the new text is encoded
            self.assertEqual(sorted(again), ["a", "b", "c"])
            self.assertEqual(semantic.Embedder(d, lexical=True).cache, {})                              # the lexical report reads nothing

    def make_tree(self, d, stopped=False):
        questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Which drug for case {i}?", "options": {"A": "aspirin", "B": "insulin"}, "answer": "A" if i % 2 == 0 else "B"}
                     for i in range(6)]
        qpath = write_questions(os.path.join(d, "data"), "medqa", questions, "validation")
        for system, name, wrong_every in (("no_retrieval", "llama", 3), ("standard", "llama_standard_k1", 4), ("baseline", "llama_rag2_k32", 5), ("proposed", "llama_hybrid_k32", 6), ("proposed", "llama_merge_k32", 2)):
            folder = os.path.join(d, "results", system, "medqa", "validation", name)
            os.makedirs(folder)
            write_json(os.path.join(folder, "run.json"), {"settings": {"system": system, "dataset": "medqa", "split": "validation", "questions_sha256": text_sha256(qpath), "model": "m"},
                                                          "status": "stopped" if stopped and name.endswith("merge_k32") else "complete", "answered": 6, "of": 6})
            records = []
            for i, q in enumerate(questions):
                letter = ("B" if q["answer"] == "A" else "A") if i % wrong_every == 0 else q["answer"]
                records.append({"id": q["id"], "pred": letter, "raw_output": f"Reasoning about {q['options'][letter]} in case {i}.\nAnswer: {letter}", "tokens_in": 100 + i, "tokens_out": 20, "seconds": 1.0})
            write_jsonl(os.path.join(folder, "predictions.jsonl"), records)

    def test_the_command_writes_the_tables_and_the_rows_for_the_five_systems_and_refuses_a_missing_or_unfinished_run(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_tree(d)
            args = ["--model", "llama", "--lexical-only", "--skip-passages", "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results"), "--out", os.path.join(d, "out")]
            text = io.StringIO()
            with contextlib.redirect_stdout(text):
                semantic.metrics_report_main(args)
            out = text.getvalue()
            self.assertIn("# llama: medqa validation, 6 questions", out)
            self.assertIn("Merge (k = 32): 50.0%", out)
            self.assertIn("Table A. Answer quality", out)
            self.assertTrue(os.path.isfile(os.path.join(d, "out", "medqa_validation_llama_lexical_per_question.csv")))
            rows = Path(d, "out", "medqa_validation_llama_lexical_per_question.csv").read_text(encoding="utf-8").strip().split("\n")
            self.assertEqual(len(rows), 1 + 5 * 6)                                                      # a header and 6 questions for each of the 5 systems
        with tempfile.TemporaryDirectory() as d:
            self.make_tree(d, stopped=True)
            with self.assertRaises(SystemExit) as caught:
                semantic.metrics_report_main(["--model", "llama", "--lexical-only", "--skip-passages", "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results"),
                                              "--out", os.path.join(d, "out")])
            self.assertIn("stopped", str(caught.exception))
            shutil.rmtree(os.path.join(d, "results", "standard"))
            with self.assertRaises(SystemExit) as caught:
                semantic.metrics_report_main(["--model", "llama", "--lexical-only", "--skip-passages", "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results"),
                                              "--out", os.path.join(d, "out")])
            self.assertIn("is not there", str(caught.exception))


class ShowAnswerTests(RunFixtures, unittest.TestCase):
    """src/evaluation/show.py: one question shown with the answers and passages of two runs."""
    OPTIONS = {"q1": ("Aspirin", "Warfarin", "Heparin", "Statin"), "q2": ("Aspirin", "Warfarin", "Heparin", "Statin")}
    ANSWERS = {"q1": "B", "q2": "A"}
    PASSAGES = {"c1": "Warfarin is for valves and aspirin for pain.", "c2": "Nothing useful here.", "c3": "Statin lowers cholesterol. " + "word " * 80}

    def show(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(show, "load_passages", side_effect=lambda data, ids: {i: self.PASSAGES[i] for i in ids}), mock.patch("sys.stdout", out):
            show.show_answer_main([*args, "--data", os.path.join(d, "data")])
        return out.getvalue().splitlines()

    def test_the_question_the_answers_the_end_of_the_explanation_and_the_marked_passages_are_shown(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "A", "q2": "A"})
            rag = self.make_run(d, "rag", "baseline", {"q1": "B", "q2": "C"}, {"q1": ["c1", "c2", "c3"], "q2": ["c2"]}, retrieval={"method": "medcpt", "k": 3})
            lines = self.show("--run", none, "--run", rag, "--id", "q1", "--passages", "2", "--words", "5", "--tail", "8", d=d)
            text = "\n".join(lines)
            self.assertIn("q1 | right answer: B", text)
            self.assertIn("Options: A. Aspirin | B. Warfarin | C. Heparin | D. Statin", text)
            self.assertIn("no_retrieval/second/validation/nr: answered A (wrong)", text)
            self.assertIn("baseline/second/validation/rag: answered B (right)", text)
            self.assertIn("[1] c1 | names option(s): AB | Warfarin is for valves and ...", text)           # cut to five words, names Aspirin and Warfarin
            self.assertIn("[2] c2 | names option(s): - | Nothing useful here.", text)
            self.assertNotIn("[3]", text)                                                                   # only two passages asked for
            self.assertNotIn("q2 | right answer", text)
            self.assertIn("the end of its reply: ...nswer: B", text)                                         # the last 8 characters of the saved reply "so\\nAnswer: B"
            long = {"id": "q3", "question": "Which?", "options": {"A": "a very long option text here", "B": "b", "C": "c", "D": "d"}, "answer": "A"}
            self.assertEqual((show.option_marks(long, "b c d"), show.option_marks(self.question("q1"), "Nothing")), ("n/a", "-"))       # long options: the test says nothing
            with self.assertRaises(SystemExit) as caught:
                self.show("--run", rag, "--id", "q9", d=d)
            self.assertIn("not a question of these runs: q9", str(caught.exception))


class EvaluateTests(unittest.TestCase):
    def test_wilson_mcnemar_and_holm_give_the_textbook_values(self):
        self.assertEqual([round(x, 4) for x in metrics.wilson(50, 100)], [0.4038, 0.5962])                    # the textbook values
        self.assertEqual(metrics.wilson(50, 100), [0.403832, 0.596168])                                       # kept to 6 decimals: rounded twice, 141 of 201 would read 70.2% instead of 70.1%
        self.assertEqual([round(x, 4) for x in metrics.wilson(0, 10)], [0.0, 0.2775])
        self.assertAlmostEqual(metrics.mcnemar_exact(10, 2), 2 * 79 / 4096)
        self.assertEqual(metrics.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(metrics.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_the_interval_of_a_paired_difference_follows_a_resampling_of_the_questions_and_shrinks_when_the_runs_agree(self):
        import random
        both, only_a, only_b, neither = 40, 10, 5, 45
        low, high = metrics.newcombe_paired(both, only_a, only_b, neither)
        self.assertTrue(low < 0.05 < high)                                                                   # the difference is 0.50 - 0.45
        values, rng, means = [1] * only_a + [-1] * only_b + [0] * (both + neither), random.Random(3), []
        for _ in range(4000):
            means.append(sum(rng.choices(values, k=100)) / 100)
        means.sort()
        self.assertAlmostEqual(low, means[100], delta=0.02)                                                 # the questions drawn again, 2.5% and 97.5%
        self.assertAlmostEqual(high, means[3899], delta=0.02)
        swapped = metrics.newcombe_paired(both, only_b, only_a, neither)
        self.assertEqual(swapped, [-high, -low])                                                             # B minus A is the mirror image
        loose = metrics.newcombe_paired(25, 25, 20, 30)                                                      # the same two accuracies (0.50, 0.45), the runs agree less
        self.assertLess(high - low, loose[1] - loose[0])
        zero = metrics.newcombe_paired(30, 0, 0, 70)                                                         # no question separates the runs
        self.assertEqual(zero[0], -zero[1])
        self.assertEqual(metrics.newcombe_paired(0, 0, 0, 0), [None, None])
        self.assertTrue(metrics.newcombe_paired(10, 0, 0, 0)[1] >= 0.0 >= metrics.newcombe_paired(10, 0, 0, 0)[0])   # an empty margin does not break it

    def test_the_report_gives_the_median_tokens_and_seconds_of_one_question_and_none_when_a_run_did_not_save_them(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": "A"} for i in range(4)]
        preds = {f"q{i}": {"pred": "A", "tokens_in": t_in, "tokens_out": t_out, "seconds": sec}
                 for i, (t_in, t_out, sec) in enumerate([(100, 10, 1.0), (300, 30, 9.0), (200, 20, 2.0), (1000, 100, 3.0)])}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["median_tokens"], r["median_seconds"]), ((220 + 330) / 2, 2.5))        # the question's input and output together; 4 questions: the middle two
        bare = evaluate.report(qs, {"q0": {"pred": "A"}})
        self.assertEqual((bare["median_tokens"], bare["median_seconds"]), (None, None))

    def test_the_report_counts_invalid_and_missing_answers_as_wrong(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": "A"} for i in range(4)]
        preds = {"q0": {"pred": "A"}, "q1": {"pred": "B"}, "q2": {"pred": None, "finish_reason": "refused by host: x"}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["correct"], r["accuracy"], r["invalid_answers"], r["refusals"], r["readable_answers"]), (1, 0.25, 2, 1, 2))

    def test_the_report_counts_answers_cut_off_at_the_token_limit_and_gives_the_level_of_always_guessing_the_commonest_letter(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": a} for i, a in enumerate("AAAB")]
        preds = {"q0": {"pred": "A", "finish_reason": "stop"}, "q1": {"pred": None, "finish_reason": "length"},
                 "q2": {"pred": None, "finish_reason": "length"}, "q3": {"pred": "B", "finish_reason": "stop"}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["truncated"], r["majority_letter_accuracy"], r["accuracy"]), (2, 0.75, 0.5))


    def test_the_report_gives_the_passages_each_rag_answer_was_given_and_nothing_for_a_closed_book_run(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": "A"} for i in range(4)]
        preds = {"q0": {"pred": "A", "context_ids": ["a", "b", "c"]}, "q1": {"pred": "A", "context_ids": []}, "q2": {"pred": "B", "context_ids": ["a"]},
                 "q3": {"pred": "A", "context_ids": ["a", "b"]}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["passages_per_question"], r["questions_without_passages"]), (1.5, 1))
        closed = evaluate.report(qs, {"q0": {"pred": "A"}})
        self.assertEqual((closed["passages_per_question"], closed["questions_without_passages"]), (None, None))


class SupervisorMetricTests(unittest.TestCase):
    """The measures added for the supervisor's evaluation (Aziz et al. 2026, Table 6) and the ranking measures, against values worked by hand."""

    def test_jaro_winkler_gives_the_textbook_values_and_jaccard_counts_shared_words(self):
        self.assertEqual([round(metrics.jaro_winkler(a, b), 4) for a, b in (("MARTHA", "MARHTA"), ("DWAYNE", "DUANE"), ("DIXON", "DICKSONX"))],
                         [0.9611, 0.84, 0.8133])                                       # Winkler's examples
        self.assertEqual((metrics.jaro_winkler("abc", "abc"), metrics.jaro_winkler("abc", "xyz"), metrics.jaro_winkler("", "a")), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(metrics.jaccard_tokens("Acute heart failure", "chronic HEART failure"), 2 / 4)
        self.assertEqual((metrics.jaccard_tokens("", ""), metrics.cosine([1, 0], [0, 1]), metrics.cosine([0, 0], [1, 1])), (1.0, 0.0, 0.0))
        self.assertAlmostEqual(metrics.cosine([2, 2], [1, 1]), 1.0)

    def test_the_wilcoxon_test_ranks_the_differences_and_is_exact_without_ties(self):
        first, second = [125, 115, 130, 140, 140, 115, 140, 125, 140, 135], [110, 122, 125, 120, 140, 124, 123, 137, 135, 145]
        plus, minus, n, p = metrics.wilcoxon_signed_rank(first, second)
        self.assertEqual((plus, minus, n), (27.0, 18.0, 9))                            # one zero left out; the two differences of 5 share rank 1.5
        self.assertGreater(p, 0.5)
        self.assertEqual(metrics.wilcoxon_signed_rank(list(range(1, 11)), [0] * 10)[3], 2 / 2 ** 10)      # all ten up: exact p = 2 / 2^10
        self.assertEqual(metrics.wilcoxon_signed_rank([1, 2], [1, 2]), (0.0, 0.0, 0, 1.0))

    def test_the_ranking_measures_of_one_list(self):
        figures = metrics.ranking_figures([False, True, False, True])
        self.assertEqual({k: figures[k] for k in ("hit@1", "hit@3", "reciprocal_rank", "average_precision")},
                         {"hit@1": 0.0, "hit@3": 1.0, "reciprocal_rank": 0.5, "average_precision": (1 / 2 + 2 / 4) / 2})
        self.assertAlmostEqual(figures["ndcg"], (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3)))
        self.assertEqual(metrics.ranking_figures([False, False])["ndcg"], 0.0)

    def test_the_report_gives_the_accuracy_by_exam_step_the_mean_tokens_and_the_answer_similarity(self):
        questions = [{"id": f"q{i}", "options": {"A": "Aspirin", "B": "Warfarin", "C": "Heparin"}, "answer": "A",
                      "meta_info": "step1" if i < 2 else "step2&3"} for i in range(4)]
        predictions = {"q0": {"pred": "A", "tokens_in": 100, "tokens_out": 20}, "q1": {"pred": "B", "tokens_in": 300, "tokens_out": 20},
                       "q2": {"pred": "A", "tokens_in": 100, "tokens_out": 20}, "q3": {"pred": None, "tokens_in": 100, "tokens_out": 20}}
        r = evaluate.report(questions, predictions)
        self.assertEqual({step: (v["questions"], v["correct"]) for step, v in r["by_exam_step"].items()}, {"step1": (2, 1), "step2&3": (2, 1)})
        self.assertEqual(r["mean_tokens"], 170.0)
        jaccard = r["answer_similarity"]["jaccard_tokens"]
        self.assertEqual((jaccard["accuracy_by_selection"], jaccard["mean"], jaccard["median"]), (0.5, 0.5, 0.5))   # right 1, 0, 1, 0 (unreadable)
        jw = r["answer_similarity"]["jaro_winkler"]
        self.assertAlmostEqual(jw["mean"], (2 + metrics.jaro_winkler("Warfarin", "Aspirin")) / 4, places=6)
        self.assertEqual(jw["accuracy_by_selection"], r["accuracy"])                  # the chosen option's text is the most similar to itself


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
            self.assertEqual(row["difference_ci95"], metrics.newcombe_paired(1, 2, 0, 1))                         # 1 right in both, 2 only in A, 1 in neither
            two = evaluate.compare_pairs([(runs["a"], runs["b"]), (runs["b"], runs["a"])], d)
            self.assertEqual([(r["p_mcnemar"], r["p_holm"]) for r in two], [(0.5, 1.0), (0.5, 1.0)])      # Holm over both pairs
            low, high = two[0]["difference_ci95"]
            self.assertEqual(two[1]["difference_ci95"], [-high, -low])                                      # the mirror pair gets the mirror interval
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

    @staticmethod
    def make_run(d, name, answers, status="complete", sha=None, duplicate=False):
        """A run folder of the no_retrieval system on four MedQA questions q0 to q3 (the answer of each is A); `answers` is {id: letter}."""
        qpath = os.path.join(d, "processed", "evaluation", "medqa", "test.jsonl")
        folder = os.path.join(d, name)
        os.makedirs(folder)
        write_json(os.path.join(folder, "run.json"), {"settings": {"system": "no_retrieval", "dataset": "medqa", "split": "test",
                                                                   "questions_sha256": sha or text_sha256(qpath), "model": "m"}, "status": status})
        rows = [{"id": i, "pred": a} for i, a in answers.items()]
        write_jsonl(os.path.join(folder, "predictions.jsonl"), rows + (rows[:1] if duplicate else []))
        return folder

    def questions(self, d):
        write_questions(d, "medqa", [{"id": f"q{i}", "dataset": "medqa", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(4)])

    def test_the_evaluate_command_writes_the_report_and_marks_a_partial_run_as_a_check_not_a_result(self):
        with tempfile.TemporaryDirectory() as d:
            self.questions(d)
            done = self.make_run(d, "done", {"q0": "A", "q1": "A", "q2": "A", "q3": "B"})
            stopped = self.make_run(d, "stopped", {"q0": "A", "q1": "B"}, status="stopped")
            self.assertEqual(evaluate.evaluate_main([done, "--data", d]), 0)
            report = read_json(os.path.join(done, "report.json"))
            self.assertEqual((report["accuracy"], report["correct"], report["partial_run"]), (0.75, 3, False))
            with self.assertRaises(SystemExit):
                evaluate.evaluate_main([stopped, "--data", d])                                             # an unfinished run is refused ...
            self.assertFalse(os.path.exists(os.path.join(stopped, "report.json")))
            self.assertEqual(evaluate.evaluate_main([stopped, "--data", d, "--allow-incomplete"]), 0)        # ... unless it is a format check
            partial = read_json(os.path.join(stopped, "report.json"))
            self.assertEqual((partial["partial_run"], partial["questions"], partial["correct"]), (True, 2, 1))

    def test_a_run_with_an_answer_twice_or_for_an_unknown_question_and_runs_on_other_questions_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            self.questions(d)
            twice = self.make_run(d, "twice", {"q0": "A"}, duplicate=True)
            unknown = self.make_run(d, "unknown", {"q0": "A", "q9": "A"})
            good = self.make_run(d, "good", {"q0": "A", "q1": "A", "q2": "A", "q3": "A"})
            other = self.make_run(d, "other", {"q0": "A", "q1": "A", "q2": "A", "q3": "A"}, sha="0" * 64)
            for folder, word in ((twice, "answered twice"), (unknown, "belong to no question")):
                with self.assertRaises(SystemExit) as caught:
                    evaluate.evaluate_folder(folder, d, allow_incomplete=True)
                self.assertIn(word, str(caught.exception))
            with self.assertRaises(SystemExit) as caught:
                evaluate.compare_pairs([(good, other)], d)
            self.assertIn("same questions", str(caught.exception))

    def test_a_format_check_comparison_uses_the_questions_both_runs_answered_and_stops_when_there_are_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.questions(d)
            a = self.make_run(d, "a", {"q0": "A", "q1": "B", "q2": "A"}, status="stopped")
            b = self.make_run(d, "b", {"q1": "A", "q2": "A", "q3": "A"}, status="stopped")
            c = self.make_run(d, "c", {"q3": "A"}, status="stopped")
            [row] = evaluate.compare_pairs([(a, b)], d, allow_incomplete=True)
            self.assertEqual((row["questions"], row["partial"], row["only_a_right"], row["only_b_right"]), (2, True, 0, 1))      # q1 and q2 are in both
            with self.assertRaises(SystemExit) as caught:
                evaluate.compare_pairs([(a, c)], d, allow_incomplete=True)
            self.assertIn("no answered question in common", str(caught.exception))

    def test_compare_keeps_one_family_per_name_in_one_file_and_holm_counts_only_the_pairs_of_that_family(self):
        with tempfile.TemporaryDirectory() as d:
            qs = [{"id": f"q{i}", "dataset": "medqa", "question": "Q", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(4)]
            qpath = write_questions(d, "medqa", qs)
            settings = {"system": "no_retrieval", "dataset": "medqa", "split": "test", "questions_sha256": text_sha256(qpath), "model": "m"}
            runs = {}
            for name, preds in (("a", ["A", "A", "A", "B"]), ("b", ["B", "B", "A", "B"])):
                folder = os.path.join(d, name)
                os.makedirs(folder)
                write_json(os.path.join(folder, "run.json"), {"settings": settings, "status": "complete"})
                write_jsonl(os.path.join(folder, "predictions.jsonl"), [{"id": f"q{i}", "pred": p} for i, p in enumerate(preds)])
                runs[name] = folder
            out = os.path.join(d, "comparisons.json")
            def compare(family, *pairs):
                args = [x for pair in pairs for x in ("--pair", runs[pair[0]], runs[pair[1]])]
                evaluate.compare_main([*args, "--family", family, "--out", out, "--data", d])
            compare("one", ("a", "b"))
            compare("two", ("a", "b"), ("b", "a"))
            saved = read_json(out)
            self.assertEqual(sorted(saved["families"]), ["one", "two"])
            self.assertEqual([r["p_holm"] for r in saved["families"]["one"]["pairs"]], [0.5])                       # Holm over the one pair of "one"
            self.assertEqual([r["p_holm"] for r in saved["families"]["two"]["pairs"]], [1.0, 1.0])                  # and over the two pairs of "two"
            compare("one", ("b", "a"))                                                                              # a family given again is replaced, the others stay
            again = read_json(out)
            self.assertEqual(sorted(again["families"]), ["one", "two"])
            self.assertEqual([(r["a"], r["b"]) for r in again["families"]["one"]["pairs"]], [(runs["b"].replace("\\", "/"), runs["a"].replace("\\", "/"))])      # saved with /, whatever the system
            odd = os.path.join(d, ".", "a")                                                                          # another spelling of the same folder
            evaluate.compare_main(["--pair", odd, runs["b"], "--family", "three", "--out", out, "--data", d])
            self.assertEqual(read_json(out)["families"]["three"]["pairs"][0]["a"], runs["a"].replace("\\", "/"))
            self.assertEqual(again["families"]["two"], saved["families"]["two"])
            write_json(os.path.join(d, "old.json"), {"pairs": []})                                                  # the old format (one list of pairs) is refused
            with self.assertRaises(SystemExit):
                evaluate.compare_main(["--pair", runs["a"], runs["b"], "--family", "one", "--out", os.path.join(d, "old.json"), "--data", d])
            with self.assertRaises(SystemExit):                                                                     # a family name is required
                evaluate.compare_main(["--pair", runs["a"], runs["b"], "--out", out, "--data", d])
