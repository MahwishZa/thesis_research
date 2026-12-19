"""Tests of src/runner.py, src/pipelines/, src/models/model.py, src/utils.py, src/main.py and src/evaluation/: the run loop and the system commands, the OpenRouter client, the shared helpers, accuracy, comparisons, Hit@k and duplicates. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
import contextlib
import http.client
import io
import json
import logging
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
from src.evaluation import cluster_quality, clusters, evaluate, expansion, funnel, metrics, routing, scaling, selection, selective, show
from src.models import model
from src.models import model as models
from src.pipelines import no_retrieval, standard
from src.data.preprocessing import load_questions
from src.retrieval import corpus, retriever
from src.utils import (
    read_json,
    read_jsonl,
    text_sha256,
    write_json,
    write_jsonl,
    write_text,
)
from tests.offline import (
    MODEL,
    NEEDS_NUMPY,
    QUESTIONS,
    SEARCH_CHUNKS,
    SEARCH_CORPUS,
    SEARCH_QUERIES,
    FakeClient,
    FakeQueryEncoder,
    Library,
    build_fake_index,
    expected_hits,
    logs_of,
    search,
    write_corpus,
    write_questions,
    write_replies,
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


class ClusterCheckTests(RunFixtures, unittest.TestCase):
    """The option-anchored clusters (src/evaluation/clusters.py), by hand on a keyword encoder: a text's vector has a 1 for each of the four drug names it
    contains and a tiny constant, so a passage naming one drug is closest to that drug's centre and a passage naming none is equally close to all."""
    OPTIONS = {f"q{i}": ("Aspirin", "Warfarin", "Heparin", "Statin") for i in range(1, 7)}
    ANSWERS = {"q1": "A", "q2": "B", "q3": "C", "q4": "D", "q5": "A", "q6": "B"}
    PASSAGES = {"p1": "Aspirin is the first line.", "p2": "Warfarin is for valves.", "p3": "Nothing useful here.", "p4": "Heparin is given in the acute phase.",
                "p5": "Statin lowers cholesterol."}
    WORDS = ("aspirin", "warfarin", "heparin", "statin")

    def encode(self, batch):
        return [[1.0 if word in text.lower() else 0.0 for word in self.WORDS] + [0.001] for text in batch]

    def test_a_vector_is_scaled_to_length_one_and_an_anchor_is_the_option_or_the_question_and_the_option(self):
        self.assertEqual([round(x, 6) for x in clusters.unit([3, 4])], [0.6, 0.8])
        self.assertEqual(list(clusters.unit([0, 0])), [0.0, 0.0])
        q = self.question("q1")
        self.assertEqual((clusters.anchor_text(q, "B", "option"), clusters.anchor_text(q, "B", "question+option")), ("Warfarin", "Which drug should be given? Warfarin"))

    def test_a_passage_votes_for_its_closest_option_unless_two_are_equally_close_and_soft_votes_are_shares(self):
        self.assertEqual((clusters.hard_vote([0.9, 0.5, 0.1]), clusters.hard_vote([0.5, 0.5, 0.1])), (0, None))
        self.assertAlmostEqual(clusters.soft_vote([0.05, 0.0], 0.05)[0], math.e / (math.e + 1))          # e^1 / (e^1 + e^0)
        self.assertEqual(clusters.soft_vote([0.3, 0.3, 0.3]), [1 / 3] * 3)
        rows = [[0.9, 0.1], [0.2, 0.8], [0.5, 0.5]]
        self.assertEqual((clusters.question_votes(rows, "hard"), clusters.question_votes([], "hard")), ([1, 1], None))     # the third passage abstains
        self.assertAlmostEqual(sum(clusters.question_votes(rows, "soft")), 3.0)                         # every passage gives out one vote in all

    def test_the_credit_is_the_expected_accuracy_of_a_random_tie_break(self):
        self.assertEqual([clusters.vote_credit(v, g) for v, g in (([3, 1, 0], 0), ([3, 1, 0], 1), ([2, 2, 0], 1), ([2, 2, 0], 2), ([0, 0, 0, 0], 3))],
                         [1.0, 0.0, 0.5, 0.0, 0.25])

    def test_the_more_voted_answer_replaces_the_run_only_when_the_two_differ_and_it_has_strictly_more_votes(self):
        letters, votes = ["A", "B", "C"], [1.0, 1.0, 2.0]
        self.assertEqual([clusters.verified_letter(votes, letters, run, closed) for run, closed in (("A", "C"), ("C", "A"), ("A", "B"), ("A", "A"), (None, "C"), ("A", "Z"))],
                         ["C", "C", "A", "A", None, "A"])                                               # a tie, the same answer, no answer or a letter that is no option: the run's answer stays

    def test_purity_counts_the_passages_naming_exactly_one_option_that_go_to_that_option(self):
        q = {"options": {"A": "Aspirin", "B": "Warfarin"}}
        texts, rows = ["Aspirin works", "Warfarin works", "Aspirin and warfarin", "Nothing"], [[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.9, 0.1]]
        self.assertEqual(clusters.purity_counts(q, texts, rows), (1, 2))              # the third names two options, the fourth none; the second names B but goes to A

    def check(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(clusters, "load_passages", return_value=self.PASSAGES), mock.patch.object(clusters, "load_text_encoder", return_value=self.encode), \
                mock.patch("sys.stdout", out):
            clusters.cluster_check_main([*args, "--batch-size", "3", "--data", os.path.join(d, "data")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def test_the_command_gives_purity_vote_accuracy_the_sides_of_the_disagreements_and_the_accuracy_after_the_vote_rule(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "B", "q2": "A", "q3": "C", "q4": "D", "q5": "C", "q6": "B"})         # right: q3, q4, q6
            rag = self.make_run(d, "rag", "proposed", {"q1": "A", "q2": "B", "q3": "A", "q4": "A", "q5": "A", "q6": "A"},             # right: q1, q2, q5
                                {"q1": ["p1"], "q2": ["p2"], "q3": ["p4"], "q4": ["p3"], "q5": ["p2", "p5"], "q6": ["p1"]})
            lines = self.check("--run", rag, "--against", none, d=d)
        name = "proposed/second/validation/rag"
        rows = [line for line in lines if line.startswith(name)]
        votes, sides, accuracy = rows[:4], rows[4:8], rows[8:]
        for style, line_hard, line_soft in (("option", votes[0], votes[1]), ("question+option", votes[2], votes[3])):
            # q1, q2, q3 are voted right (1 each), q4 has no signal (1/4), q5 ties between two wrong options (0), q6 is voted wrong (0): 3.25 of 6
            self.assertTrue(line_hard.startswith(f"{name} {style} hard 6 100.0% 25.0% 54.2% ["), line_hard)       # purity: 6 of 6 passages naming one option, chance 1 in 4
            self.assertTrue(line_soft.startswith(f"{name} {style} soft 6 - - 54.2% ["), line_soft)
        # six disagreements, each with exactly one right: the votes favour the right side in q1, q2, q3, tie in q4, q5 and favour the wrong side in q6
        self.assertEqual([line.split()[1:] for line in sides], [[s, k, "6", "3", "2", "1"] for s in ("option", "question+option") for k in ("hard", "soft")])
        low, high = metrics.newcombe_paired(3, 1, 0, 2)                                 # after the rule q3 is right too: 4 of 6 against 3 of 6, one fixed, none broken
        for line in accuracy:
            self.assertIn(f"50.0% 50.0% 66.7% +16.7% [{low:+.1%}, {high:+.1%}] 1 0 1.0000", line)
        self.assertEqual(len(accuracy), 4)

    def test_a_run_without_passages_a_closed_book_run_with_passages_an_unfinished_run_and_other_questions_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "A"})
            ok = self.make_run(d, "ok", "baseline", {"q1": "A"}, {"q1": ["p1"]})
            stopped = self.make_run(d, "stopped", "baseline", {"q1": "A"}, {"q1": ["p1"]}, status="stopped")
            other = self.make_run(d, "other", "baseline", {"q1": "A"}, {"q1": ["p1"]}, sha="0" * 64)
            for args, word in ((("--run", none), "without retrieval"), (("--run", ok, "--against", ok), "--against is the run without retrieval"),
                               (("--run", stopped), "finish it first"), (("--run", ok, "--run", other), "same questions")):
                with self.assertRaises(SystemExit) as caught:
                    self.check(*args, d=d)
                self.assertIn(word, str(caught.exception))


class EvidenceFunnelTests(RunFixtures, unittest.TestCase):
    """src/evaluation/funnel.py on six questions worked by hand: where the right option's name is found, stage by stage, and the search of the library for each option."""
    OPTIONS = {f"q{i}": ("Aspirin", "Warfarin", "Heparin", "Statin") for i in range(1, 7)}
    ANSWERS = {"q1": "A", "q2": "B", "q3": "C", "q4": "D", "q5": "A", "q6": "B"}
    PASSAGES = {"c1": "Aspirin is the first line.", "c2": "Warfarin is for valves.", "c3": "Nothing useful here.", "c4": "Heparin is given in the acute phase.",
                "c5": "Statin lowers cholesterol."}
    K_MAX = 4
    # the saved pool of each question (best first, with the rank in the passage's own source): q1 and q6 have the right option in the prompt already; q2 has it inside the
    # best 4; q3 only as a passage of rank 7 (beyond the cut); q4 and q5 not at all
    POOLS = {"q1": [{"id": "c1", "rank": 0}, {"id": "c3", "rank": 1}], "q2": [{"id": "c3", "rank": 0}, {"id": "c2", "rank": 1}],
             "q3": [{"id": "c3", "rank": 0}, {"id": "c4", "rank": 7}], "q4": [{"id": "c3", "rank": 0}], "q5": [{"id": "c3", "rank": 0}], "q6": [{"id": "c2", "rank": 0}, {"id": "c3", "rank": 1}]}
    PROMPTS = {"q1": ["c1"], "q2": ["c3"], "q3": ["c3"], "q4": ["c3"], "q5": ["c3"], "q6": ["c2"]}
    OTHER = {"q1": ["c3"], "q2": ["c3"], "q3": ["c3"], "q4": ["c5"], "q5": ["c3"], "q6": ["c3"]}           # another saved search: only q4's right option (Statin)
    # the search of the library for each option (two passages per option): the right option's passages, the wrong options' passages when they are not all c3
    OPTION_SEARCH = {"q1": {"A": ["c1", "c3"], "B": ["c3", "c3"], "C": ["c3", "c3"], "D": ["c3", "c3"]},         # right .5, control 0
                     "q2": {"A": ["c3", "c3"], "B": ["c2", "c2"], "C": ["c3", "c3"], "D": ["c3", "c3"]},         # right 1, control 0
                     "q3": {"A": ["c3", "c3"], "B": ["c3", "c3"], "C": ["c4", "c3"], "D": ["c3", "c3"]},         # right .5, control 0
                     "q4": {"A": ["c1", "c3"], "B": ["c3", "c3"], "C": ["c3", "c3"], "D": ["c5", "c3"]},         # right .5, control 1/6 (option A is named by a passage)
                     "q5": {"A": ["c3", "c3"], "B": ["c3", "c3"], "C": ["c3", "c3"], "D": ["c3", "c3"]},         # right 0, control 0
                     "q6": {"A": ["c3", "c3"], "B": ["c2", "c3"], "C": ["c3", "c3"], "D": ["c3", "c3"]}}         # right .5, control 0

    def test_the_stage_is_the_first_place_the_right_option_is_named(self):
        self.assertEqual([funnel.lost_stage(*flags) for flags in ((True, True, True, True), (False, True, True, False), (False, False, True, True),
                                                                   (False, False, False, True), (False, False, False, False))],
                         ["prompt", "best", "pool", "other", "never"])
        q = self.question("q3")
        self.assertEqual((funnel.names_right(q, ["c3", "c4"], self.PASSAGES), funnel.names_right(q, ["c3", "c1"], self.PASSAGES), funnel.names_right(q, [], self.PASSAGES)),
                         (True, False, False))

    def test_the_stages_of_six_questions_follow_the_pool_the_cut_and_the_other_search(self):
        questions = [self.question(q) for q in self.ANSWERS]
        stages = funnel.funnel_stages(questions, self.PROMPTS, self.POOLS, True, self.K_MAX, self.PASSAGES, [self.OTHER])
        self.assertEqual(stages, {"q1": "prompt", "q2": "best", "q3": "pool", "q4": "other", "q5": "never", "q6": "prompt"})
        plain = {i: [{"id": c} for c in ids] for i, ids in {"q2": ["c3", "c2"], "q3": ["c3", "c4"]}.items()}      # a plain search keeps its first k_max hits only
        self.assertEqual(funnel.funnel_stages([self.question("q2"), self.question("q3")], self.PROMPTS, plain, False, 2, self.PASSAGES, []), {"q2": "best", "q3": "best"})
        self.assertEqual(funnel.funnel_stages([self.question("q3")], self.PROMPTS, plain, False, 1, self.PASSAGES, []), {"q3": "pool"})

    def test_the_search_for_each_option_counts_the_passages_that_name_that_option(self):
        q = self.question("q4")
        self.assertEqual(funnel.option_search_shares(q, self.OPTION_SEARCH["q4"], self.PASSAGES), (0.5, 0.5 / 3))
        self.assertEqual(funnel.option_search_shares(q, {**self.OPTION_SEARCH["q4"], "D": []}, self.PASSAGES), (0.0, 0.5 / 3))        # no passage: no share

    def test_the_pool_is_counted_by_the_source_of_each_passage(self):
        self.assertEqual([funnel.source_of(i) for i in ("textbook-a-00001", "cpg-g-00000", "pubmed-1-00000", "pmc-PMC1-00000", "c1", "pubmedx-1")],
                         ["textbook", "cpg", "pubmed", "pmc", "other", "other"])
        passages = {"textbook-a": "Warfarin is for valves.", "cpg-b": "Warfarin and aspirin.", "pubmed-1": "Nothing here.", "pubmed-2": "Warfarin dosing.", "pmc-1": "Heparin only."}
        pools = {"q2": [{"id": "textbook-a"}, {"id": "cpg-b"}, {"id": "pubmed-1"}], "q4": [{"id": "pubmed-2"}, {"id": "pmc-1"}, {"id": "cpg-b"}]}
        questions = [{"id": "q2", "options": {"A": "Aspirin", "B": "Warfarin"}, "answer": "B"}, {"id": "q4", "options": {"A": "Heparin", "B": "Warfarin"}, "answer": "B"}]
        table = funnel.source_breakdown(questions, pools, passages)
        # q2: textbook and cpg name Warfarin; q4: pubmed-2 and cpg-b name it (pmc-1 names Heparin only): no source is the only one for a question
        self.assertEqual({s: row for s, row in table.items() if row[0]}, {"textbook": [1, 1, 1, 0], "cpg": [2, 2, 2, 0], "pubmed": [2, 1, 1, 0], "pmc": [1, 0, 0, 0]})

    def check(self, *args, d, pool=True):
        out = io.StringIO()
        with mock.patch.object(funnel, "load_pool", return_value=(self.POOLS, pool, self.K_MAX)), mock.patch.object(funnel, "load_passages", return_value=dict(self.PASSAGES)), \
                mock.patch.object(funnel, "search_options", return_value=self.OPTION_SEARCH), mock.patch.object(funnel.retriever, "load_hits", return_value=(self.OTHER, {})), \
                mock.patch("sys.stdout", out):
            funnel.evidence_funnel_main([*args, "--data", os.path.join(d, "data")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def make(self, d):
        write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
        return self.make_run(d, "rag", "baseline", {"q1": "A", "q2": "B", "q3": "A", "q4": "A", "q5": "A", "q6": "C"}, self.PROMPTS,       # right: q1, q2, q5
                             retrieval={"method": "medcpt.baseline+filter", "k": 16})

    def test_the_command_counts_where_the_right_option_is_named_and_where_the_lost_ones_are_found(self):
        with tempfile.TemporaryDirectory() as d:
            lines = self.check("--run", self.make(d), "--search", "medcpt", d=d)
        row = lambda start: [line for line in lines if line.startswith(start)][0]          # noqa: E731
        self.assertEqual(row("the passages the answer was given (k = 16)").split()[-2:], ["2", "33.3%"])      # q1, q6
        self.assertEqual(row("the best 4 of the saved search").split()[-2:], ["3", "50.0%"])               # q1, q2, q6 (q3's passage has rank 7)
        self.assertEqual(row("the whole saved pool").split()[-2:], ["4", "66.7%"])                         # q1, q2, q3, q6
        self.assertEqual(row("the top 16 of medcpt").split()[-2:], ["1", "16.7%"])                         # q4
        self.assertIn("--- 4 lost questions", row("--- 4"))
        self.assertIn("by the source of the passage (6 questions)", row("--- the right option named in the whole saved pool"))
        self.assertTrue(row("other").startswith("other 10 4 40.00% 4 (66.7%) 4 (66.7%)"), row("other"))      # the chunk ids of this test have no source prefix: all 10 pool candidates are "other"; 4 name the right option, for 4 of 6 questions
        # per stage: questions, share of the lost, answers right, answers wrong (right: q1, q2, q5)
        self.assertEqual(row("in the best 4").split()[-4:], ["1", "25.0%", "1", "0"])                       # q2
        self.assertEqual(row("in the saved pool, ranked lower").split()[-4:], ["1", "25.0%", "0", "1"])     # q3
        self.assertEqual(row("only in another saved search").split()[-4:], ["1", "25.0%", "0", "1"])        # q4
        self.assertEqual(row("in none of these").split()[-4:], ["1", "25.0%", "1", "0"])                   # q5
        # the search for each option: right option, wrong options' mean, margin; 6 questions, the 4 lost, the 2 not in the pool
        self.assertIn("all checked questions 6 50.0% 2.8% +47.2% [", row("all checked"))
        self.assertIn("lost from the prompt 4 50.0% 4.2% +45.8% [", row("lost from the prompt"))
        self.assertIn("lost, not in the saved pool 2 25.0% 8.3% +16.7% [", row("lost, not in the saved pool"))
        self.assertIn("(k = 16) 6 33.3% 0.0% +33.3% [", row("for reference"))

    def test_without_another_search_the_stage_is_never_and_without_the_option_search_nothing_is_searched(self):
        with tempfile.TemporaryDirectory() as d:
            run = self.make(d)
            out = io.StringIO()
            with mock.patch.object(funnel, "load_pool", return_value=(self.POOLS, True, self.K_MAX)), mock.patch.object(funnel, "load_passages", return_value=dict(self.PASSAGES)), \
                    mock.patch.object(funnel, "search_options", side_effect=AssertionError("searched")), mock.patch("sys.stdout", out):
                funnel.evidence_funnel_main(["--run", run, "--no-option-search", "--data", os.path.join(d, "data")])
        text = out.getvalue()
        self.assertIn("never found by the search (not in the pool)", text)
        self.assertNotIn("another saved search", text)
        self.assertNotIn("one search of the whole library", text)

    def test_a_run_without_passages_an_unfinished_run_and_a_zero_count_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "A"})
            stopped = self.make_run(d, "stopped", "baseline", {"q1": "A"}, self.PROMPTS, status="stopped")
            ok = self.make_run(d, "ok", "baseline", {"q1": "A"}, self.PROMPTS, retrieval={"method": "medcpt", "k": 4})
            for args, word in ((("--run", none), "without retrieval"), (("--run", stopped), "finish it first"), (("--run", ok, "--option-k", "0"), "at least 1")):
                with self.assertRaises(SystemExit) as caught:
                    self.check(*args, d=d)
                self.assertIn(word, str(caught.exception))


class FunnelSearchTests(Library):
    """The two functions of src/evaluation/funnel.py that read real saved files and the real index, on the fake library of the search tests."""

    def test_the_option_queries_search_the_whole_library_by_inner_product(self):
        questions = load_questions(self.d, "medqa", "validation")
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": FakeQueryEncoder}):
            found = funnel.search_options(self.d, questions, 3, 2, logging.getLogger("test"))
        self.assertEqual(set(found), {q["id"] for q in questions})
        for q in questions:
            self.assertEqual(set(found[q["id"]]), {"A", "B"})
            for letter, text in q["options"].items():
                self.assertEqual(found[q["id"]][letter], expected_hits(f"{q['question']} {text}", 3))

    def test_the_pool_is_read_from_the_search_before_the_filter_and_a_run_without_retrieval_is_refused(self):
        replies = os.path.join(self.d, "closed.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"reasoning {i}\nAnswer: A"} for i, q in enumerate(load_questions(self.d, "medqa", "validation"))])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies)
        search(self.d, "--method", "medcpt", "--k", "3")
        base = {"dataset": "medqa", "split": "validation", "model": MODEL}
        hits, pooled, k_max = funnel.load_pool(self.d, "results", {**base, "retrieval": {"method": "medcpt.baseline+filter", "k": 2}})
        saved = {r["id"]: r["hits"] for r in read_jsonl(os.path.join(retriever.search_folder(self.d, "medqa", "medcpt.baseline", MODEL), "validation.jsonl"))}
        self.assertEqual((hits, pooled, k_max), (saved, True, 2))
        self.assertTrue(all("rank" in h for hs in hits.values() for h in hs))                       # a pooled search keeps each candidate's rank in its own source
        plain, pooled, k_max = funnel.load_pool(self.d, "results", {**base, "retrieval": {"method": "medcpt", "k": 3}})
        self.assertEqual((pooled, k_max, {len(v) for v in plain.values()}), (False, 3, {3}))
        with self.assertRaises(SystemExit) as caught:
            funnel.load_pool(self.d, "results", base)
        self.assertIn("without retrieval", str(caught.exception))


@NEEDS_NUMPY
class Rag2Library(Library):
    """The fake library with six questions whose options the corpus names, the closed-book replies that are their queries, the saved RAG² search (k = 2 per source) and
    a finished RAG² run on it: what library-scale and cluster-route-check start from. No test here."""
    validation = False
    OPTIONS = [("Aspirin", "Insulin"), ("Diabetes", "Fever"), ("Insulin", "Aspirin"), ("Fever", "Diabetes"), ("Aspirin", "Glucose"), ("Pain", "Fever")]
    ANSWERS = ["A", "A", "A", "A", "A", "A"]

    def setUp(self):
        super().setUp()
        self.questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": dict(zip("AB", options, strict=True)), "answer": answer}
                          for i, (options, answer) in enumerate(zip(self.OPTIONS, self.ANSWERS, strict=True))]
        self.qpath = write_questions(self.d, "medqa", self.questions, "validation")
        self.replies = os.path.join(self.d, "closed.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"{text}\nAnswer: A"} for q, text in zip(self.questions, SEARCH_QUERIES, strict=True)])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", self.replies)

    def make_run(self, method="medcpt.baseline+filter"):
        folder = os.path.join(self.d, "results", "baseline", "medqa", "validation", "llama_rag2_k2")
        os.makedirs(folder)
        write_json(os.path.join(folder, "run.json"), {"settings": {"system": "baseline", "dataset": "medqa", "split": "validation", "questions_sha256": text_sha256(self.qpath),
                                                                   "model": MODEL, "retrieval": {"method": method, "k": 2}}, "status": "complete", "answered": 6, "of": 6})
        write_jsonl(os.path.join(folder, "predictions.jsonl"), [{"id": q["id"], "pred": "A", "raw_output": "so\nAnswer: A", "context_ids": ["textbook-a-00000"]} for q in self.questions])
        return folder



class LibraryScaleTests(Rag2Library):
    """src/evaluation/scaling.py (library-scale) on the fake library: the rows left out, the figures by hand, and the command against the saved RAG² search."""

    def scale(self, *args):
        text = io.StringIO()
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": FakeQueryEncoder}), contextlib.redirect_stdout(text):
            scaling.library_scale_main([*args, "--data", self.d, "--results", os.path.join(self.d, "results")])
        return text.getvalue()

    def test_the_fractions_are_sorted_checked_and_always_end_with_the_whole_library(self):
        self.assertEqual(scaling.parse_fractions("0.5,0.25"), [0.25, 0.5, 1.0])
        self.assertEqual(scaling.parse_fractions("1"), [1.0])
        for bad in ("0", "1.5", "-0.1", "half", ""):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                scaling.parse_fractions(bad)

    def test_a_smaller_share_is_inside_a_larger_one_and_the_complete_sources_never_lose_a_row(self):
        import numpy as np
        ranges = {"textbooks": (0, 400), "cpg": (400, 800), "pubmed": (800, 1800), "pmc": (1800, 2400)}
        u = scaling.draws(2400, 0)
        masks = {f: scaling.keep_rows(u, ranges, f) for f in (0.25, 0.5, 1.0)}
        self.assertTrue(masks[1.0].all())
        self.assertFalse((masks[0.25] & ~masks[0.5]).any())                       # 25% is inside 50%
        for f in (0.25, 0.5):
            self.assertTrue(masks[f][:800].all())                                    # textbooks and CPG keep every row
            share = masks[f][800:].mean()
            self.assertAlmostEqual(share, f, delta=0.06)                             # about the share asked for
        np.testing.assert_array_equal(masks[0.5], scaling.keep_rows(scaling.draws(2400, 0), ranges, 0.5))     # the seed fixes the rows
        self.assertFalse(np.array_equal(masks[0.5], scaling.keep_rows(scaling.draws(2400, 1), ranges, 0.5)))

    def test_a_search_with_rows_left_out_never_returns_them_and_pads_when_too_few_remain(self):
        import numpy as np
        folder, section = retriever.committed_index(self.d, "medcpt")
        matrix = os.path.join(folder, "embeddings.npy")
        vectors = retriever.encode_queries(["a", "ab"], FakeQueryEncoder(), 2)
        rows, _ = retriever.dense_search(matrix, vectors, 3)
        keep = np.ones(np.load(matrix, mmap_mode="r").shape[0], dtype=bool)
        keep[rows[0][0]] = False                                                     # leave out the best row of the first query
        left, scores = retriever.dense_search(matrix, vectors, 3, keep=keep)
        self.assertNotIn(rows[0][0], left[0])
        self.assertNotIn(rows[0][0], left[1])
        np.testing.assert_array_equal(retriever.dense_search(matrix, vectors, 3, keep=np.ones_like(keep))[0], rows)       # nothing left out: the same search
        none = retriever.dense_search(matrix, vectors, 3, keep=np.zeros_like(keep))
        self.assertTrue(np.isneginf(none[1]).all())                                  # no row kept: only padding
        ids = retriever.read_ids(os.path.join(folder, "ids.txt"))
        found = scaling.search_sources(matrix, ids, section["row_ranges"], vectors, 3, ["pubmed", "pmc"], keep=np.zeros_like(keep))
        self.assertEqual(found, {"pubmed": [[], []], "pmc": [[], []]})               # padding rows are dropped, not returned

    def test_the_figures_count_the_right_option_the_wrong_ones_as_control_and_what_only_pubmed_or_pmc_name(self):
        questions = [{"id": "q1", "options": {"A": "Aspirin", "B": "Insulin", "C": "Heparin"}, "answer": "A"},
                     {"id": "q2", "options": {"A": "Aspirin", "B": "Insulin", "C": "Heparin"}, "answer": "B"},
                     {"id": "q3", "options": {"A": "Aspirin", "B": "Insulin", "C": "Heparin"}, "answer": "C"}]
        passages = {"t1": "Aspirin helps.", "t2": "Insulin and heparin are drugs.", "p1": "Heparin is given.", "p2": "Nothing here.", "m1": "Aspirin again."}
        found = {"textbooks": [["t1"], ["t2"], ["t1"]], "pubmed": [["p2"], ["p2"], ["p1"]], "pmc": [["m1"], ["p2"], ["p2"]]}
        figures = scaling.naming_figures(questions, found, passages)
        # q1: right Aspirin named (t1, m1), wrong Insulin/Heparin not -> right 1, wrong 0; q2: right Insulin named (t2), wrong Aspirin no, Heparin yes -> 1, 0.5;
        # q3: right Heparin named by p1 only (pubmed), wrong Aspirin yes (t1), Insulin no -> 1, 0.5
        self.assertEqual((figures["right"], figures["wrong"]), (1.0, (0 + 0.5 + 0.5) / 3))
        self.assertEqual(figures["margins"], [1.0, 0.5, 0.5])
        self.assertEqual(figures["only_scaled"], 1)                                  # q3: only a PubMed candidate names Heparin
        self.assertEqual(figures["candidate_share"], {"pubmed": 1 / 3, "pmc": 1 / 3})      # p1 names the right option of q3, m1 that of q1; the other four candidates do not
        self.assertAlmostEqual(scaling.per_doubling([(0.25, 0.30), (0.5, 0.40), (1.0, 0.45)]), 0.05)      # 0.05 per doubling from the last two points
        self.assertIsNone(scaling.per_doubling([(1.0, 0.45)]))

    def test_the_command_reproduces_the_saved_pool_at_the_whole_library_and_refuses_what_is_not_a_rag2_run(self):
        folder = self.make_run()
        text = self.scale("--run", folder, "--per-source-k", "2", "--fractions", "0.5,1")
        self.assertIn("the saved pool for 6 of 6 questions", text)
        self.assertIn("the right option is named for", text)
        header = [line for line in text.splitlines() if line.startswith("share of PubMed and PMC kept")][0]
        self.assertEqual(header.split()[-2:], ["0.5", "1"])
        self.assertIn("margin right minus wrong", text)
        self.assertIn("per doubling", text)
        with self.assertRaises(SystemExit) as caught:                                # the saved search kept 2 per source, not 32
            self.scale("--run", folder)
        self.assertIn("--per-source-k 2", str(caught.exception))
        other = os.path.join(self.d, "other")
        shutil.copytree(folder, other)
        info = utils.read_json(os.path.join(other, "run.json"))
        info["settings"]["retrieval"]["method"] = "hybrid.baseline+filter"
        write_json(os.path.join(other, "run.json"), info)
        with self.assertRaises(SystemExit) as caught:
            self.scale("--run", other, "--per-source-k", "2")
        self.assertIn("medcpt.baseline", str(caught.exception))
        with self.assertRaises(SystemExit) as caught:                                # other replies than the ones the search was made from
            self.scale("--run", folder, "--per-source-k", "2", "--rationales", self.qpath)
        self.assertIn("closed-book run", str(caught.exception))


class ClusterRouteTests(Rag2Library):
    """src/evaluation/routing.py (cluster-route-check) on the fake library with two clusters: the per-query row masks, the routed search against the global one, the
    global fallback and the command."""

    def setUp(self):
        super().setUp()
        from src.retrieval import topics
        topics.cluster_corpus_main(["--data", self.d, "--k", "2", "--sample", "7", "--iterations", "6"])
        self.centroids, self.assignments, _ = topics.load_clusters(self.d, 2)
        folder, self.section = retriever.committed_index(self.d, "medcpt")
        self.matrix = os.path.join(folder, "embeddings.npy")
        self.ids = retriever.read_ids(os.path.join(folder, "ids.txt"))
        self.vectors = retriever.encode_queries(["a", "ab", "abc"], FakeQueryEncoder(), 2)

    def test_a_per_query_keep_function_limits_each_query_to_its_own_rows_also_when_the_queries_are_scored_in_parts(self):
        import numpy as np
        allowed = np.zeros((3, 7), dtype=bool)
        allowed[0, [0, 1, 2]], allowed[1, [4, 5, 6]], allowed[2, [3]] = True, True, True
        for max_queries in (1000, 1):
            rows, scores = retriever.dense_search(self.matrix, self.vectors, 3, max_queries=max_queries, keep=lambda first, last: allowed[:, first:last])
            for q in range(3):
                kept = [int(r) for r, s in zip(rows[q], scores[q], strict=True) if s > float("-inf")]
                self.assertTrue(set(kept) <= set(np.nonzero(allowed[q])[0].tolist()), (max_queries, q, kept))
            self.assertEqual(sum(s > float("-inf") for s in scores[2]), 1)           # one allowed row: one result, the rest padding

    def test_the_nearest_clusters_are_chosen_per_query_and_n_all_allows_every_row(self):
        import numpy as np
        centres = np.array([[1, 0], [0, 1], [-1, 0]], np.float32)
        order = routing.nearest_clusters(np.array([[2, 0.1], [0, 3], [-1, -1]], np.float32), centres, 2)
        self.assertEqual(order.tolist(), [[0, 1], [1, 0], [2, 0]])                   # the third query is as far from clusters 0 and 1: the lower one comes second
        assignments = np.array([0, 1, 2, 1, 0], np.int32)
        keep = routing.allowed_rows(order, 1, assignments, 3)(1, 5)
        self.assertEqual(keep.tolist(), [[False, False, False, True], [True, False, True, False], [False, True, False, False]])
        everything = routing.allowed_rows(np.array([[0, 1, 2], [2, 1, 0]]), 3, assignments, 3)(0, 5)
        self.assertTrue(everything.all())

    def test_the_numbers_of_clusters_are_checked_and_all_clusters_always_come_last(self):
        self.assertEqual(routing.parse_top_n("4,1,4", 64), [1, 4, 64])
        self.assertEqual(routing.parse_top_n("1,64", 64), [1, 64])
        for bad in ("0", "65", "x", ""):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                routing.parse_top_n(bad, 64)

    def test_all_clusters_give_the_global_search_one_cluster_only_its_rows_and_the_fallback_fills_from_the_global_list(self):
        import numpy as np
        ranges = self.section["row_ranges"]
        order = routing.nearest_clusters(self.vectors, self.centroids, 2)
        global_ = routing.search_routed(self.matrix, self.ids, ranges, self.vectors, 2)
        every = routing.search_routed(self.matrix, self.ids, ranges, self.vectors, 2, routing.allowed_rows(order, 2, self.assignments, 2))
        self.assertEqual(every, global_)
        one = routing.search_routed(self.matrix, self.ids, ranges, self.vectors, 2, routing.allowed_rows(order, 1, self.assignments, 2))
        row_of = {chunk: n for n, chunk in enumerate(self.ids)}
        for source, per_query in one.items():
            for q, items in enumerate(per_query):
                self.assertTrue(all(self.assignments[row_of[i]] == order[q][0] for i, _ in items), (source, q))
                self.assertLessEqual(len(items), len(global_[source][q]))
        self.assertTrue(any(len(one[s][q]) < len(global_[s][q]) for s in one for q in range(3)))       # some source runs short in one cluster
        for source in one:
            for q in range(3):
                full, added = routing.fill_from_global(one[source][q], global_[source][q], 2)
                self.assertEqual(len(full), len(global_[source][q]))
                self.assertEqual(len({i for i, _ in full}), len(full))                                    # no chunk twice
                self.assertEqual(added, len(full) - len(one[source][q]))
        self.assertEqual(routing.fill_from_global([("a", 1.0)], [("a", 1.0), ("b", 0.9), ("c", 0.8)], 3), ([("a", 1.0), ("b", 0.9), ("c", 0.8)], 2))
        self.assertEqual(routing.fill_from_global([("a", 1.0), ("b", 0.5)], [("c", 0.9)], 2), ([("a", 1.0), ("b", 0.5)], 0))     # already full: nothing added
        np.testing.assert_array_equal(np.array([i for i, _ in routing.merged_by_score({"x": [[("a", 0.5)]], "y": [[("b", 0.9), ("c", 0.1)]]}, 0)] == ["b", "a", "c"]), True)

    def test_the_command_checks_itself_against_the_saved_pool_and_the_global_search_and_reports_against_it(self):
        folder = self.make_run()
        text = io.StringIO()
        with mock.patch.dict(retriever.QUERY_ENCODERS, {"medcpt": FakeQueryEncoder}), contextlib.redirect_stdout(text):
            routing.cluster_route_check_main(["--run", folder, "--clusters", "2", "--top-n", "1", "--per-source-k", "2", "--data", self.d, "--results", os.path.join(self.d, "results")])
        out = text.getvalue()
        self.assertIn("the saved pool for 6 of 6 questions", out)
        self.assertIn("all 2 clusters: the candidates are the global candidates for every question", out)
        header = [line for line in out.splitlines() if line.startswith("clusters searched")][0]
        self.assertEqual(header.split()[-2:], ["global", "1"])
        for label in ("margin right minus wrong", "Hit@1", "MRR", "nDCG", "queries filled from the global search", "McNemar p", "routing (the nearest clusters"):
            self.assertIn(label, out)
        with self.assertRaises(SystemExit) as caught:
            routing.cluster_route_check_main(["--run", folder, "--clusters", "3", "--top-n", "1", "--per-source-k", "2", "--data", self.d, "--results", os.path.join(self.d, "results")])
        self.assertIn("cluster-corpus", str(caught.exception))                          # no clusters of that number were made


class ClusterQualityTests(Rag2Library):
    """src/evaluation/cluster_quality.py: the scores by hand on four points, and the command on the fake index."""

    def test_the_scores_of_two_tight_far_apart_clusters_are_known_by_hand(self):
        import numpy as np
        points = np.array([[0, 0], [0, 1], [10, 0], [10, 1]], np.float32)
        labels, centres = np.array([0, 0, 1, 1]), np.array([[0, 0.5], [10, 0.5]], np.float32)
        silhouette, below = cluster_quality.silhouette_simplified(points, labels, centres)
        self.assertAlmostEqual(silhouette, (10.0124922 - 0.5) / 10.0124922, places=5)         # a = 0.5, b = sqrt(100.25)
        self.assertEqual(below, 0.0)
        self.assertAlmostEqual(cluster_quality.davies_bouldin(points, labels, centres), 0.1, places=6)      # (0.5 + 0.5) / 10
        self.assertAlmostEqual(cluster_quality.calinski_harabasz(points, labels), 200.0, places=3)         # between 100 / 1 over within 1 / 2
        three = np.array([[0, 0], [0, 1], [10, 0], [10, 1], [30, 0], [30, 1]], np.float32)
        three_centres = np.array([[0, 0.5], [10, 0.5], [30, 0.5]], np.float32)
        # spreads 0.5; the worst ratio of the three clusters is 1/10, 1/10 and 1/20, and their mean is 0.25 / 3 (not the largest, 0.1)
        self.assertAlmostEqual(cluster_quality.davies_bouldin(three, np.array([0, 0, 1, 1, 2, 2]), three_centres), 0.25 / 3, places=6)
        wrong = cluster_quality.silhouette_simplified(points, np.array([0, 1, 1, 1]), centres)             # the second point put in the far cluster
        self.assertGreater(wrong[1], 0.0)
        self.assertLess(wrong[0], silhouette)
        with self.assertRaises(SystemExit):
            cluster_quality.davies_bouldin(points, np.array([0, 0, 0, 0]), centres)
        with self.assertRaises(SystemExit):
            cluster_quality.calinski_harabasz(points[:2], np.array([0, 1]))

    def test_purity_and_nmi_are_one_for_the_same_grouping_and_zero_for_independent_ones(self):
        self.assertEqual(cluster_quality.purity_and_nmi([0, 0, 1, 1], ["a", "a", "b", "b"]), (1.0, 1.0))
        purity, nmi = cluster_quality.purity_and_nmi([0, 0, 1, 1], ["a", "b", "a", "b"])
        self.assertEqual(purity, 0.5)
        self.assertAlmostEqual(nmi, 0.0, places=9)
        purity, nmi = cluster_quality.purity_and_nmi([0, 0, 0, 1], ["a", "a", "b", "b"])
        self.assertEqual(purity, 0.75)
        self.assertTrue(0 < nmi < 1)
        self.assertEqual(cluster_quality.purity_and_nmi([0, 0, 0], ["a", "b", "c"])[1], 0.0)        # one cluster: nothing is explained
        with self.assertRaises(SystemExit):
            cluster_quality.purity_and_nmi([0, 1], ["a"])

    def test_the_source_and_the_book_come_from_the_chunk_id(self):
        self.assertEqual([cluster_quality.label_of(i, "source") for i in ("textbook-Anatomy_Gray-00012", "cpg-x-1", "pubmed-123-00001", "pmc-PMC1-00000")],
                         ["textbook", "cpg", "pubmed", "pmc"])
        self.assertEqual(cluster_quality.label_of("textbook-Anatomy_Gray-00012", "book"), "Anatomy_Gray")
        self.assertIsNone(cluster_quality.label_of("pubmed-123-00001", "book"))

    def test_the_command_prints_every_score_the_labels_and_the_central_chunks(self):
        from src.retrieval import topics
        topics.cluster_corpus_main(["--data", self.d, "--k", "2", "--sample", "7", "--iterations", "6"])
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            cluster_quality.cluster_quality_main(["--clusters", "2", "--sample", "7", "--data", self.d])
        out = text.getvalue()
        for label in ("simplified silhouette", "Davies-Bouldin", "Calinski-Harabasz", "purity, NMI vs source", "purity, NMI vs book", "cluster "):
            self.assertIn(label, out)
        with self.assertRaises(SystemExit):
            cluster_quality.cluster_quality_main(["--clusters", "1", "--data", self.d])


class SelectiveCheckTests(unittest.TestCase):
    """src/evaluation/selective.py: the signals and the measures by hand on a few questions, and the command on a small tree of saved runs."""

    def test_the_share_of_runs_agreeing_counts_a_missing_or_unreadable_letter_as_disagreement(self):
        final = {"q1": "A", "q2": "B", "q3": None}
        others = [{"q1": "A", "q2": "C", "q3": None}, {"q1": "A", "q2": "B", "q3": "A"}]
        self.assertEqual(selective.share_agreeing(final, others), {"q1": 1.0, "q2": 0.5, "q3": 0.0})
        self.assertEqual(selective.share_agreeing({"q1": "A"}, [{}]), {"q1": 0.0})

    def test_the_design_is_the_run_name_without_the_model_and_the_k(self):
        self.assertEqual([selective.design_of(n) for n in ("llama_hybrid_k32", "mistral_rag2_adaptive_k10", "llama_standard_k1", "llama")],
                         ["hybrid", "rag2_adaptive", "standard", "llama"])

    def test_risk_coverage_lists_every_value_of_the_signal_with_the_share_answered_and_its_accuracy(self):
        rows = selective.risk_coverage([1, 1, 0.5, 0.5, 0], [True, True, True, False, False])
        self.assertEqual(rows, [(1, 0.4, 1.0), (0.5, 0.8, 0.75), (0, 1.0, 0.6)])

    def test_the_area_under_the_risk_coverage_curve_is_the_oracle_for_a_perfect_signal_and_the_error_for_a_blind_one(self):
        correct = [True, True, True, False, False, True, False, True]
        perfect = [1.0 if c else 0.0 for c in correct]
        self.assertAlmostEqual(selective.aurc(perfect, correct), selective.oracle_aurc(correct), places=9)
        self.assertAlmostEqual(selective.oracle_aurc([True, True, False]), 1 / 9, places=9)           # the one error is last: 1/3 at the last rank, divided by 3
        blind = selective.aurc([0.5] * len(correct), correct, draws=2000)
        self.assertAlmostEqual(blind, 3 / 8, delta=0.05)                                                  # random order: about the error rate
        worst = [0.0 if c else 1.0 for c in correct]                                                      # a signal that ranks the wrong answers first
        self.assertGreater(selective.aurc(worst, correct), blind)

    def test_the_threshold_is_the_smallest_value_that_reaches_the_target_with_enough_answers(self):
        signal, correct = [3, 3, 3, 2, 2, 1], [True, True, True, True, False, False]
        self.assertEqual(selective.choose_threshold(signal, correct, 1.0, minimum=3), 3)
        self.assertEqual(selective.choose_threshold(signal, correct, 0.8, minimum=5), 2)
        self.assertIsNone(selective.choose_threshold(signal, correct, 1.0, minimum=4))
        self.assertIsNone(selective.choose_threshold(signal, [False] * 6, 0.5, minimum=1))

    def test_the_two_fold_point_is_chosen_on_one_half_and_tested_on_the_other(self):
        # even questions (0, 2, 4, 6) have the signal 3, 3, 1, 1 and are right, right, wrong, wrong; odd questions (1, 3, 5, 7) have 3, 3, 1, 1 and are right, wrong, right, right
        signal = [3, 3, 3, 3, 1, 1, 1, 1]
        correct = [True, True, True, False, False, True, False, True]
        answered, right, total, thresholds = selective.two_fold(signal, correct, 1.0, minimum=2)
        self.assertEqual(thresholds, [3, None])                    # chosen on the even half: signal 3 is all right; on the odd half no signal level is all right
        self.assertEqual((answered, right, total), (2, 1, 8))      # the even point tested on the odd questions: two answered (signal 3), one of them right
        answered, right, total, thresholds = selective.two_fold(signal, correct, 0.5, minimum=2)
        self.assertEqual(thresholds, [1, 1])                       # at 50% every level reaches it: the smallest level, the whole half
        self.assertEqual((answered, right), (8, 5))

    def test_the_plurality_vote_takes_the_most_given_letter_and_keeps_the_fallback_on_a_tie(self):
        runs = [{"q1": "A", "q2": "B", "q3": None}, {"q1": "A", "q2": "C", "q3": None}, {"q1": "B", "q2": "C", "q3": None}]
        self.assertEqual(selective.plurality(runs, {"q1": "D", "q2": "D", "q3": "D"}), {"q1": "A", "q2": "C", "q3": "D"})       # nobody gave a letter for q3
        self.assertEqual(selective.plurality([{"q1": "A"}, {"q1": "B"}], {"q1": "C"}), {"q1": "C"})                               # a tie for first place

    def test_the_arbitration_switches_to_the_closed_book_letter_only_when_strictly_more_runs_give_it(self):
        final = {"q1": "A", "q2": "A", "q3": "A", "q4": "A"}
        closed = {"q1": "B", "q2": "B", "q3": "A", "q4": "B"}
        others = [{"q1": "B", "q2": "A", "q3": "A", "q4": "B"}, {"q1": "B", "q2": "A", "q3": "A", "q4": "A"}, {"q1": "A", "q2": "B", "q3": "A", "q4": None}]
        out, switched = selective.arbitrate(final, closed, others)
        self.assertEqual((out, switched), ({"q1": "B", "q2": "A", "q3": "A", "q4": "A"}, 1))        # q1: 2 against 1 switch; q2: 1 against 2 and q4: 1 against 1 keep the final letter

    def test_the_auroc_is_one_for_a_perfect_signal_and_half_for_a_blind_one_with_an_interval(self):
        correct = [True, False] * 20
        point, low, high = selective.auroc_interval([1.0 if c else 0.0 for c in correct], correct)
        self.assertEqual((point, low, high), (1.0, 1.0, 1.0))
        point, low, high = selective.auroc_interval([(i * 7) % 5 for i in range(40)], correct)         # a signal that has nothing to do with the answers
        self.assertAlmostEqual(point, 0.5, delta=0.1)
        self.assertLess(low, point)
        self.assertGreater(high, point)
        self.assertEqual(selective.auroc_interval([0.5] * 40, correct)[0], 0.5)                        # all signals equal: ties count half
        self.assertEqual(selective.auroc_interval([1.0, 0.0], [True, True])[0], None)               # only right answers: no AUROC

    def test_the_cheapest_runs_come_first_and_a_run_of_unknown_cost_comes_last(self):
        self.assertEqual(selective.order_cheapest({"a": 3000, "b": None, "c": 1000, "d": 1000, "e": 20.5}), ["e", "c", "d", "a", "b"])

    def test_the_evidence_of_an_answer_is_how_often_the_passages_name_the_chosen_option_against_the_others(self):
        options = {"A": "Aspirin", "B": "Insulin", "C": "Heparin"}
        texts = ["Aspirin helps.", "Aspirin and insulin.", "Nothing here."]
        got = selective.evidence_features(options, "A", texts, [0.9, 0.5, -1.0])
        self.assertEqual((got["named"], got["alone"], got["top"]), (1, 0, 0.9))
        self.assertAlmostEqual(got["support"], 1 / 3)                            # chosen option in 2 passages, the most another option gets is 1, over 3 passages
        self.assertAlmostEqual(got["mean"], 0.4 / 3)
        alone = selective.evidence_features(options, "C", ["Heparin is given.", "Nothing."], [1.0, 0.0])
        self.assertEqual((alone["named"], alone["alone"], alone["support"]), (1, 1, 0.5))
        wrong = selective.evidence_features(options, None, texts, None)            # no readable letter: nothing supports it
        self.assertEqual((wrong["named"], wrong["alone"], wrong["top"], wrong["mean"]), (0, 0, None, None))
        self.assertAlmostEqual(wrong["support"], -2 / 3)
        self.assertEqual(selective.evidence_features(options, "A", [], [])["support"], 0.0)       # no passages: no support either way
        self.assertEqual(selective.evidence_features(options, "A", ["Insulin."], [None])["top"], None)

    def test_ranks_are_between_zero_and_one_and_equal_values_share_a_rank(self):
        self.assertEqual(selective.ranks_01([3, 1, 1, 2]), [1.0, 0.375, 0.375, 0.75])

    def test_the_auroc_difference_is_zero_for_the_same_signal_and_positive_for_a_better_one(self):
        correct = [True, False] * 20
        perfect = [1.0 if c else 0.0 for c in correct]
        blind = [(i * 7) % 5 for i in range(40)]
        self.assertEqual(selective.auroc_difference(perfect, perfect, correct), (0.0, 0.0, 0.0))
        diff, low, high = selective.auroc_difference(perfect, blind, correct)
        self.assertGreater(diff, 0.3)
        self.assertGreater(low, 0.0)
        self.assertLessEqual(low, diff)
        self.assertGreaterEqual(high, diff)
        self.assertEqual(selective.auroc_difference(perfect, blind, [True] * 40), (None, None, None))

    def test_the_evidence_signals_leave_out_questions_without_passages_a_pool_or_short_options(self):
        questions = [{"id": "q1", "options": {"A": "Aspirin", "B": "Insulin"}, "answer": "A"}, {"id": "q2", "options": {"A": "Aspirin", "B": "Insulin"}, "answer": "B"},
                     {"id": "q3", "options": {"A": "Aspirin", "B": "Insulin"}, "answer": "A"},
                     {"id": "q4", "options": {"A": "one two three four five six", "B": "Insulin"}, "answer": "A"}]
        final = {"q1": "A", "q2": "A", "q3": "A", "q4": "A"}
        contexts = {"q1": ["p1", "p2"], "q2": ["p2"], "q4": ["p1"]}                  # q3 got no passages
        pools = {"q1": [{"id": "p1", "score": 0.7}, {"id": "p2", "score": -0.2}], "q2": [{"id": "p2", "score": -0.2}], "q4": [{"id": "p1", "score": 0.7}]}
        passages = {"p1": "Aspirin is the first line.", "p2": "Insulin is for diabetes."}
        features, scored = selective.evidence_signals(questions, final, contexts, pools, passages)
        self.assertEqual(sorted(features), [0, 1])                                  # q3 has no passages, q4's option is too long for the string test
        self.assertTrue(scored)
        self.assertEqual((features[0]["named"], features[0]["top"]), (1, 0.7))
        self.assertEqual((features[1]["named"], features[1]["support"]), (0, -1.0))
        pools["q2"] = [{"id": "p2"}]                                                  # a hit without a score
        self.assertFalse(selective.evidence_signals(questions, final, contexts, pools, passages)[1])

    def test_the_cheap_voting_family_takes_the_cheapest_runs_first_and_counts_their_tokens(self):
        with tempfile.TemporaryDirectory() as d:
            for name, tokens in (("a", 3000), ("b", 1000), ("c", 2000)):
                os.makedirs(os.path.join(d, name))
                write_json(os.path.join(d, name, "report.json"), {"mean_tokens": tokens})
            final = {"q1": "A", "q2": "B"}
            closed = {"q1": "A", "q2": "A"}
            runs = {"x/a": (os.path.join(d, "a"), {"q1": "B", "q2": "B"}), "x/b": (os.path.join(d, "b"), {"q1": "A", "q2": "A"}), "x/c": (os.path.join(d, "c"), {"q1": "A", "q2": "B"})}
            signals, order = selective.cheap_signals(final, closed, runs, ["q1", "q2"], 100)
            self.assertEqual(order, ["x/b", "x/c", "x/a"])
            self.assertEqual(signals["cheap vote: closed-book + 1 cheapest"], ([1.0, 0.0], 1100))                        # closed-book and b vs the final letters: q1 both, q2 neither
            self.assertEqual(signals["cheap vote: closed-book + 2 cheapest"], ([1.0, 1 / 3], 3100))                      # c adds a vote for q1 and for q2
            self.assertEqual(signals["cheap vote: closed-book + 3 cheapest"], ([0.75, 0.5], 6100))                       # a gives q1 B and q2 B
            self.assertEqual(len(signals), 3)

    def test_the_combined_signals_put_closed_book_agreement_first_and_the_evidence_second(self):
        cb = [1.0, 0.0, 1.0]
        features = {0: {"named": 1, "support": 0.5, "top": 0.2}, 1: {"named": 1, "support": 1.0, "top": 0.9}, 2: {"named": 0, "support": -1.0, "top": 0.5}}
        out = selective.combined_signals(cb, features, [0, 1, 2], True, 700)
        self.assertEqual(out["closed-book AND named"], ([1.0, 0.0, 0.0], 700))                                           # closed-book agrees AND the option is named
        self.assertEqual(out["closed-book, then support margin"], ([2.75, 1.0, 2.0], 700))                              # 2 * 1 + (0.5 + 1) / 2; 0 + 1; 2 + 0
        self.assertEqual(out["closed-book, then top score"], ([2 + 1 / 3, 1.0, 2 + 2 / 3], 700))                          # the rank of the top score among three: 1/3, 1, 2/3
        self.assertNotIn("closed-book, then top score", selective.combined_signals(cb, features, [0, 1, 2], False, 700))
        self.assertEqual(selective.combined_signals(cb, features, [2], True, 700)["closed-book AND named"][0], [0.0])      # only the chosen questions

    def test_the_auroc_inside_a_group_uses_only_the_questions_of_that_group(self):
        values = [0.9, 0.1, 0.8, 0.2, 0.5]
        correct = [True, False, True, False, True]
        flags = [1.0, 1.0, 1.0, 0.0, 0.0]
        self.assertEqual(selective.auroc_where(values, correct, flags, 1.0), (1.0, 3, 2))                             # inside the group the right answers score higher
        self.assertEqual(selective.auroc_where(values, correct, flags, 0.0), (1.0, 2, 1))                             # the other group: its right answer (0.5) scores above its wrong one (0.2)
        self.assertEqual(selective.auroc_where([0.9, 0.1, 0.8, 0.5, 0.2], correct, flags, 0.0)[0], 0.0)              # and the reverse order gives 0
        self.assertEqual(selective.auroc_where([1.0, 0.0], [True, True], [1.0, 1.0], 1.0), (None, 2, 2))             # all right: no AUROC
        self.assertEqual(selective.auroc_where(values, correct, [1.0] * 5, 0.0), (None, 0, 0))

    def make_tree(self, d, drop_final=False, stopped=False):
        n = 40
        questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A" if i % 2 == 0 else "B"} for i in range(n)]
        qpath = write_questions(os.path.join(d, "data"), "medqa", questions, "validation")
        sha = text_sha256(qpath)

        def run(system, name, wrong_every, status="complete"):
            folder = os.path.join(d, "results", system, "medqa", "validation", name)
            os.makedirs(folder)
            write_json(os.path.join(folder, "run.json"), {"settings": {"system": system, "dataset": "medqa", "split": "validation", "questions_sha256": sha, "model": "m"},
                                                          "status": status, "answered": n, "of": n})
            write_jsonl(os.path.join(folder, "predictions.jsonl"), [{"id": q["id"], "pred": "B" if q["answer"] == "A" else "A", "raw_output": "so\nAnswer: " + ("B" if q["answer"] == "A" else "A")}
                                                                      if i % wrong_every == 0 else {"id": q["id"], "pred": q["answer"], "raw_output": "so\nAnswer: " + q["answer"]}
                                                                      for i, q in enumerate(questions)])
        run("no_retrieval", "llama", 4)
        if not drop_final:
            run("proposed", "llama_hybrid_k32", 5)
        run("proposed", "llama_hybrid_k16", 5)
        run("proposed", "llama_hybrid_k8", 3, "stopped" if stopped else "complete")
        run("baseline", "llama_rag2_k32", 6)
        run("proposed", "mistral_hybrid_k32", 7)
        run("proposed", "llamax_hybrid_k32", 2)                                               # another model whose name starts with the same letters: never a voter
        return questions

    def command(self, d, *args):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            selective.selective_check_main([*args, "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results"), "--draws", "20"])
        return text.getvalue()

    def test_the_command_reads_the_runs_of_the_model_gives_every_signal_and_leaves_an_unfinished_run_out(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_tree(d, stopped=True)
            out = self.command(d, "--model", "llama", "--final", "proposed/hybrid_k32", "--other", "mistral")
            self.assertIn("proposed/llama_hybrid_k32: 40 questions, accuracy 80.0%", out)
            self.assertIn("2 other runs of llama vote (1 of the same design", out)           # hybrid k = 16 and RAG² k = 32; the stopped hybrid k = 8 and the other model are not voters
            for label in ("closed-book agrees", "same-design vote", "all-runs vote", "other model agrees", "plurality vote of all runs", "arbitration with all the other runs", "cheap vote: closed-book + 1 cheapest", "cheap plurality: final + closed-book + 1 cheapest"):
                self.assertIn(label, out)
            self.assertIn("n/a", out)                                                         # no report.json in the small tree: the tokens are unknown
            without = self.command(d, "--model", "llama", "--final", "proposed/hybrid_k32")
            self.assertNotIn("other model agrees", without)

    def test_the_evidence_option_judges_every_signal_on_the_questions_with_short_options_and_says_what_the_evidence_adds(self):
        with tempfile.TemporaryDirectory() as d:
            questions = self.make_tree(d)
            contexts = {q["id"]: [f"p{i}a", f"p{i}b"] for i, q in enumerate(questions)}
            pools = {q["id"]: [{"id": f"p{i}a", "score": 1.0 - i / 100}, {"id": f"p{i}b", "score": 0.1}] for i, q in enumerate(questions)}
            passages = {}
            for i, q in enumerate(questions):
                right = q["options"][q["answer"]]
                wrong = [t for letter, t in q["options"].items() if letter != q["answer"]][0]
                passages[f"p{i}a"] = f"The answer is {right} here." if i % 3 else f"The answer is {wrong} here."
                passages[f"p{i}b"] = "Nothing useful."
            with mock.patch.object(selective, "load_run_with_contexts", return_value=(questions, "f", {}, {}, contexts)), \
                    mock.patch.object(selective, "load_pool", return_value=(pools, True, 32)), mock.patch.object(selective, "load_passages", return_value=passages):
                out = self.command(d, "--model", "llama", "--final", "proposed/hybrid_k32", "--evidence")
            self.assertIn("=== the 40 of 40 questions with short options", out)
            for label in ("chosen option named", "support margin", "named alone", "top re-ranker score", "mean re-ranker score", "closed-book AND named",
                          "closed-book, then support margin", "closed-book, then top score", "do the evidence signals say more than closed-book agreement"):
                self.assertIn(label, out)
            self.assertIn("agrees:", out)
            self.assertIn("differs:", out)
            with mock.patch.object(selective, "load_run_with_contexts", return_value=(questions, "f", {}, {}, {})), \
                    mock.patch.object(selective, "load_pool", return_value=({}, True, 32)), mock.patch.object(selective, "load_passages", return_value={}), \
                    self.assertRaises(SystemExit) as caught:
                self.command(d, "--model", "llama", "--final", "proposed/hybrid_k32", "--evidence")
            self.assertIn("no evidence signal", str(caught.exception))

    def test_the_final_run_is_never_one_of_its_own_voters_and_the_names_use_a_slash_on_every_system(self):
        """On Windows os.path.join gives proposed\\llama_hybrid_k32, which is not the name proposed/llama_hybrid_k32 given with --final: the run then voted for itself."""
        with tempfile.TemporaryDirectory() as d:
            self.make_tree(d)
            closed, voters = selective.discover(os.path.join(d, "results"), "medqa", "validation", "llama", "proposed/llama_hybrid_k32")
            self.assertEqual(sorted(voters), ["baseline/llama_rag2_k32", "proposed/llama_hybrid_k16", "proposed/llama_hybrid_k8"])
            self.assertTrue(closed.endswith("llama"))
            self.assertTrue(all("\\" not in name for name in voters))
            _, others = selective.discover(os.path.join(d, "results"), "medqa", "validation", "llama", "baseline/llama_rag2_k32")
            self.assertIn("proposed/llama_hybrid_k32", others)
            self.assertNotIn("baseline/llama_rag2_k32", others)

    def test_the_command_stops_on_a_missing_final_run_a_bad_name_and_a_model_without_other_runs(self):
        with tempfile.TemporaryDirectory() as d:
            self.make_tree(d, drop_final=True)
            with self.assertRaises(SystemExit) as caught:
                self.command(d, "--model", "llama", "--final", "proposed/hybrid_k32")
            self.assertIn("is not there", str(caught.exception))
            with self.assertRaises(SystemExit) as caught:
                self.command(d, "--model", "llama", "--final", "hybrid_k32")
            self.assertIn("<system>/<run>", str(caught.exception))
            with self.assertRaises(SystemExit):
                self.command(d, "--model", "gpt", "--final", "proposed/hybrid_k32")


class SelectionCheckTests(RunFixtures, unittest.TestCase):
    """src/evaluation/selection.py: the groups, the two ways of choosing from them and the command, by hand on the keyword encoder of the cluster tests (a text's
    vector has a 1 for each drug name it holds)."""
    OPTIONS = {f"q{i}": ("Aspirin", "Warfarin", "Heparin", "Statin") for i in range(1, 7)}
    ANSWERS = {"q1": "A", "q2": "B", "q3": "C", "q4": "D", "q5": "A", "q6": "B"}
    PASSAGES = {"c1": "Aspirin is the first line.", "c2": "Warfarin is for valves.", "c3": "Nothing useful here.", "c4": "Heparin is given in the acute phase.",
                "c5": "Statin lowers cholesterol.", "c6": "Aspirin dosing.", "c8": "Warfarin or aspirin?"}          # c8 names two options and is equally close to both
    POOLS = {"q1": ["c6", "c1", "c2", "c4"], "q2": ["c1", "c6", "c2"], "q3": ["c1", "c6", "c4"], "q4": ["c3", "c5"], "q5": ["c3", "c2", "c5", "c1"], "q6": ["c8", "c3", "c1", "c4"]}
    WORDS = ("aspirin", "warfarin", "heparin", "statin")

    def encode(self, batch):
        return [[1.0 if word in text.lower() else 0.0 for word in self.WORDS] + [0.001] for text in batch]

    def test_the_passages_go_to_their_closest_option_and_a_tie_belongs_to_none(self):
        hits = [{"id": i} for i in ("a1", "t", "b1", "a2")]
        rows = [[0.9, 0.1], [0.5, 0.5], [0.1, 0.9], [0.8, 0.2]]
        self.assertEqual(selection.option_groups(hits, rows), ({0: ["a1", "a2"], 1: ["b1"]}, ["t"]))

    def test_equal_slots_take_turns_and_the_floor_keeps_the_best_of_each_option_before_the_rest(self):
        hits = [{"id": i} for i in ("a1", "a2", "a3", "b1", "c1")]
        rows = [[0.9, 0.1, 0.1]] * 3 + [[0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]
        self.assertEqual(selection.equal_slots(hits, rows, 3), ["a1", "b1", "c1"])                    # one from each option
        self.assertEqual(selection.equal_slots(hits, rows, 5), ["a1", "b1", "c1", "a2", "a3"])         # the large option goes on when the others are empty
        self.assertEqual(selection.floor_slots(hits, rows, 3, 2), ["a1", "a2", "b1"])                  # the pool's order within the best two of each, cut at k
        self.assertEqual(selection.floor_slots(hits, rows, 4, 2), ["a1", "a2", "b1", "c1"])
        self.assertEqual(selection.floor_slots(hits, rows, 5, 1), ["a1", "b1", "c1", "a2", "a3"])      # the rest in the pool's order
        tied = [{"id": i} for i in ("a1", "t", "b1")]
        tied_rows = [[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]]
        self.assertEqual((selection.equal_slots(tied, tied_rows, 3), selection.equal_slots(tied, tied_rows, 2)), (["a1", "b1", "t"], ["a1", "b1"]))

    def test_named_figures_are_the_right_option_and_the_share_of_the_wrong_options(self):
        q = self.question("q6")                       # right: Warfarin; wrong: Aspirin, Heparin, Statin
        self.assertEqual(selection.named_figures(q, ["c8", "c4"], self.PASSAGES), (True, 2 / 3))          # c8 names Warfarin and Aspirin, c4 Heparin
        self.assertEqual(selection.named_figures(q, ["c3"], self.PASSAGES), (False, 0.0))

    def check(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(selection, "load_pool", return_value=({i: [{"id": c} for c in ids] for i, ids in self.POOLS.items()}, True, 4)), \
                mock.patch.object(selection, "load_passages", return_value=dict(self.PASSAGES)), mock.patch.object(selection, "load_text_encoder", return_value=self.encode), \
                mock.patch("sys.stdout", out):
            selection.selection_check_main([*args, "--batch-size", "3", "--data", os.path.join(d, "data")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def make(self, d):
        write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
        return self.make_run(d, "rag", "baseline", {q: "A" for q in self.ANSWERS}, {i: ids[:2] for i, ids in self.POOLS.items()}, retrieval={"method": "medcpt.baseline+filter", "k": 2})

    def test_the_command_compares_the_prompts_by_how_often_they_name_the_right_option(self):
        with tempfile.TemporaryDirectory() as d:
            lines = self.check("--run", self.make(d), "--floor", "1", d=d)
        row = lambda start: [line for line in lines if line.startswith(start)][0]          # noqa: E731
        self.assertIn("6 checkable questions; prompts of k = 2; the saved pool holds 3.3 passages per question", lines[0])
        # the run's own passages (the first two of each pool) name the right option for q1, q4, q6; the wrong options' share is 0, 1/3, 1/3, 0, 1/3, 1/3
        self.assertTrue(row("the run's own").startswith("the run's own passages (k = 2) 2.0 50.0% 22.2% +27.8% ["), row("the run's own"))
        self.assertTrue(row("best 2 of the whole pool").startswith("best 2 of the whole pool by score 2.0 50.0% 22.2% +27.8% ["))
        for name in ("equal slots per option (option)", "equal slots per option (question+option)", "at least 1 per option, then by score (option)",
                     "at least 1 per option, then by score (question+option)"):       # q2 and q3 are recovered, q6 is dropped: 4 of 6; the wrong options' share rises to 7/18
            self.assertTrue(row(name).startswith(f"{name} 2.0 66.7% 38.9% +27.8% ["), row(name))
        self.assertTrue(row("the whole saved pool").startswith("the whole saved pool (the ceiling) 3.3 100.0% 44.4% +55.6% ["))
        low, high = metrics.newcombe_paired(2, 2, 1, 1)
        for name in ("equal slots per option (option)", "at least 1 per option, then by score (question+option)"):
            self.assertIn(f"{name} 2 1 +16.7% [{low:+.1%}, {high:+.1%}] 1.0000 1.0000", [line for line in lines if line.startswith(name)][-1])
        same = metrics.newcombe_paired(3, 0, 0, 3)
        self.assertIn(f"best 2 of the whole pool by score 0 0 +0.0% [{same[0]:+.1%}, {same[1]:+.1%}] 1.0000 1.0000", [line for line in lines if line.startswith("best 2")][-1])

    def test_a_run_without_passages_and_a_zero_count_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in self.ANSWERS], "validation")
            none = self.make_run(d, "nr", "no_retrieval", {"q1": "A"})
            ok = self.make_run(d, "ok", "baseline", {"q1": "A"}, {"q1": ["c1"]}, retrieval={"method": "medcpt", "k": 2})
            for args, word in ((("--run", none), "without retrieval"), (("--run", ok, "--k", "0"), "at least 1"), (("--run", ok, "--floor", "0"), "at least 1")):
                with self.assertRaises(SystemExit) as caught:
                    self.check(*args, d=d)
                self.assertIn(word, str(caught.exception))


class TopicClusterTests(unittest.TestCase):
    """src/retrieval/topics.py and src/evaluation/expansion.py: the clusters of the corpus and the check of what they add, on the fake library of the search tests and a
    brute-force oracle written another way (plain Python over the saved vectors)."""
    OPTIONS = {f"q{i}": ("Aspirin", "Insulin", "Fever", "Guideline") for i in range(1, 5)}
    ANSWERS = {"q1": "A", "q2": "B", "q3": "C", "q4": "D"}
    IDS = [c["id"] for c in SEARCH_CHUNKS]
    PROMPTS = {"q1": ["cpg-g-00000", "cpg-g-00001"], "q2": ["textbook-a-00000", "pubmed-1-00000"], "q3": ["textbook-a-00001", "cpg-g-00000"], "q4": ["pmc-PMC1-00000", "textbook-a-00002"]}
    POOLS = {q: [{"id": c} for c in ids] for q, ids in {"q1": ["cpg-g-00000", "cpg-g-00001", "textbook-a-00000", "textbook-a-00002"], "q2": ["textbook-a-00000", "pubmed-1-00000", "pmc-PMC1-00000"],
                                                         "q3": ["textbook-a-00001", "cpg-g-00000", "pubmed-1-00000", "pmc-PMC1-00000", "cpg-g-00001"], "q4": ["pmc-PMC1-00000", "textbook-a-00002", "cpg-g-00001"]}.items()}

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = self.dir.name
        self.d = os.path.join(self.root, "data")
        write_corpus(self.d, SEARCH_CORPUS)
        build_fake_index(self.d)

    def tearDown(self):
        self.dir.cleanup()

    def test_the_centres_separate_two_clear_groups_and_the_members_of_a_cluster_are_listed_by_row(self):
        import numpy as np
        from src.retrieval import topics
        sample = topics.unit_rows(np.array([[1, .1, 0], [0, 1, .1], [1, 0, .1], [.1, 1, 0], [1, .05, .05], [0, 1, .05]], np.float32))        # the two groups alternate
        centroids, changed = topics.spherical_kmeans(sample, 2, 6, 0)
        labels = topics.closest(sample, centroids)
        self.assertEqual((len(set(labels[0::2])), len(set(labels[1::2])), labels[0] != labels[1], changed), (1, 1, True, 0.0))
        along = centroids @ np.array([1, 0, 0], np.float32)
        self.assertTrue(along.max() > 0.99 and along.min() < 0.2)                                                      # one centre lies on each group
        self.assertAlmostEqual(float(np.linalg.norm(centroids[0])), 1.0, places=5)
        order, bounds = topics.members(np.array([1, 0, 1, 0, 2], np.int32), 3)
        self.assertEqual((order.tolist(), bounds.tolist()), ([1, 3, 0, 2, 4], [0, 2, 4, 5]))
        with self.assertRaises(SystemExit):
            topics.spherical_kmeans(sample, 7, 1, 0)

    def make_clusters(self, *extra):
        from src.retrieval import topics
        return topics.cluster_corpus_main(["--data", self.d, "--k", "2", "--sample", "7", "--iterations", "6", *extra])

    def test_the_command_clusters_every_chunk_once_and_does_not_repeat_itself_or_mix_settings(self):
        import numpy as np
        from src.retrieval import topics
        self.make_clusters()
        centroids, assignments, manifest = topics.load_clusters(self.d, 2)
        folder = topics.cluster_folder(self.d, 2)
        self.assertEqual((centroids.shape, assignments.shape, set(assignments.tolist()) <= {0, 1}), ((2, 3), (7,), True))
        self.assertEqual((manifest["rows"], sum(np.bincount(assignments, minlength=2)), manifest["k"]), (7, 7, 2))
        before = {n: utils.file_sha256(os.path.join(folder, n)) for n in ("centroids.npy", "assignments.npy", "manifest.json")}
        with logs_of(self, "cluster-corpus") as logs:
            self.make_clusters()
        self.assertTrue(any("already made" in line for line in logs.output))
        self.assertEqual({n: utils.file_sha256(os.path.join(folder, n)) for n in before}, before)
        with self.assertRaises(SystemExit) as caught:
            topics.cluster_corpus_main(["--data", self.d, "--k", "2", "--sample", "7", "--iterations", "3"])             # other settings: refused, not mixed
        self.assertIn("other settings", str(caught.exception))
        os.remove(os.path.join(folder, "assignments.npy"))                                                                    # a file lost: the job is made again, not called finished
        self.make_clusters()
        self.assertTrue(os.path.isfile(os.path.join(folder, "assignments.npy")))
        self.make_clusters("--restart")
        with self.assertRaises(SystemExit) as caught:
            topics.load_clusters(self.d, 5)
        self.assertIn("cluster-corpus", str(caught.exception))
        manifest_path = os.path.join(folder, "manifest.json")
        manifest = read_json(manifest_path)
        write_json(manifest_path, {**manifest, "index_sha256": {n: "0" * 64 for n in manifest["index_sha256"]}})                  # made from another index
        with self.assertRaises(SystemExit) as caught:
            topics.load_clusters(self.d, 2)
        self.assertIn("another index", str(caught.exception))
        with self.assertRaises(SystemExit):
            topics.cluster_corpus_main(["--data", self.d, "--k", "9", "--sample", "7"])                                 # more clusters than chunks

    def test_the_nearest_members_are_taken_by_inner_product_leaving_out_what_is_in_the_prompt(self):
        import numpy as np
        from src.evaluation import expansion
        from src.retrieval import topics
        matrix = np.array([[1, 0], [.9, .1], [0, 1], [.1, .9], [.5, .5], [.8, .2], [.9, .1]], np.float32)
        assignments = np.array([0, 0, 1, 1, 2, 0, 0], np.int32)
        order, bounds = topics.members(assignments, 3)
        v = np.array([1, 0], np.float32)
        self.assertEqual(expansion.expand_in_clusters(matrix, v, [0], order, bounds, {0}, 2), [1, 6])                    # rows 1 and 6 tie: the lower row first
        self.assertEqual(expansion.expand_in_clusters(matrix, v, [0], order, bounds, {0, 1}, 5), [6, 5])                 # the prompt's rows are never added
        self.assertEqual(expansion.expand_in_clusters(matrix, v, [1, 2], order, bounds, set(), 2), [4, 3])
        self.assertEqual(expansion.expand_in_clusters(matrix, v, [], order, bounds, set(), 2), [])
        self.assertEqual(expansion.main_clusters(assignments, [0, 1, 2, 5], 2), [0, 1])                                  # cluster 0 holds three of them, cluster 1 one
        self.assertEqual(expansion.main_clusters(assignments, [2, 4], 2), [1, 2])                                        # a tie: the lower cluster first
        self.assertEqual(expansion.feedback_vector(matrix, [0, 2]).tolist(), [.5, .5])

    def oracle(self, rows_of_prompt, assignments, matrix, add, used):
        """The three added lists of one question by the definition, with plain Python and no numpy (each: chunk ids)."""
        mean = [sum(matrix[r][j] for r in rows_of_prompt) / len(rows_of_prompt) for j in range(3)]
        score = lambda r: sum(a * b for a, b in zip(matrix[r], mean, strict=True))          # noqa: E731
        taken = set(rows_of_prompt)
        whole = [r for r in sorted(range(len(matrix)), key=lambda r: (-score(r), r)) if r not in taken][:add]
        counts = {}
        for r in rows_of_prompt:
            counts[assignments[r]] = counts.get(assignments[r], 0) + 1
        main = [c for c, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))][:used]
        inside = [r for r in sorted((r for r in range(len(matrix)) if assignments[r] in main), key=lambda r: (-score(r), r)) if r not in taken][:add]
        return [self.IDS[r] for r in whole], [self.IDS[r] for r in inside]

    ASSIGNED = [1, 1, 1, 0, 1, 0, 0]               # clusters written by hand, so that for every question the nearest chunks of the whole library and of its main cluster differ

    def write_clusters(self):
        import numpy as np
        from src.retrieval import topics
        _, section = retriever.committed_index(self.d, "medcpt")
        folder = topics.cluster_folder(self.d, 2)
        os.makedirs(folder)
        np.save(os.path.join(folder, "centroids.npy"), np.zeros((2, 3), np.float32))
        np.save(os.path.join(folder, "assignments.npy"), np.array(self.ASSIGNED, np.int32))
        write_json(os.path.join(folder, "manifest.json"), {"k": 2, "index_sha256": {n: f["sha256"] for n, f in section["files"].items()}, "rows": 7,
                                                           "cluster_sizes": {"smallest": 3, "median": 3.5, "largest": 4, "empty": 0}})

    def test_the_command_adds_what_the_oracle_adds_and_counts_the_right_option_named_in_each_way(self):
        import numpy as np
        write_questions(self.d, "second", [{"id": q, "question": "Which one?", "options": dict(zip("ABCD", self.OPTIONS[q], strict=True)), "answer": a}
                                           for q, a in self.ANSWERS.items()], "validation")
        run = self.make_run_at("rag", {q: "A" for q in self.ANSWERS})
        self.write_clusters()
        matrix = np.load(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy")).astype(float).tolist()
        row = {c: i for i, c in enumerate(self.IDS)}
        asked, out = [], io.StringIO()
        original = expansion.named_figures

        def record(question, ids, passages):
            asked.append((question["id"], list(ids)))
            return original(question, ids, passages)
        with mock.patch.object(expansion, "load_pool", return_value=(self.POOLS, True, 4)), mock.patch.object(expansion, "named_figures", record), mock.patch("sys.stdout", out):
            expansion.expansion_check_main(["--run", run, "--clusters", "2", "--add", "2", "--clusters-used", "1", "--data", self.d])
        lines = [" ".join(line.split()) for line in out.getvalue().splitlines()]
        texts = {c["id"]: c["text"] for c in SEARCH_CHUNKS}
        expected = {name: [] for name in ("own", "pool", "feedback", "clusters", "ceiling")}
        for q, answer in self.ANSWERS.items():
            prompt = self.PROMPTS[q]
            whole, inside = self.oracle([row[c] for c in prompt], self.ASSIGNED, matrix, 2, 1)
            pool = [h["id"] for h in self.POOLS[q] if h["id"] not in prompt]
            expected["own"].append((q, prompt))
            expected["pool"].append((q, prompt + pool[:2]))
            expected["feedback"].append((q, prompt + whole))
            expected["clusters"].append((q, prompt + inside))
            expected["ceiling"].append((q, prompt + pool))
        self.assertEqual(asked, [pair for name in expected for pair in expected[name]])                    # every way chose the passages the oracle chose
        self.assertNotEqual(expected["feedback"], expected["clusters"])
        for label, name in (("the run's own passages", "own"), ("+ 2 next of the saved pool", "pool"), ("+ 2 by feedback in the whole library", "feedback"),
                            ("+ 2 by feedback in the 1 main clusters", "clusters")):
            named = [any(evaluate.names_option(texts[i], self.OPTIONS[q]["ABCD".index(self.ANSWERS[q])]) for i in ids) for q, ids in expected[name]]
            line = [line for line in lines if line.startswith(label)][0]
            self.assertEqual(line.split()[-5], f"{100 * sum(named) / 4:.1f}%", line)                         # the right option named, as a share of the 4 questions
        self.assertIn("are lost", "\n".join(lines))

    def make_run_at(self, name, answers):
        return EvidenceFunnelTests.make_run(self, self.root, name, "baseline", answers, self.PROMPTS, retrieval={"method": "medcpt.baseline+filter", "k": 2})

    def test_a_run_without_passages_missing_clusters_and_a_zero_count_are_refused(self):
        write_questions(self.d, "second", [{"id": q, "question": "Which one?", "options": dict(zip("ABCD", self.OPTIONS[q], strict=True)), "answer": a}
                                           for q, a in self.ANSWERS.items()], "validation")
        none = EvidenceFunnelTests.make_run(self, self.root, "nr", "no_retrieval", {"q1": "A"})
        run = self.make_run_at("rag", {q: "A" for q in self.ANSWERS})
        for args, word in ((("--run", none), "without retrieval"), (("--run", run, "--add", "0"), "at least 1"), (("--run", run, "--clusters", "2"), "cluster-corpus")):
            with mock.patch.object(expansion, "load_pool", return_value=(self.POOLS, True, 4)), self.assertRaises(SystemExit) as caught:
                expansion.expansion_check_main([*args, "--data", self.d])
            self.assertIn(word, str(caught.exception))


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
