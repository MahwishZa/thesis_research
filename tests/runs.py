"""Tests of src/runs.py, src/pipelines/, src/models/, src/utils.py, src/main.py and src/evaluation/: the run loop and the system commands, the OpenRouter client, the shared helpers, accuracy, comparisons, Hit@k and duplicates. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
import contextlib
import hashlib
import http.client
import io
import json
import math
import os
import re
import ssl
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

from src import main
from src.retrieval import indexer
from src import utils
from src.utils import (
    file_sha256,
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
from src.evaluation import evaluate, metrics, statistics
from src.models import model
from src.pipelines import no_retrieval, proposed
from src.pipelines import standard
from src import runs as runner


def run_closed(*args, **kwargs):
    """runner.run with the closed-book prompt, as the closed command uses it."""
    return runner.run(*args, make_prompt=runner.answer_prompt, **kwargs)


class RunnerTests(unittest.TestCase):

    def test_answers_whose_run_json_is_gone_are_never_mixed_with_new_ones(self):
        questions = [{"id": f"q{i}", "question": "Q", "options": {"A": "x"}, "answer": "A"} for i in range(2)]
        with tempfile.TemporaryDirectory() as d:
            ask = lambda text: {"text": "Answer: A"}      # noqa: E731
            run_closed(questions, ask, d, {"model": "m", "dataset": "d"}, limit=1)
            os.remove(os.path.join(d, "run.json"))
            with self.assertRaises(SystemExit) as stop:
                run_closed(questions, ask, d, {"model": "other", "dataset": "d"})
            self.assertIn("run.json", str(stop.exception))
            self.assertEqual(len(read_jsonl(os.path.join(d, "predictions.jsonl"))), 1)
            self.assertFalse(os.path.exists(os.path.join(d, utils.LOCK_FILE)))

    def test_a_run_without_a_prompt_function_is_refused_before_anything_is_asked(self):
        asked = []
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            runner.run([{"id": "q", "question": "Q", "options": {"A": "x"}, "answer": "A"}], asked.append, d, {"model": "m", "dataset": "d"})
        self.assertEqual(asked, [])


class RunTests(unittest.TestCase):
    questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]
    settings = {"system": "no_retrieval", "dataset": "medqa", "model": "fake", "prompt": runner.PROMPT_NAME}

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
            lock = os.path.join(d, utils.LOCK_FILE)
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
            self.assertIn("another command", str(stop.exception))
            self.assertEqual(calls, [])
            old = time.time() - utils.LOCK_SECONDS - 5                 # a killed run's lock goes stale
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


@NEEDS_NUMPY
class RagCommandTests(Library):
    def setUp(self):
        super().setUp()
        self.sent = []
        self.retrieve("--k", "3")
        self.passage = {c["id"]: c["text"] for c in SEARCH_CHUNKS}

    def retrieve(self, *args):
        search(self.d, "--method", "medcpt.opt", *args)

    def command(self, *args):
        class Recording(FakeClient):
            def ask(client, text):
                self.sent.append(text)
                return FakeClient.ask(client, text)
        with mock.patch.object(model, "Client", Recording), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt.opt", "--data", self.d,
                                                   "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file", *args])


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


    def test_a_dry_run_fits_on_the_screen_and_says_what_the_run_will_cost(self):
        long = {i: text + " word" * 200 + " LAST" for i, text in self.passage.items()}
        with mock.patch.object(runner, "load_passages", return_value=long):
            shown = []
            for extra in ((), ("--full-prompt",)):
                with logs_of(self, "standard") as logs:
                    self.command("--k", "2", "--dry-run", *extra)
                shown.append("\n".join(logs.output))
        self.assertNotIn("LAST", shown[0])
        self.assertIn("LAST", shown[1])
        for text in shown:
            self.assertIn("estimated cost $", text)
            self.assertEqual(text.count("Here is the question"), text.count(f"Here is the question: {SEARCH_QUERIES[0]}"))      # one prompt, the first
        self.assertEqual(self.sent, [])
        tokens, cost = runner.estimated_cost("llama-3.1-8b-instruct", 4_708_893, 1272)          # the finished llama/proposed/32 cost 0.152 dollars for its answers
        self.assertAlmostEqual(tokens, 6_592_450, delta=1)
        self.assertAlmostEqual(cost, 0.152, places=3)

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
        write_json(os.path.join(results, "protocol.json"), {"test": {"runs": [{"config_sha256": "0" * 64}]}})
        with self.assertRaises(SystemExit):                                                    # this configuration is not frozen
            self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(self.sent, [])
        write_json(os.path.join(results, "protocol.json"), {"test": {"status": "plan", "runs": []}})
        with self.assertRaises(SystemExit):                                                    # freezing is a dry run of the test split, never a paid step
            self.command("--split", "test", "--k", "2", "--freeze", "--allow-paid")
        with self.assertRaises(SystemExit):
            self.command("--k", "2", "--dry-run", "--freeze")
        for _ in range(2):                                                                     # freezing twice changes nothing
            self.command("--split", "test", "--k", "2", "--dry-run", "--freeze")
        plan = read_json(os.path.join(results, "protocol.json"))["test"]
        self.assertEqual((plan["status"], [(r["system"], r["split"], r["config_sha256"]) for r in plan["runs"]]), ("plan", [("standard", "test", frozen)]))
        with self.assertRaises(SystemExit) as stop:                                            # one configuration per system and model: the test split never chooses
            self.command("--split", "test", "--k", "3", "--dry-run", "--freeze")
        self.assertIn("only one may see the test split", str(stop.exception))
        settings = {"system": "standard", "dataset": "medqa", "split": "test", "model": "llama-3.1-8b-instruct", "model_settings": {}, "questions_sha256": "q", "retrieval": {"method": "medcpt.opt", "k": 2}}
        runner.freeze(results, {**settings, "control": "the passages of another question"})      # the control is another system: it has a configuration of its own
        self.assertEqual([r["search"] for r in read_json(os.path.join(results, "protocol.json"))["test"]["runs"]], ["standard", "random-passages"])
        with self.assertRaises(SystemExit):                                                    # another k is another configuration
            self.command("--split", "test", "--k", "3", "--allow-paid")
        self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(len(self.sent), 6)
        with self.assertRaises(SystemExit):                                                    # a completed test run is never repeated
            self.command("--split", "test", "--k", "2", "--allow-paid")
        self.assertEqual(len(self.sent), 6)
        folder = os.path.join(results, "test", "llama", "standard", "2-passages")
        self.assertEqual(len(read_jsonl(os.path.join(folder, "predictions.jsonl"))), 6)
        self.assertEqual([(r["split"], r["status"], r["config_sha256"]) for r in read_jsonl(os.path.join(results, "experiments.jsonl"))],
                         [("test", "complete", frozen)])


    def test_every_system_reads_with_the_one_study_rule_which_is_recorded_and_applied_again_by_evaluate(self):
        class Doubled(FakeClient):
            def ask(self, text):
                return {**FakeClient.ask(self, text), "text": "Reasoning.\nFinal answer: Answer: A"}
        results = os.path.join(self.d, "results")
        def rag(*extra):
            with mock.patch.object(model, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
                standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt.opt", "--k", "2", "--allow-paid", "--data", self.d,
                                                "--results", results, "--env-file", "no-such-file", *extra])
        rag()
        folder = os.path.join(results, "validation", "llama", "standard", "2-passages")
        with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["answer_rule_at_run"], runner.STUDY_RULE)
        self.assertEqual(runner.STUDY_RULE, "standard")
        self.assertTrue(all(p["valid"] and p["pred"] == "A" for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))))
        with mock.patch.object(model, "Client", Doubled), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):    # closed-book: the same rule
            no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--allow-paid", "--data", self.d, "--results", results, "--env-file", "no-such-file"])
        closed_folder = os.path.join(results, "validation", "llama", "no-retrieval")
        self.assertTrue(all(p["valid"] for p in read_jsonl(os.path.join(closed_folder, "predictions.jsonl"))))
        for run in (folder, closed_folder):
            self.assertEqual(evaluate.evaluate_folder(run, self.d)["accuracy"], 1.0)                    # the study rule (written)
        with mock.patch.object(evaluate, "parse_answer", lambda text, letters: None):                    # evaluate reads the saved replies again, never the saved letters
            self.assertEqual(evaluate.evaluate_folder(folder, self.d)["accuracy"], 0.0)
            [row] = evaluate.compare_pairs([(folder, closed_folder)], self.d)
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (0.0, 0.0))
        [row] = evaluate.compare_pairs([(folder, closed_folder)], self.d)
        self.assertEqual((row["accuracy_a"], row["accuracy_b"]), (1.0, 1.0))
        report = evaluate.evaluate_folder(folder, self.d)                                                # the saved replies never changed
        self.assertEqual((report["accuracy"], report["answer_rule"]), (1.0, runner.STUDY_RULE))
        rag("--limit", "1")                                                                              # a finished run is not asked again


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
        self.assertFalse(os.path.exists(os.path.join(self.d, "results", "validation", "llama", "standard")))
        os.remove(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy"))
        self.command("--k", "2", "--allow-paid")                                               # an answer run needs the saved search, not the vectors


    def test_each_check_of_the_search_results_stops_the_command_on_its_own(self):
        retrieval = os.path.join(self.d, "processed", "retrieval", "medqa", "options")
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

    def test_the_reply_is_read_and_errors_are_told_apart(self):
        r = model.chat_reply({"model": "m", "provider": "p", "choices": [{"message": {"content": "Answer: A"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
        self.assertEqual(r, {"text": "Answer: A", "finish_reason": "stop", "served_by": "m@p", "tokens_in": 7, "tokens_out": 3})
        self.assertNotIn("logprobs", model.chat_request(model.MODELS["llama-3.1-8b-instruct"], "q"))
        with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "k"}):
            self.assertEqual(model.Client("llama-3.1-8b-instruct").cfg["route"], ["deepinfra/fp8"])
            self.assertEqual(model.MODELS["llama-3.1-8b-instruct"]["route"], ["deepinfra/fp8"])               # the pinned host itself is never changed
        with self.assertRaises(model.Refused):
            model.chat_reply({"error": {"message": "Your input was flagged"}})
        with self.assertRaises(model.ApiError):
            model.chat_reply({"error": {"message": "Insufficient credits"}})

    def test_a_busy_server_is_retried_and_other_errors_stop_at_once(self):
        busy = urllib.error.HTTPError("u", 429, "busy", {"Retry-After": "0"}, io.BytesIO(b"busy"))
        good = mock.MagicMock()
        good.__enter__.return_value.read.return_value = b'{"choices": [1]}'
        log = mock.MagicMock()
        with mock.patch("urllib.request.urlopen", side_effect=[busy, good]), mock.patch("time.sleep"):
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}, log=log), {"choices": [1]})
        self.assertIn("HTTP 429", log.warning.call_args[0][0])                            # the retry message says why the call failed
        html = mock.MagicMock()
        html.__enter__.return_value.read.return_value = b"<html>gateway</html>"
        cut = mock.MagicMock()
        cut.__enter__.return_value.read.side_effect = http.client.IncompleteRead(b"x")
        with mock.patch("urllib.request.urlopen", side_effect=[html, cut, good]), mock.patch("time.sleep") as slept:
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), {"choices": [1]})       # a non-JSON and a cut reply are retried
            self.assertEqual(slept.call_count, 2)
        bad = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key"))
        with mock.patch("urllib.request.urlopen", side_effect=[bad]), self.assertRaises(model.ApiError):
            model.post_json("https://example.invalid/x", {}, {})
        flagged = urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO(b"input was flagged by moderation"))
        with mock.patch("urllib.request.urlopen", side_effect=[flagged]), self.assertRaises(model.Refused):
            model.post_json("https://example.invalid/x", {}, {})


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
            {"provider": "HostA", "tag": "hosta/bf16", "quantization": "bf16", "usd_per_million_in": 0.1, "usd_per_million_out": 0.3, "context": 262144, "seed": True},
            {"provider": "HostB", "tag": None, "quantization": "fp8", "usd_per_million_in": 0.08, "usd_per_million_out": None, "context": None, "seed": False}])
        self.assertEqual(model.endpoint_rows({}), [])

    def test_the_search_lists_every_model_whose_id_or_name_matches_in_any_case(self):
        listing = {"data": [{"id": "meta-llama/llama-3.1-8b-instruct", "name": "Meta: Llama 3.1 8B Instruct", "pricing": {"prompt": "0.00000002"}},
                            {"id": "x/other", "name": "Llama-3 based model"}, {"id": "openai/gpt-4o", "name": "GPT-4o"}]}
        self.assertEqual([r["id"] for r in model.search_rows(listing, "LLAMA-3")], ["meta-llama/llama-3.1-8b-instruct", "x/other"])
        self.assertEqual(model.search_rows(listing, "llama-3.1")[0]["usd_per_million_in"], 0.02)
        self.assertEqual(model.search_rows(listing, "claude"), [])


class OpenPaidClientTests(unittest.TestCase):

    def test_lines_of_the_env_file_that_are_not_name_value_are_reported_not_hidden(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            write_text(path, "OPENROUTER_API_KEY=k\nnot a setting\n")
            log = mock.Mock()
            with mock.patch.dict(os.environ, {}, clear=True):
                model.open_paid_client("llama-3.1-8b-instruct", True, path, log)
        self.assertIn("2", log.warning.call_args[0][0])


class RecoveryTests(unittest.TestCase):
    """Interrupted work recovers: the run lock, the settings check, a partial download the server cannot continue, Ctrl+C."""

    def test_the_lock_is_taken_in_one_step_and_a_stale_one_is_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            lock = os.path.join(d, utils.LOCK_FILE)
            utils.take_lock(d)
            with self.assertRaises(SystemExit):
                utils.take_lock(d)
            old = time.time() - utils.LOCK_SECONDS - 5
            os.utime(lock, (old, old))
            utils.take_lock(d)
            self.assertLess(time.time() - os.path.getmtime(lock), 60)

    def test_the_lock_stays_fresh_while_one_answer_is_awaited(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(utils, "HEARTBEAT_SECONDS", 0.05):
            lock, ages = os.path.join(d, utils.LOCK_FILE), []

            def ask(text):
                old = time.time() - utils.LOCK_SECONDS - 5
                os.utime(lock, (old, old))
                time.sleep(0.5)                                   # the host is slow: no answer arrives to touch the lock
                ages.append(time.time() - os.path.getmtime(lock))
                return {"text": "Answer: A"}
            run_closed(RunTests.questions[:1], ask, d, RunTests.settings)
            self.assertLess(ages[0], 60)

    def test_a_command_on_a_folder_being_written_leaves_the_half_written_line_of_the_other_run_alone(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "predictions.jsonl")
            write_text(path, '{"id": "q0"}\n{"id": "q1", "raw_output": "the other run is wri')
            utils.take_lock(d)
            before = Path(path).read_bytes()
            with self.assertRaises(SystemExit):
                run_closed(RunTests.questions, None, d, RunTests.settings)
            self.assertEqual(Path(path).read_bytes(), before)
            self.assertTrue(os.path.exists(os.path.join(d, utils.LOCK_FILE)))       # the other run's lock stays

    def test_answers_already_on_their_way_are_saved_when_the_run_is_interrupted(self):
        for error in (KeyboardInterrupt, RuntimeError):
            with self.subTest(error=error.__name__), tempfile.TemporaryDirectory() as d:
                def ask(text, error=error):
                    if "question: Q0" in text:
                        time.sleep(0.05)
                        raise error
                    time.sleep(0.3)                                 # still being answered when Q0 fails
                    return {"text": "Answer: A"}
                with self.assertRaises(error):
                    run_closed(RunTests.questions, ask, d, RunTests.settings, workers=3)
                self.assertEqual(sorted(r["id"] for r in read_jsonl(os.path.join(d, "predictions.jsonl"))), ["q1", "q2"])
                self.assertEqual(read_json(os.path.join(d, "run.json"))["status"], "stopped")
                self.assertFalse(os.path.exists(os.path.join(d, utils.LOCK_FILE)))

    def test_a_connection_that_breaks_in_any_way_is_retried(self):
        good, broken, unreadable = mock.MagicMock(), mock.MagicMock(), mock.MagicMock()
        good.__enter__.return_value.read.return_value = b'{"choices": [1]}'
        broken.__enter__.return_value.read.side_effect = ssl.SSLError("bad record mac")
        unreadable.read.side_effect = ConnectionResetError("reset")
        busy = urllib.error.HTTPError("u", 503, "busy", {}, unreadable)               # the error text itself cannot be read
        with mock.patch("urllib.request.urlopen", side_effect=[broken, busy, good]), mock.patch("time.sleep"):
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), {"choices": [1]})

    def test_a_torn_line_longer_than_one_block_is_cut_off_whole(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.jsonl")
            Path(path).write_bytes(b'{"i": 0}\n' + b"x" * (5 << 19))
            self.assertEqual((utils.repair_jsonl(path), Path(path).read_bytes()), (5 << 19, b'{"i": 0}\n'))

    def test_a_folder_made_with_a_setting_that_is_no_longer_given_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            ask = lambda text: {"text": "Answer: A"}                        # noqa: E731
            run_closed(RunTests.questions, ask, d, {**RunTests.settings, "control": "x"}, limit=1)
            with self.assertRaises(SystemExit) as stop:
                run_closed(RunTests.questions, ask, d, RunTests.settings)
            self.assertIn("control", str(stop.exception))

    def test_a_partial_download_the_server_cannot_continue_is_downloaded_again(self):
        def reply():
            r = mock.MagicMock()
            r.__enter__.return_value.status, r.__enter__.return_value.headers = 200, {"Content-Length": "5"}
            r.__enter__.return_value.read.side_effect = [b"whole", b""]
            return r
        refused = urllib.error.HTTPError("u", 416, "Range Not Satisfiable", {}, None)
        with tempfile.TemporaryDirectory() as d, mock.patch("time.sleep"):
            path = os.path.join(d, "big.gz")
            with open(path + ".part", "wb") as f:
                f.write(b"whole")                                   # killed after the last byte, before the rename
            with mock.patch("urllib.request.urlopen", side_effect=[refused, reply()]):
                utils.fetch("https://example.invalid/big.gz", path, resume=True)
            self.assertEqual(sorted(os.listdir(d)), ["big.gz"])

    def test_a_reply_without_an_answer_or_a_reason_is_asked_again_and_never_saved(self):
        self.assertIn("no answer", model.transient_error({"id": "x", "usage": {}}))
        self.assertIsNone(model.transient_error({"choices": [{"message": {"content": "Answer: A"}, "finish_reason": "stop"}]}))

    def test_a_half_written_line_of_the_experiment_record_does_not_swallow_the_next(self):
        with tempfile.TemporaryDirectory() as d:
            record = os.path.join(d, "experiments.jsonl")
            with open(record, "w", encoding="utf-8") as f:
                f.write('{"a": 1}\n{"half')
            runner.record_run(record, {"system": "s"}, d, "complete", 1, 1)
            self.assertEqual([r.get("status") for r in utils.read_jsonl(record)], [None, "complete"])

    def test_a_damaged_line_names_its_file_and_line(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write('{"a": 1}\n{bad}\n')
            with self.assertRaises(SystemExit) as stop:
                utils.read_jsonl(path)
            self.assertIn("x.jsonl, line 2", str(stop.exception))

    def test_an_index_stopped_while_its_header_was_written_starts_again(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "embeddings.npy")
            with open(path, "wb") as f:
                f.write(indexer.npy_header(10, 4)[:20])
            self.assertEqual(indexer.rows_written(path, 10, 4), 0)
            self.assertEqual(indexer.npy_shape(path)[0], (10, 4))

    def test_a_network_failure_ends_with_a_message_and_not_a_traceback(self):
        for failure in (urllib.error.URLError("no route"), urllib.error.HTTPError("u", 404, "Not Found", {}, None), TimeoutError("slow")):
            with self.subTest(failure=failure), mock.patch("src.models.model.models_main", side_effect=failure), mock.patch("builtins.print") as shown:
                self.assertEqual(main.main(["models"]), 1)
                self.assertIn("run the same command again", str(shown.call_args))

    def test_a_large_dataset_file_goes_on_from_its_partial_download(self):
        listing = lambda url: {"sha": "c" * 40, "siblings": [{"rfilename": "big.jsonl"}]}                    # noqa: E731
        whole = b"0123456789"

        def server(request, timeout):
            start = int((request.get_header("Range") or "bytes=0-")[6:-1])
            asked.append(start)
            r = mock.MagicMock()
            r.__enter__.return_value.status, r.__enter__.return_value.headers = 206 if start else 200, {"Content-Length": str(len(whole) - start)}
            r.__enter__.return_value.read.side_effect = [whole[:4], ConnectionResetError("cut")] if not start else [whole[start:], b""]
            return r
        asked = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(utils, "http_json", listing), mock.patch("urllib.request.urlopen", server), mock.patch("time.sleep"):
            pins = {"big": hashlib.sha256(whole).hexdigest()}
            paths, _ = utils.hf_download(d, "a/b", None, "c" * 40, lambda names, commit: {"big": "big.jsonl"}, ["big"], pins, False, mock.MagicMock())
            self.assertEqual((Path(paths["big"]).read_bytes(), asked), (whole, [0, 4]))

    def test_ctrl_c_ends_with_a_message_and_not_a_traceback(self):
        with mock.patch("src.models.model.models_main", side_effect=KeyboardInterrupt), mock.patch("builtins.print") as shown:
            self.assertEqual(main.main(["models"]), 130)
        self.assertIn("run the same command again", str(shown.call_args))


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
    def test_every_option_named_in_the_help_exists(self):
        code = "".join(p.read_text(encoding="utf-8") for p in Path(main.__file__).parent.rglob("*.py"))
        for option in set(re.findall(r"--[a-z][a-z-]+", main.__doc__)) - {"--help"}:
            self.assertIn(f'add_argument("{option}"', code)

    def test_an_unknown_command_is_named_on_stderr_and_the_help_alone_is_not_an_error(self):
        with mock.patch("builtins.print") as shown:
            main.main(["no-such-command"])
        self.assertTrue(any(c.args == ("unknown command 'no-such-command'",) and c.kwargs.get("file") is sys.stderr for c in shown.call_args_list))
        with mock.patch("builtins.print") as shown:
            main.main(["--help"])
        self.assertFalse(any("unknown command" in str(c) for c in shown.call_args_list))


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

    def check(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(evaluate, "load_passages", return_value=self.PASSAGES), mock.patch("sys.stdout", out):
            evaluate.evidence_check_main([*args, "--data", os.path.join(d, "data"), "--out", os.path.join(d, "metrics")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def similarity(self, *args, d):
        texts = sorted(self.OPTIONS["q1"])
        one_hot = lambda batch: [[float(u.lower() in t.lower()) for u in texts] for t in batch]    # noqa: E731    one number per option name: 1 when the text names that option
        out = io.StringIO()
        with mock.patch.object(evaluate, "load_text_encoder", return_value=one_hot), mock.patch("sys.stdout", out):
            evaluate.answer_similarity_main([*args, "--batch-size", "3", "--data", os.path.join(d, "data"), "--out", os.path.join(d, "metrics")])
        return [" ".join(line.split()) for line in out.getvalue().splitlines()]

    def test_the_answer_similarity_gives_median_and_mean_of_the_reply_against_the_right_option_and_a_wilcoxon_test(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(os.path.join(d, "data"), "second", [self.question(q) for q in ("q1", "q2", "q3", "q4")], "validation")
            first = self.make_run(d, "rag1", "baseline", {"q1": "A", "q2": "B", "q3": "A", "q4": "A"})
            second = self.make_run(d, "rag2", "proposed", {"q1": "A", "q2": "B", "q3": "C", "q4": "A"})
            replies = {"rag1": {"q1": "It is Aspirin.", "q2": "It is Warfarin.", "q3": "Aspirin", "q4": "Aspirin"},                        # q1 q2 name the right option, q3 q4 the wrong one
                       "rag2": {"q1": "It is Aspirin.", "q2": "It is Warfarin.", "q3": "It is Heparin.", "q4": "Aspirin and Statin"}}  # q3 right, q4 names the wrong option and another
            for name, folder in (("rag1", first), ("rag2", second)):
                rows = read_jsonl(os.path.join(folder, "predictions.jsonl"))
                write_jsonl(os.path.join(folder, "predictions.jsonl"), [{**r, "raw_output": replies[name][r["id"]]} for r in rows])
            lines = self.similarity("--run", first, "--run", second, d=d)
            cells = {line.split()[0].rsplit("/", 1)[-1]: line.split()[1:3] for line in lines if line.split()[0].endswith(("rag1", "rag2"))}
            # the stand-in encoder counts the option names in a text: the cosine of a reply to the right option is 1 when the reply names only that option
            self.assertEqual(cells["rag1"], ["50.00%", "50.00%"])
            self.assertEqual(cells["rag2"], ["100.00%", "92.68%"])                                    # 1, 1, 1 and 0.707 for q4 (it names the right option and another)
            self.assertIn("2 questions differ, W+ 3.0, W- 0.0, p 0.5000", [line for line in lines if "Wilcoxon" in line][0])
            self.assertFalse([line for line in lines if "Jaccard" in line or "Jaro" in line])
            kept = read_json(os.path.join(d, "metrics", "similarity.json"))               # and the figures are kept in a file
            self.assertEqual([kept[f.replace("\\", "/")]["median"] for f in (first, second)], [0.5, 1.0])
            self.assertEqual((kept[second.replace("\\", "/")]["wilcoxon"]["against"], kept[second.replace("\\", "/")]["wilcoxon"]["p"]), (first.replace("\\", "/"), 0.5))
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
            self.check("--run", ok, d=d)
            self.assertEqual(read_json(os.path.join(d, "metrics", "evidence.json"))[ok.replace("\\", "/")]["hit@1"], 1.0)      # p1 names Aspirin, the right option
            for args, word in (((none,), "without retrieval"), ((stopped,), "finish it first"), ((ok, other), "same questions")):
                with self.assertRaises(SystemExit) as caught:
                    self.check(*[x for run in args for x in ("--run", run)], d=d)
                self.assertIn(word, str(caught.exception))


class MeasuresFixture:
    """A small results tree (three systems of one model on a few questions) for the tests of `measures`."""


    def make_tree(self, d, stopped=False):
        questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Which drug for case {i}?", "options": {"A": "aspirin", "B": "insulin"}, "answer": "A" if i % 2 == 0 else "B"}
                     for i in range(6)]
        qpath = write_questions(os.path.join(d, "data"), "medqa", questions, "validation")
        for system, name, wrong_every in (("no_retrieval", "llama/no-retrieval", 3), ("standard", "llama/standard/1-passages", 4), ("proposed", "llama/proposed/32-passages", 6), ("proposed", "llama/proposed-with-subqueries/32-passages", 2)):
            folder = os.path.join(d, "results", "validation", name)
            os.makedirs(folder)
            write_json(os.path.join(folder, "run.json"), {"settings": {"system": system, "dataset": "medqa", "split": "validation", "questions_sha256": text_sha256(qpath), "model": "m"},
                                                          "status": "stopped" if stopped and "merge" in name else "complete", "answered": 6, "of": 6})
            records = []
            for i, q in enumerate(questions):
                letter = ("B" if q["answer"] == "A" else "A") if i % wrong_every == 0 else q["answer"]
                records.append({"id": q["id"], "pred": letter, "raw_output": f"Reasoning about {q['options'][letter]} in case {i}.\nAnswer: {letter}", "tokens_in": 100 + i, "tokens_out": 20, "seconds": 1.0})
            write_jsonl(os.path.join(folder, "predictions.jsonl"), records)
        # the proposed runs were made from the closed-book run (the reasoning) and, the merge, from a subqueries run: their retrieval record names both by SHA-256
        reasoning = os.path.join(d, "results", "validation", "llama", "no-retrieval", "predictions.jsonl")
        subs = os.path.join(d, "results", "validation", "llama", "subqueries")
        os.makedirs(subs)
        write_jsonl(os.path.join(subs, "predictions.jsonl"), [{"id": f"q{i}", "pred": ["a", "b"], "tokens_in": 300, "tokens_out": 50} for i in range(6)])
        for name, record in (("llama/proposed/32-passages", {"rationales_sha256": file_sha256(reasoning)}),
                             ("llama/proposed-with-subqueries/32-passages", {"rationales_sha256": file_sha256(reasoning), "subqueries_sha256": file_sha256(os.path.join(subs, "predictions.jsonl"))})):
            path = os.path.join(d, "results", "validation", name, "run.json")
            info = read_json(path)
            info["settings"]["retrieval"] = record
            write_json(path, info)


class ShowAnswerTests(RunFixtures, unittest.TestCase):
    """src/evaluation/evaluate.py: one question shown with the answers and passages of two runs."""
    OPTIONS = {"q1": ("Aspirin", "Warfarin", "Heparin", "Statin"), "q2": ("Aspirin", "Warfarin", "Heparin", "Statin")}
    ANSWERS = {"q1": "B", "q2": "A"}
    PASSAGES = {"c1": "Warfarin is for valves and aspirin for pain.", "c2": "Nothing useful here.", "c3": "Statin lowers cholesterol. " + "word " * 80}

    def show(self, *args, d):
        out = io.StringIO()
        with mock.patch.object(evaluate, "load_passages", side_effect=lambda data, ids: {i: self.PASSAGES[i] for i in ids}), mock.patch("sys.stdout", out):
            evaluate.show_answer_main([*args, "--data", os.path.join(d, "data")])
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
            self.assertEqual((evaluate.option_marks(long, "b c d"), evaluate.option_marks(self.question("q1"), "Nothing")), ("n/a", "-"))       # long options: the test says nothing
            with self.assertRaises(SystemExit) as caught:
                self.show("--run", rag, "--id", "q9", d=d)
            self.assertIn("not a question of these runs: q9", str(caught.exception))


class SupervisorMetricTests(unittest.TestCase):
    """The measures added for the supervisor's evaluation (Aziz et al. 2026, Table 6) and the ranking measures, against values worked by hand."""

    def test_an_empty_or_missing_reply_counts_as_zero_in_the_median_over_all_questions(self):
        questions = [{"id": f"q{i}", "options": {"A": "Aspirin", "B": "Warfarin"}, "answer": "A"} for i in range(3)]
        predictions = {"q0": {"raw_output": "Aspirin"}, "q1": {"raw_output": "  "}}                  # q2 has no record at all
        vectors = {"Aspirin": [1.0, 0.0], "Warfarin": [0.0, 1.0]}
        self.assertEqual(evaluate.reply_similarity(questions, predictions, vectors), [1.0, 0.0, 0.0])

    def test_the_cosine_of_two_vectors_follows_its_definition(self):
        self.assertEqual((metrics.cosine([1, 0], [0, 1]), metrics.cosine([0, 0], [1, 1])), (0.0, 0.0))
        self.assertAlmostEqual(metrics.cosine([2, 2], [1, 1]), 1.0)
        self.assertFalse(hasattr(evaluate, "jaccard_tokens") or hasattr(evaluate, "jaro_winkler"))      # the supervisor's paper leaves them out of its interpretation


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
            self.assertAlmostEqual(row["cohens_h"], statistics.cohens_h(0.75, 0.25), places=5)                      # 1 right in both, 2 only in A, 1 in neither
            self.assertNotIn("difference_ci95", row)                                                              # no interval of the difference: Cohen's h, McNemar and Holm
            two = evaluate.compare_pairs([(runs["a"], runs["b"]), (runs["b"], runs["a"])], d)
            self.assertEqual([(r["p_mcnemar"], r["p_holm"]) for r in two], [(0.5, 1.0), (0.5, 1.0)])      # Holm over both pairs
            self.assertAlmostEqual(two[1]["cohens_h"], -two[0]["cohens_h"])                                  # the mirror pair gets the mirror effect size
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

    def test_the_final_comparisons_have_their_own_file_and_an_unfinished_run_never_enters_the_saved_ones(self):
        row = lambda split: {"dataset": "medqa", "split": split}      # noqa: E731
        name = lambda *splits: "/".join(evaluate.comparisons_file([row(s) for s in splits]).replace("\\", "/").split("/")[-2:])      # noqa: E731
        self.assertEqual((name("validation"), name("test", "test")), ("validation/comparisons.json", "test/comparisons.json"))
        with self.assertRaises(SystemExit):
            name("validation", "test")
        with tempfile.TemporaryDirectory() as d:
            self.questions(d)
            a, b = self.make_run(d, "a", {"q0": "A", "q1": "B"}, status="stopped"), self.make_run(d, "b", {"q0": "A", "q1": "A"}, status="stopped")
            target = os.path.join(d, "official.json")
            args = ["--pair", a, b, "--family", "check", "--allow-incomplete", "--data", d]
            with mock.patch.object(evaluate, "comparisons_file", return_value=target):
                evaluate.compare_main(args)
            self.assertFalse(os.path.exists(target))                                                                # shown only
            evaluate.compare_main([*args, "--out", target])                                                         # a file named by the researcher is written
            self.assertTrue(read_json(target)["families"]["check"]["pairs"][0]["partial"])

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


class MeasuresTests(unittest.TestCase):
    """The fixed-rule measures of `measures` (no judge model): effect size, McNemar with Holm, answers fixed and broken, cost."""

    QUESTIONS = [{"id": f"q{i}", "answer": "ABCD"[i % 4]} for i in range(8)]

    def preds(self, right_ids, wrong_letter="A"):
        return {q["id"]: {"pred": q["answer"] if q["id"] in right_ids else ("B" if q["answer"] == "A" else wrong_letter), "tokens_in": 1000, "tokens_out": 100} for q in self.QUESTIONS}

    def test_the_standard_formulas_give_the_known_values(self):
        self.assertAlmostEqual(statistics.cohens_h(0.5, 0.5), 0.0)
        self.assertAlmostEqual(statistics.cohens_h(0.75, 0.5), 2 * math.asin(math.sqrt(0.75)) - math.pi / 2)        # asin(sqrt 0.5) = pi / 4
        self.assertGreater(statistics.cohens_h(0.9, 0.5), statistics.cohens_h(0.6, 0.5))

    def test_fixed_and_broken_answers_are_counted_and_become_the_help_and_harm_rates(self):
        reference = self.preds({"q0", "q1", "q2", "q3"})                       # right: q0..q3
        system = self.preds({"q2", "q3", "q4", "q5", "q6"})                    # right: q2..q6 -> fixed q4 q5 q6, broken q0 q1
        m = evaluate.paired_measures(self.QUESTIONS, reference, system)
        self.assertEqual((m["fixed"], m["broken"]), (3, 2))
        self.assertAlmostEqual(m["help_rate"][0], 3 / 4)                       # 3 of the 4 answers wrong without retrieval
        self.assertAlmostEqual(m["harm_rate"][0], 2 / 4)                       # 2 of the 4 answers right without it
        self.assertAlmostEqual(m["difference"], 1 / 8)
        self.assertAlmostEqual(m["mcnemar_p"], statistics.mcnemar_exact(3, 2))
        self.assertNotIn("odds_ratio", m)

    def test_the_standard_rag_is_read_at_the_same_k_as_the_proposed_rag_unless_told_otherwise(self):
        with tempfile.TemporaryDirectory() as d:
            MeasuresFixture.make_tree(None, d)
            standard = os.path.join(d, "results", "validation", "llama", "standard")
            os.rename(os.path.join(standard, "1-passages"), os.path.join(standard, "32-passages"))          # the standard RAG made at k = 32
            args = ["--model", "llama", "--out", os.path.join(d, "out"), "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results")]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                evaluate.measures_main(args)
            self.assertIn("Standard RAG (k = 32)", out.getvalue())
            with contextlib.redirect_stdout(io.StringIO()):                     # without --out the tables go inside --results, never into the repository's own
                evaluate.measures_main(["--model", "llama", "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results")])
            self.assertTrue(os.path.isfile(os.path.join(d, "results", "validation", "llama", "measures.json")))

    def test_the_command_writes_the_tables_with_mcnemar_and_holm_and_no_interval(self):
        with tempfile.TemporaryDirectory() as d:
            MeasuresFixture.make_tree(None, d)
            args = ["--model", "llama", "--standard-k", "1", "--out", os.path.join(d, "out"), "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results")]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                evaluate.measures_main(args)
            written = open(os.path.join(d, "out", "measures.md"), encoding="utf-8").read()
            self.assertEqual(out.getvalue().strip(), written.strip())
            path = os.path.join(d, "out", "measures.md")                       # one file for both models: each keeps its own part, and a part written again is replaced
            evaluate.put_section(path, "mistral", "# mistral: other\n\ntable m")
            evaluate.put_section(path, "llama", written)
            with open(path, encoding="utf-8") as f:
                self.assertEqual(f.read(), written.strip() + "\n\n# mistral: other\n\ntable m\n")
            for part in ("Does retrieval help or hurt?", "Is it worth the cost?", "Proposed RAG (k = 32) vs No retrieval", "Holm p", "dollars per 1,000 correct answers"):
                self.assertIn(part, written)
            for gone in ("Equivalence", "odds", "kappa", "right letter"):
                self.assertNotIn(gone, written)
            folders = [os.path.join(d, "results", "validation", "llama", *n) for n in (("proposed", "32-passages"), ("no-retrieval",))]
            saved = evaluate.compare_pairs([tuple(folders)], data=os.path.join(d, "data"))[0]            # the same effect size as the paired comparison
            self.assertIn(f"{saved['cohens_h']:+.2f}", written)
            pairs = json.load(open(os.path.join(d, "out", "llama", "measures.json"), encoding="utf-8"))["pairs"].values()
            self.assertEqual([m["holm_p"] for m in pairs], statistics.holm([m["mcnemar_p"] for m in pairs]))          # Holm over the pairs of the table
            self.assertTrue(all(m["holm_p"] >= m["mcnemar_p"] for m in pairs) and any(m["holm_p"] > m["mcnemar_p"] for m in pairs))
            cost = json.load(open(os.path.join(d, "out", "llama", "measures.json"), encoding="utf-8"))["cost"]
            self.assertEqual(cost["No retrieval"]["extra_calls_dollars"], 0.0)                                  # nothing is needed before its call
            self.assertEqual(cost["Standard RAG (k = 1)"]["extra_calls_dollars"], 0.0)
            reasoning = metrics.dollars({p["id"]: p for p in read_jsonl(os.path.join(d, "results", "validation", "llama", "no-retrieval", "predictions.jsonl"))}, "llama-3.1-8b-instruct")
            subqueries = metrics.dollars({p["id"]: p for p in read_jsonl(os.path.join(d, "results", "validation", "llama", "subqueries", "predictions.jsonl"))}, "llama-3.1-8b-instruct")
            self.assertAlmostEqual(cost["Proposed RAG (k = 32)"]["extra_calls_dollars"], reasoning)                  # the hybrid search was made from the closed-book reasoning
            self.assertAlmostEqual(cost["Proposed RAG with sub-queries (k = 32)"]["extra_calls_dollars"], reasoning + subqueries)      # the merge also needed the sub-queries
            self.assertGreater(subqueries, 0)
            answer_only = metrics.dollars({p["id"]: p for p in read_jsonl(os.path.join(d, "results", "validation", "llama", "proposed-with-subqueries", "32-passages", "predictions.jsonl"))}, "llama-3.1-8b-instruct")
            self.assertAlmostEqual(cost["Proposed RAG with sub-queries (k = 32)"]["dollars"], answer_only + reasoning + subqueries)     # every call is in the cost of the system
            self.assertIn("reasoning and sub-query calls", written)

    def test_the_command_reads_the_test_split_too_and_says_what_it_looked_for(self):
        with tempfile.TemporaryDirectory() as d:
            MeasuresFixture.make_tree(None, d)
            args = ["--model", "llama", "--standard-k", "1", "--split", "test", "--out", os.path.join(d, "out"), "--data", os.path.join(d, "data"), "--results", os.path.join(d, "results")]
            with open(os.path.join(d, "data", "processed", "evaluation", "medqa", "validation.jsonl"), encoding="utf-8") as f:
                write_text(os.path.join(d, "data", "processed", "evaluation", "medqa", "test.jsonl"), f.read())
            with self.assertRaises(SystemExit) as stop:
                evaluate.measures_main(args)
            self.assertIn("llama/proposed/32-passages", str(stop.exception).replace("\\", "/"))
            os.rename(os.path.join(d, "results", "validation"), os.path.join(d, "results", "test"))
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate.measures_main(args)
            self.assertTrue(os.path.isfile(os.path.join(d, "out", "llama", "measures.json")))


class TextAnswerTests(unittest.TestCase):
    """The text answer: the options are shown and the reply ends with the letter and the option's text; the letter decides the score."""
    Q = {"id": "c1", "question": "Which drug?", "options": {"A": "Aspirin", "B": "Warfarin sodium", "C": "Heparin", "D": "Statin"}, "answer": "B"}

    def test_the_prompt_shows_the_options_and_asks_for_the_letter_with_its_text(self):
        plain = runner.answer_prompt(self.Q)
        self.assertIn("B. Warfarin sodium", plain)
        self.assertIn("Answer: <letter>. <the text of that option>", plain)
        with_passages = runner.answer_prompt(self.Q, ["first", "second"])
        self.assertIn("[2] second", with_passages)
        self.assertIn("Answer: <letter>. <the text of that option>", with_passages)
        self.assertNotIn("Evidence", with_passages + plain)                                              # no evidence or quote lines any more
        self.assertNotEqual(runner.prompt_sha256(), runner.prompt_sha256(True))

    def test_the_reply_gives_the_letter_the_written_option_and_whether_they_agree(self):
        fields = runner.read_text_answer("so\nAnswer: B. Warfarin sodium.", self.Q)
        self.assertEqual((fields["written_option"], fields["letter_text_agree"]), ("Warfarin sodium", True))
        self.assertEqual(set(fields), {"written_option", "letter_text_agree"})
        self.assertEqual(runner.parse_answer("Answer: B. Warfarin sodium", list("ABCD")), "B")             # the one answer rule reads the letter as before
        self.assertFalse(runner.read_text_answer("Answer: B. Aspirin", self.Q)["letter_text_agree"])       # the letter says B, the words say A's text
        self.assertIsNone(runner.read_text_answer("Answer: B", self.Q)["letter_text_agree"])               # no text written
        self.assertIsNone(runner.read_text_answer("Answer: B", self.Q)["written_option"])
        self.assertIsNone(runner.read_text_answer("no answer line", self.Q)["letter_text_agree"])

    def test_a_text_run_scores_by_the_letter_and_keeps_the_written_option(self):
        with tempfile.TemporaryDirectory() as d:
            write_questions(d, "medqa", [self.Q, {**self.Q, "id": "c2", "answer": "A"}], "validation")
            replies = iter(["so\nAnswer: B. Warfarin sodium", "so\nAnswer: C. Aspirin"])

            class Text(FakeClient):
                def ask(client, text):
                    return {"text": next(replies), "finish_reason": "stop", "tokens_in": 10, "tokens_out": 5}
            with mock.patch.object(model, "Client", Text), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
                no_retrieval.no_retrieval_main(["--model", "llama-3.1-8b-instruct", "--allow-paid", "--data", d, "--results", os.path.join(d, "results"),
                                                "--env-file", "no-such-file"])
            folder = os.path.join(d, "results", "validation", "llama", "no-retrieval")
            saved = read_jsonl(os.path.join(folder, "predictions.jsonl"))
            self.assertEqual([(r["pred"], r["valid"], r["letter_text_agree"]) for r in saved], [("B", True, True), ("C", True, False)])
            self.assertEqual(read_json(os.path.join(folder, "run.json"))["settings"]["answer"], "text")
            self.assertEqual(evaluate.evaluate_folder(folder, data=d)["correct"], 1)                      # evaluate reads a text run like any letter run


class RandomPassageControlTests(unittest.TestCase):
    def test_each_question_takes_the_passages_of_the_next_question_that_shares_none_with_its_own(self):
        questions = [{"id": f"q{i}"} for i in range(4)]
        hits = {"q0": ["a", "b"], "q1": ["b", "c"], "q2": ["d", "e"], "q3": ["a", "f"]}
        got = runner.other_question_hits(questions, hits)
        self.assertEqual(got, {"q0": ["d", "e"], "q1": ["d", "e"], "q2": ["a", "f"], "q3": ["b", "c"]})    # q0 skips q1 (shares b); q1 skips nothing but q2 is the next
        for own, other in got.items():
            self.assertFalse(set(hits[own]) & set(other))                                                 # none of the passages found for the question itself

    def test_a_question_without_a_different_neighbour_stops_the_command(self):
        with self.assertRaises(SystemExit):
            runner.other_question_hits([{"id": "q0"}, {"id": "q1"}], {"q0": ["a"], "q1": ["a"]})
        with self.assertRaises(SystemExit):
            runner.other_question_hits([{"id": "q0"}], {"q0": ["a"]})                                     # one question: nothing else to take

    def test_the_run_name_says_control_and_the_flag_belongs_to_the_standard_rag_only(self):
        self.assertEqual(runner.run_name("llama-3.1-8b-instruct", "medcpt.opt", 32, control=True), os.path.join("llama", "random-passages", "32-passages"))
        self.assertEqual(runner.run_name("llama-3.1-8b-instruct", "medcpt.opt", 32), os.path.join("llama", "standard", "32-passages"))
        with self.assertRaises(SystemExit):
            proposed.proposed_main(["--model", "llama-3.1-8b-instruct", "--control", "--dry-run"])        # argparse refuses an option it does not know
