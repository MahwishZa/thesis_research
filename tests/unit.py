"""Unit tests: each function on small hand-made inputs, no network, no key, no credit."""
import io
import json
import os
import tempfile
import unittest
import urllib.error
from unittest import mock

from src import main
from src.data import preprocessing
from src.evaluation import evaluate, metrics
from src.models import model
from src.pipelines import llm_only
from src.retrieval import corpus
from src import utils
from src.utils import read_jsonl, text_sha256, write_text


class UtilsTests(unittest.TestCase):
    def test_files_are_written_with_lf_and_a_windows_copy_has_the_same_fingerprint(self):
        with tempfile.TemporaryDirectory() as d:
            lf, crlf = os.path.join(d, "lf.jsonl"), os.path.join(d, "crlf.jsonl")
            write_text(lf, "a\nb\n")
            with open(lf, "rb") as f:
                self.assertEqual(f.read(), b"a\nb\n")
            with open(crlf, "wb") as f:
                f.write(b"a\r\nb\r\n")
            self.assertEqual(text_sha256(crlf), text_sha256(lf))

    def test_a_broken_download_leaves_no_file_behind(self):
        response = mock.MagicMock()
        response.__enter__.return_value.read.side_effect = [b"part", ConnectionError("cut")]
        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlopen", return_value=response):
            path = os.path.join(d, "raw", "file.jsonl")
            with self.assertRaises(ConnectionError):
                utils.fetch("https://example.invalid/file.jsonl", path)
            self.assertEqual(os.listdir(os.path.join(d, "raw")), [])


def medqa_row(question, answer="A", options=None):
    """One row in the format of awinml/medqa's questions/*.jsonl."""
    options = options or {"A": "a", "B": "b", "C": "c", "D": "d"}
    return {"question": question, "answer": options.get(answer, ""), "options": options, "meta_info": "step1", "answer_idx": answer,
            "metamap_phrases": ["x"]}


class MedqaTests(unittest.TestCase):
    def test_the_question_files_are_in_the_processed_folder(self):
        self.assertEqual(preprocessing.question_file("d", "medqa").replace("\\", "/"), "d/processed/medqa/test.jsonl")
        self.assertEqual(preprocessing.question_file("d", "medqa", "train").replace("\\", "/"), "d/processed/medqa/train.jsonl")

    def test_cleaning_changes_spacing_and_invisible_characters_but_no_meaning(self):
        clean = utils.clean_text
        self.assertEqual(clean("  A 45-year-old\u00a0man\n\twith  pain\u200b. "), "A 45-year-old man with pain.")
        self.assertEqual(clean("BMI 30 kg/m² and 5 µg"), "BMI 30 kg/m² and 5 µg")             # NFC keeps ² and µ (NFKC would not)
        self.assertEqual(clean("cafe\u0301\x07"), "café")                                     # composed accent; control character gone

    def test_a_record_keeps_the_fields_needed_and_names_its_problems(self):
        record, problems = preprocessing.medqa_record("train", 7, medqa_row(" Q? ", "B"))
        self.assertEqual(record, {"id": "medqa-train-00007", "dataset": "medqa", "split": "train", "question": "Q?",
                                  "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "answer": "B", "meta_info": "step1",
                                  "source_index": 7})
        self.assertEqual(problems, [])
        cases = {"empty_question": medqa_row(" "), "answer_not_an_option": medqa_row("Q", "E"),
                 "options_not_A_to_D": medqa_row("Q", options={"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}),
                 "empty_option": medqa_row("Q", options={"A": "a", "B": " ", "C": "c", "D": "d"}),
                 "duplicate_options": medqa_row("Q", options={"A": "a", "B": "A", "C": "c", "D": "d"})}
        for problem, row in cases.items():
            with self.subTest(problem=problem):
                self.assertIn(problem, preprocessing.medqa_record("train", 0, row)[1])
        self.assertEqual(preprocessing.medqa_record("train", 0, {**medqa_row("Q"), "answer": "b"})[1], ["answer_text_differs"])
        self.assertEqual(preprocessing.medqa_record("train", 0, {**medqa_row("Q"), "options": ["a", "b"]}), (None, ["options_not_A_to_D"]))

    def test_train_and_validation_lose_unusable_rows_duplicates_and_copies_of_test_questions_and_test_loses_nothing(self):
        raw = {"test": [medqa_row("T1"), medqa_row("T2"), medqa_row("t1 ")],                 # the third repeats the first
               "validation": [medqa_row("V1"), medqa_row("T2"), medqa_row("T1", options={"A": "w", "B": "x", "C": "y", "D": "z"})],
               "train": [medqa_row("R1"), medqa_row("R1"), medqa_row("", "A"), medqa_row("V1"), medqa_row("t2")]}
        sets, facts = preprocessing.build_medqa(raw)
        self.assertEqual({s: [r["question"] for r in v] for s, v in sets.items()},
                         {"test": ["T1", "T2", "t1"], "validation": ["V1", "T1"], "train": ["R1", "V1"]})
        self.assertEqual(facts["test"]["flagged"]["duplicate_in_split"]["first_ids"], ["medqa-test-00002"])
        self.assertEqual(facts["test"]["removed"], {})
        self.assertEqual(facts["validation"]["removed"]["duplicate_of_test"]["first_ids"], ["medqa-validation-00001"])
        self.assertEqual(facts["validation"]["flagged"]["same_question_as_test_other_options"]["count"], 1)
        self.assertEqual({k: v["count"] for k, v in facts["train"]["removed"].items()},
                         {"duplicate_in_split": 1, "duplicate_of_test": 1, "unusable": 1})
        self.assertEqual(facts["train"]["flagged"]["duplicate_of_validation"]["first_ids"], ["medqa-train-00003"])
        self.assertEqual((facts["test"]["raw_rows"], facts["test"]["written"], facts["test"]["changed_by_cleaning"]["question"]), (3, 3, 1))
        with self.assertRaises(SystemExit):
            preprocessing.build_medqa({**raw, "test": [medqa_row("T1"), medqa_row("T2", "E")]})

class CorpusTests(unittest.TestCase):
    def test_windows_of_128_words_start_every_96_words_and_cover_every_word(self):
        self.assertEqual(corpus.windows(0), [])
        self.assertEqual(corpus.windows(10), [(0, 10)])
        self.assertEqual(corpus.windows(128), [(0, 128)])
        self.assertEqual(corpus.windows(129), [(0, 128), (96, 129)])
        self.assertEqual(corpus.windows(300), [(0, 128), (96, 224), (192, 300)])
        for n in (1, 127, 128, 129, 1000, 1057):
            with self.subTest(n=n):
                spans = corpus.windows(n)
                self.assertEqual((spans[0][0], spans[-1][1]), (0, n))
                self.assertTrue(all(b[0] == a[0] + 96 and a[1] - b[0] == 32 for a, b in zip(spans, spans[1:])))

    def test_books_are_cleaned_chunked_with_their_metadata_and_repeated_chunks_counted(self):
        text = " ".join(f"w{i}" for i in range(200))
        chunks, facts = corpus.chunk_books([{"doc_id": "b1", "title": "Book", "text": "  " + text.replace(" ", "\n ", 3)},
                                            {"doc_id": "b2", "title": "Copy", "text": " ".join(f"w{i}" for i in range(128))},
                                            {"doc_id": "b3", "title": "Empty", "text": " \u200b "}])
        self.assertEqual([c["id"] for c in chunks], ["textbook-b1-00000", "textbook-b1-00001"])
        self.assertEqual({k: chunks[1][k] for k in ("doc_id", "title", "chunk", "word_start", "word_end", "words")},
                         {"doc_id": "b1", "title": "Book", "chunk": 1, "word_start": 96, "word_end": 200, "words": 104})
        self.assertTrue(chunks[0]["text"].startswith("w0 w1 w2 w3 w4"))
        self.assertEqual(facts["b2"], {"title": "Copy", "words": 128, "chunks": 0, "repeated_chunks_removed": 1})
        self.assertEqual(facts["b3"]["words"], 0)


class PromptAndAnswerTests(unittest.TestCase):
    q = {"id": "medqa-1", "dataset": "medqa", "question": "Which one?", "options": {"A": "one", "B": "two", "C": "three", "D": "four"},
         "answer": "C"}

    def test_the_prompt_is_the_papers_prompt_with_the_question_options_and_one_format_line(self):
        text = llm_only.llm_only_prompt(self.q)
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
                self.assertEqual(llm_only.parse_answer(text, letters), expected)
        for text, expected in {"Reasoning.\nFinal answer: Answer: B": "B", "Final answer: Answer: B\nNote. Answer: D": "D", "Final answer: Answer: E": None,
                               "Answer: Anaemia is likely": None, "Answer: C. Intubation. Earlier: Answer: A": "C"}.items():
            with self.subTest(text=text):
                self.assertEqual(llm_only.parse_answer(text, letters), expected)


class RunTests(unittest.TestCase):
    questions = [{"id": f"q{i}", "dataset": "medqa", "question": f"Q{i}", "options": {"A": "x", "B": "y"}, "answer": "A"} for i in range(6)]
    settings = {"system": "llm_only", "dataset": "medqa", "model": "fake", "prompt": llm_only.PROMPT_NAME}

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

    def test_a_run_answers_every_question_once_and_a_resumed_run_asks_only_the_rest(self):
        with tempfile.TemporaryDirectory() as d:
            calls = []
            with self.assertRaises(SystemExit):
                llm_only.run(self.questions, self.fake(calls, fail_on="Q3"), d, self.settings)
            saved = read_jsonl(os.path.join(d, "predictions.jsonl"))
            self.assertEqual(sorted(p["id"] for p in saved), ["q0", "q1", "q2"])
            with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "stopped")
            calls.clear()
            llm_only.run(self.questions, self.fake(calls), d, self.settings)
            self.assertEqual(calls, ["Q3", "Q4", "Q5"])
            saved = read_jsonl(os.path.join(d, "predictions.jsonl"))
            self.assertEqual(sorted(p["id"] for p in saved), [f"q{i}" for i in range(6)])
            self.assertTrue(all(p["pred"] == "A" and p["valid"] for p in saved))
            with open(os.path.join(d, "run.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["status"], "complete")

    def test_a_refusal_is_saved_as_an_invalid_answer_and_the_run_goes_on(self):
        with tempfile.TemporaryDirectory() as d:
            llm_only.run(self.questions, self.fake([], refuse_on="Q2"), d, self.settings)
            saved = {p["id"]: p for p in read_jsonl(os.path.join(d, "predictions.jsonl"))}
            self.assertEqual(len(saved), 6)
            self.assertIsNone(saved["q2"]["pred"])
            self.assertTrue(saved["q2"]["finish_reason"].startswith("refused"))

    def test_several_workers_give_the_same_answers(self):
        with tempfile.TemporaryDirectory() as d:
            llm_only.run(self.questions, self.fake([]), d, self.settings, workers=3)
            self.assertEqual(sorted(p["id"] for p in read_jsonl(os.path.join(d, "predictions.jsonl"))), [f"q{i}" for i in range(6)])

    def test_a_run_with_other_settings_in_the_same_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            llm_only.run(self.questions[:1], self.fake([]), d, self.settings)
            with self.assertRaises(SystemExit):
                llm_only.run(self.questions, self.fake([]), d, {**self.settings, "model": "other"})



class LlmTests(unittest.TestCase):
    def test_the_request_is_one_user_message_with_greedy_decoding_and_a_pinned_host_when_one_is_named(self):
        body = model.chat_request(model.MODELS["llama-3.1-8b-instruct"], "hello")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual((body["model"], body["temperature"], body["seed"]), ("meta-llama/llama-3.1-8b-instruct", 0.0, 0))
        self.assertNotIn("provider", body)
        pinned = model.chat_request({**model.MODELS["llama-3.1-8b-instruct"], "route": ["deepinfra"]}, "hello")
        self.assertEqual(pinned["provider"], {"order": ["deepinfra"], "allow_fallbacks": False})

    def test_every_model_decodes_greedily_as_in_the_paper(self):
        for name, cfg in model.MODELS.items():
            with self.subTest(model=name):
                self.assertEqual((cfg["temperature"], cfg["seed"]), (0.0, 0))

    def test_the_reply_is_read_and_errors_are_told_apart(self):
        r = model.chat_reply({"model": "m", "provider": "p", "choices": [{"message": {"content": "Answer: A"}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
        self.assertEqual(r, {"text": "Answer: A", "finish_reason": "stop", "served_by": "m@p", "tokens_in": 7, "tokens_out": 3})
        with self.assertRaises(model.Refused):
            model.chat_reply({"error": {"message": "Your input was flagged"}})
        with self.assertRaises(model.ApiError):
            model.chat_reply({"error": {"message": "Insufficient credits"}})

    def test_a_busy_server_is_retried_and_other_errors_stop_at_once(self):
        busy = urllib.error.HTTPError("u", 429, "busy", {"Retry-After": "0"}, io.BytesIO(b"busy"))
        good = mock.MagicMock()
        good.__enter__.return_value.read.return_value = b'{"ok": 1}'
        with mock.patch("urllib.request.urlopen", side_effect=[busy, good]), mock.patch("time.sleep"):
            self.assertEqual(model.post_json("https://example.invalid/x", {}, {}), {"ok": 1})
        bad = urllib.error.HTTPError("u", 401, "no", {}, io.BytesIO(b"bad key"))
        with mock.patch("urllib.request.urlopen", side_effect=[bad]), self.assertRaises(model.ApiError):
            model.post_json("https://example.invalid/x", {}, {})
        flagged = urllib.error.HTTPError("u", 403, "no", {}, io.BytesIO(b"input was flagged by moderation"))
        with mock.patch("urllib.request.urlopen", side_effect=[flagged]), self.assertRaises(model.Refused):
            model.post_json("https://example.invalid/x", {}, {})

    def test_the_model_listing_gives_the_price_per_million_tokens(self):
        rows = model.model_rows({"data": [{"id": "meta-llama/llama-3.1-8b-instruct", "pricing": {"prompt": "0.00000005",
                                          "completion": "0.00000008"}, "context_length": 131072}]})
        by_model = {r["model"]: r for r in rows}
        self.assertEqual((by_model["llama-3.1-8b-instruct"]["usd_per_million_in"], by_model["llama-3.1-8b-instruct"]["usd_per_million_out"]),
                         (0.05, 0.08))
        self.assertFalse(model.model_rows({"data": []})[0]["found"])

    def test_the_search_lists_every_model_whose_id_or_name_matches_in_any_case(self):
        listing = {"data": [{"id": "meta-llama/llama-3.1-8b-instruct", "name": "Meta: Llama 3.1 8B Instruct", "pricing": {"prompt": "0.00000002"}},
                            {"id": "x/other", "name": "Llama-3 based model"}, {"id": "openai/gpt-4o", "name": "GPT-4o"}]}
        self.assertEqual([r["id"] for r in model.search_rows(listing, "LLAMA-3")], ["meta-llama/llama-3.1-8b-instruct", "x/other"])
        self.assertEqual(model.search_rows(listing, "llama-3.1")[0]["usd_per_million_in"], 0.02)
        self.assertEqual(model.search_rows(listing, "claude"), [])


class EvaluateTests(unittest.TestCase):
    def test_wilson_mcnemar_and_holm_give_the_textbook_values(self):
        self.assertEqual(metrics.wilson(50, 100), [0.4038, 0.5962])
        self.assertEqual(metrics.wilson(0, 10), [0.0, 0.2775])
        self.assertAlmostEqual(metrics.mcnemar_exact(10, 2), 2 * 79 / 4096)
        self.assertEqual(metrics.mcnemar_exact(0, 0), 1.0)
        self.assertEqual(metrics.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_the_report_counts_invalid_and_missing_answers_as_wrong(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": "A"} for i in range(4)]
        preds = {"q0": {"pred": "A"}, "q1": {"pred": "B"}, "q2": {"pred": None, "finish_reason": "refused by host: x"}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["correct"], r["accuracy"], r["invalid_answers"], r["refusals"], r["readable_answers"]), (1, 0.25, 2, 1, 2))


class MainTests(unittest.TestCase):
    def test_help_and_an_unknown_command(self):
        with mock.patch("builtins.print"):
            self.assertEqual(main.main([]), 0)
            self.assertEqual(main.main(["no-such-command"]), 2)
