"""Unit tests: each function on small hand-made inputs, no network, no key, no credit."""
import gc
import gzip
import http.client
import importlib.util
import io
import json
import os
import re
import struct
import tarfile
import tempfile
import unittest
import urllib.error
from unittest import mock

from src import main
from src.data import preprocessing
from src.evaluation import evaluate, metrics
from src.models import model
from src.pipelines import baseline_rag, llm_only
from src.models import embeddings
from src.retrieval import corpus, indexer, retriever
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
            for error in (http_error(404), PermissionError("disk")):
                count = []
                def failing():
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
    def test_recursive_chunks_stay_within_the_limit_keep_every_word_and_overlap_by_whole_pieces(self):
        text = ("Melanoma is a tumour of melanocytes. It occurs on the trunk of men. It occurs on the legs of women. "
                "Early excision is the treatment.")
        parts = corpus.chunk_recursive(text, max_words=14, overlap_words=7)
        self.assertTrue(all(len(p.split()) <= 14 for p in parts))
        self.assertEqual(set(" ".join(parts).split()), set(text.split()))
        self.assertTrue(parts[0].split(".")[-2].strip() in parts[1])                  # the last sentence of one chunk starts the next
        self.assertEqual(corpus.chunk_recursive(text, max_words=14, overlap_words=0)[1],
                         "It occurs on the legs of women. Early excision is the treatment.")

    def test_the_text_is_cut_at_the_coarsest_boundary_first_and_a_long_run_of_words_last(self):
        two = "First paragraph with some words here.\n\nSecond paragraph with some other words."
        self.assertEqual(corpus.split_recursive(two, 8), ["First paragraph with some words here.", "Second paragraph with some other words."])
        clause = "A long sentence, with a clause; and another clause: and a last part of it all"
        self.assertEqual(corpus.split_recursive(clause, 7), ["A long sentence, with a clause;", "and another clause:", "and a last part of it all"])
        self.assertEqual(corpus.split_recursive("one two three four five", 2), ["one", "two", "three", "four", "five"])

    def test_short_paragraphs_are_merged_and_a_long_text_without_boundaries_is_cut_by_words_with_overlap(self):
        self.assertEqual(corpus.chunk_recursive("Definition.\n\nMelanoma is a tumour.\n\nTreatment is excision.", 128, 32),
                         ["Definition. Melanoma is a tumour. Treatment is excision."])
        words = [f"w{i}" for i in range(300)]
        parts = corpus.chunk_recursive(" ".join(words), 128, 32)
        self.assertEqual([len(p.split()) for p in parts], [128, 128, 108])
        self.assertEqual(parts[1].split()[:32], parts[0].split()[-32:])
        self.assertEqual(corpus.chunk_recursive("  \n\n "), [])

    def test_a_document_keeps_its_paragraph_breaks_until_it_is_cut(self):
        one, two = " ".join(f"a{i}" for i in range(100)), " ".join(f"b{i}" for i in range(100))
        chunks = corpus.Chunks("x")
        self.assertEqual(chunks.add_document("d", f"  {one}\r\n\r\n\r\n{two} "), 200)
        self.assertEqual([c["text"] for c in chunks.items], [one, two])            # two paragraphs, cut between them

    def test_books_are_cleaned_chunked_with_their_metadata_and_repeated_chunks_counted(self):
        text = "Chapter one.\n\n" + " ".join(f"w{i}" for i in range(200))
        chunks, facts = corpus.chunk_books([{"doc_id": "b1", "title": "Book", "text": "  " + text},
                                            {"doc_id": "b2", "title": "Copy", "text": "Chapter one.\n\n" + " ".join(f"w{i}" for i in range(200))},
                                            {"doc_id": "b3", "title": "Empty", "text": " \u200b "}])
        self.assertEqual([c["id"] for c in chunks], ["textbook-b1-00000", "textbook-b1-00001"])
        self.assertEqual({k: chunks[0][k] for k in ("source", "doc_id", "title", "chunk", "words")},
                         {"source": "textbook", "doc_id": "b1", "title": "Book", "chunk": 0, "words": 128})
        self.assertTrue(chunks[0]["text"].startswith("Chapter one. w0 w1"))       # the short heading joins the words that follow
        self.assertEqual((chunks[1]["text"].split()[0], chunks[1]["words"]), ("w94", 106))   # 32 words of overlap, then the rest
        self.assertEqual(facts["b2"], {"title": "Copy", "words": 202, "chunks": 0, "repeated_chunks_removed": 2})
        self.assertEqual(facts["b3"]["words"], 0)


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


class CorpusSourceTests(unittest.TestCase):
    def test_a_downloaded_file_is_reused_only_when_intact_and_a_pinned_hash_is_enforced(self):
        def fake(url, path, resume=False):
            calls.append(url)
            with open(path, "wb") as f:
                f.write(b"archive bytes")
        calls, log = [], mock.MagicMock()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(utils, "fetch", fake):
            path, entry = utils.url_download(d, "https://example.invalid/a.tar.gz", None, False, log)
            self.assertEqual((os.path.basename(path), entry["sha256"], len(calls)), ("a.tar.gz", utils.file_sha256(path), 1))
            utils.url_download(d, "https://example.invalid/a.tar.gz", entry["sha256"], False, log)
            self.assertEqual(len(calls), 1)
            with open(path, "ab") as f:
                f.write(b"!")
            utils.url_download(d, "https://example.invalid/a.tar.gz", None, False, log)
            self.assertEqual(len(calls), 2)
            with self.assertRaises(SystemExit):
                utils.url_download(d, "https://example.invalid/a.tar.gz", "0" * 64, False, log)

    def test_the_selfbiorag_reader_streams_the_article_chunks_and_lists_every_member(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "cpg.tar.gz")
            selfbiorag_archive(path, {"CPG_0": ["First chunk.", "Second chunk."], "CPG_1": ["Third."]})
            members = []
            self.assertEqual(list(corpus.selfbiorag_articles(path, members)),
                             [("CPG_0", 0, "First chunk."), ("CPG_0", 1, "Second chunk."), ("CPG_1", 0, "Third.")])
            self.assertIn(("CPG_128/Embeddings/emb_0.npy", 64), members)
            selfbiorag_archive(path, {"CPG_128_Total_Articles": ["Top-level piece."]}, folder="CPG_128/")   # the real CPG layout
            self.assertEqual(list(corpus.selfbiorag_articles(path, [])), [("CPG_128_Total_Articles", 0, "Top-level piece.")])
            selfbiorag_archive(path, {"CPG_0": [{"text": "a dict, not a string"}]})
            with self.assertRaises(SystemExit):
                list(corpus.selfbiorag_articles(path, []))

    def test_the_pubmed_reader_keeps_title_labelled_abstract_and_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pubmed.xml.gz")
            with gzip.open(path, "wb") as f:
                f.write(PUBMED_XML.encode())
            first, second = corpus.pubmed_articles(path)
            self.assertEqual(first, {"pmid": "101", "title": "Aspirin and pain.", "abstract": "Background: Pain is common.\n\nResults: Aspirin helped.",
                                     "journal": "J Med", "year": "2025", "language": "eng", "mesh": ["Aspirin"],
                                     "publication_types": ["Journal Article"]})
            self.assertEqual((second["abstract"], second["year"], second["mesh"]), ("", "2024", []))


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

    def test_the_answer_rule_reads_a_doubled_label_and_lets_a_clear_last_line_win(self):
        letters = list("ABCD")
        cases = {"Reasoning.\nFinal answer: Answer: B": "B", "Therefore, the final answer is: Answer: D": "D",
                 "I think Answer: C is right.": "C", "Final answer: Answer: B\nNote. Answer: D": "D", "Final answer: Answer: E": None,
                 "Answer: Anaemia is likely": None, "": None, "Answer: C. Intubation. Earlier: Answer: A": "C",
                 "Some reasoning.\nAnswer: C": "C", "The answer is B.\nAnswer: A": "A", "Answer: Intubation (C)": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(llm_only.parse_answer(text, letters), expected)
        self.assertEqual(sorted(llm_only.ANSWER_RULES), ["standard"])
        self.assertEqual(llm_only.STUDY_RULE, "standard")                                              # the study's one rule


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

    def test_a_run_cut_in_the_middle_of_a_write_resumes_and_asks_the_half_written_question_again(self):
        with tempfile.TemporaryDirectory() as d:
            llm_only.run(self.questions, self.fake([]), d, self.settings)
            path = os.path.join(d, "predictions.jsonl")
            with open(path, "rb") as f:
                lines = f.read().splitlines(keepends=True)
            with open(path, "wb") as f:
                f.write(b"".join(lines[:4]) + lines[4][:30])                      # the power failed while q4 was being written
            calls = []
            llm_only.run(self.questions, self.fake(calls), d, self.settings)
            self.assertEqual(calls, ["Q4", "Q5"])
            self.assertEqual(sorted(p["id"] for p in read_jsonl(path)), [f"q{i}" for i in range(6)])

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
        self.assertEqual(body["provider"], {"order": ["deepinfra/fp8"], "allow_fallbacks": False})
        self.assertNotIn("provider", model.chat_request({k: v for k, v in model.MODELS["llama-3.1-8b-instruct"].items() if k != "route"}, "x"))
        pinned = model.chat_request({**model.MODELS["llama-3.1-8b-instruct"], "route": ["deepinfra"]}, "hello")
        self.assertEqual(pinned["provider"], {"order": ["deepinfra"], "allow_fallbacks": False})

    def test_every_model_runs_in_the_same_setting_one_output_limit_greedy_with_a_seed(self):
        self.assertEqual({(c["temperature"], c["seed"], c["max_tokens"]) for c in model.MODELS.values()}, {(0.0, 0, 1024)})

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
             "context_length": 262144, "supported_parameters": ["temperature", "seed"]},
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

    def test_the_report_counts_answers_cut_off_at_the_token_limit_and_gives_the_level_of_always_guessing_the_commonest_letter(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": a} for i, a in enumerate("AAAB")]
        preds = {"q0": {"pred": "A", "finish_reason": "stop"}, "q1": {"pred": None, "finish_reason": "length"},
                 "q2": {"pred": None, "finish_reason": "length"}, "q3": {"pred": "B", "finish_reason": "stop"}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["truncated"], r["majority_letter_accuracy"], r["accuracy"]), (2, 0.75, 0.5))


class IndexTests(unittest.TestCase):
    def test_the_npy_header_is_numpy_format_1_0_aligned_to_64_bytes_and_read_back(self):
        for rows in (0, 7, 1_379_877):
            header = indexer.npy_header(rows, 768)
            self.assertEqual((len(header) % 64, header[:8], header[-1:]), (0, b"\x93NUMPY\x01\x00", b"\n"))
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "e.npy")
                with open(path, "wb") as f:
                    f.write(header)
                self.assertEqual(indexer.npy_shape(path), ((rows, 768), "<f2", len(header)))

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed (it is on the researcher's laptop)")
    def test_numpy_opens_the_file_with_its_shape_and_values(self):
        import numpy
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npy")
            with open(path, "wb") as f:
                f.write(indexer.npy_header(2, 3) + struct.pack("<6e", 1, 2, 3, -0.5, 0, 65504))
            matrix = numpy.load(path, mmap_mode="r")
            found = (matrix.shape, str(matrix.dtype), matrix.tolist())
            del matrix                    # Windows cannot delete a folder while a file in it is still memory-mapped
            gc.collect()
        self.assertEqual(found, ((2, 3), "float16", [[1, 2, 3], [-0.5, 0, 65504]]))

    def test_a_partly_written_last_row_is_cut_off_and_a_new_file_gets_the_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npy")
            self.assertEqual(indexer.rows_written(path, 4, 3), 0)
            self.assertEqual(os.path.getsize(path), 128)
            with open(path, "ab") as f:
                f.write(struct.pack("<3e", 1, 2, 3) + b"\x00\x01\x02")
            self.assertEqual(indexer.rows_written(path, 4, 3), 1)
            self.assertEqual(os.path.getsize(path), 128 + 6)
            with self.assertRaises(SystemExit):
                indexer.rows_written(path, 5, 3)                                   # another shape: never resumed

    def test_medcpt_gets_title_and_text_and_the_model_cards_limits(self):
        self.assertEqual(embeddings.article_input({"title": "Aspirin", "text": "Pain."}), ["Aspirin", "Pain."])
        self.assertEqual(embeddings.article_input({"title": None, "text": "Guideline."}), ["", "Guideline."])
        commit = "a" * 40
        for path in (f"/home/u/.cache/huggingface/hub/models--ncbi--MedCPT-Article-Encoder/snapshots/{commit}/config.json",
                     f"C:\\Users\\u\\.cache\\huggingface\\hub\\models--x\\snapshots\\{commit}\\config.json"):
            self.assertEqual(embeddings.revision_from_path(path), commit)
        self.assertIsNone(embeddings.revision_from_path("/data/models/config.json"))
        self.assertEqual((embeddings.MEDCPT["article"], embeddings.MEDCPT["max_tokens"], embeddings.MEDCPT["dim"]),
                         ("ncbi/MedCPT-Article-Encoder", {"article": 512, "query": 64}, 768))

    def test_bge_large_is_the_one_general_encoder_and_only_its_questions_get_the_search_instruction(self):
        self.assertEqual(sorted(embeddings.DENSE), ["bge"])                               # E5 was dropped by the researcher
        cfg = embeddings.DENSE["bge"]
        self.assertEqual((cfg["repo"], cfg["dim"], cfg["pooling"]), ("BAAI/bge-large-en-v1.5", 1024, "cls"))
        self.assertEqual(embeddings.prefixed("bge", "query", ["why?"]), ["Represent this sentence for searching relevant passages: why?"])
        self.assertEqual(embeddings.prefixed("bge", "document", ["a passage"]), ["a passage"])
        self.assertEqual(sorted(indexer.ENCODERS), ["bge", "medcpt"])
        self.assertEqual(sorted(retriever.QUERY_ENCODERS), ["bge", "medcpt"])


class FusionTests(unittest.TestCase):
    def test_method_names_are_single_searches_or_fusions_of_two_or_more_in_the_fixed_order(self):
        self.assertEqual(retriever.parse_method("bm25"), (["bm25"], None))
        self.assertEqual(retriever.parse_method("medcpt+bge.rank"), (["medcpt", "bge"], "rank"))
        self.assertEqual(retriever.parse_method("bm25+medcpt+bge.score"), (["bm25", "medcpt", "bge"], "score"))
        for bad in ("e5", "bge+medcpt.rank", "medcpt.rank", "medcpt+bge", "medcpt+bge.mean", "medcpt+medcpt.rank", "medcpt+e5.rank", ""):
            with self.assertRaises(SystemExit, msg=bad):
                retriever.parse_method(bad)

    def test_rank_fusion_adds_one_over_60_plus_rank_and_score_fusion_adds_min_max_scaled_scores(self):
        a = [("x", 9.0), ("y", 5.0), ("z", 1.0)]
        b = [("y", 0.9), ("w", 0.5)]
        rank = dict(retriever.fuse([a, b], "rank", 10))
        self.assertAlmostEqual(rank["x"], 1 / 61)
        self.assertAlmostEqual(rank["y"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(rank["w"], 1 / 62)
        score = dict(retriever.fuse([a, b], "score", 10))
        self.assertAlmostEqual(score["x"], 1.0)                                              # (9-1)/(9-1); absent from b: 0
        self.assertAlmostEqual(score["y"], 0.5 + 1.0)                                        # (5-1)/8 + (0.9-0.5)/0.4
        self.assertAlmostEqual(score["z"], 0.0)
        self.assertAlmostEqual(score["w"], 0.0)
        self.assertEqual([c for c, _ in retriever.fuse([a, b], "score", 10)], ["y", "x", "w", "z"])       # ties: the smaller id first
        self.assertEqual([c for c, _ in retriever.fuse([a, b], "rank", 2)], ["y", "x"])                # only the k best are kept

    def test_a_list_with_equal_scores_counts_one_for_each_chunk_and_an_empty_list_counts_nothing(self):
        self.assertEqual(retriever.fuse([[("a", 2.0), ("b", 2.0)], []], "score", 5), [("a", 1.0), ("b", 1.0)])

    def test_only_the_first_100_hits_of_a_component_are_fused(self):
        hits = [(f"c{i:03d}", 200.0 - i) for i in range(150)]
        fused = retriever.fuse([hits], "rank", 500)
        self.assertEqual(len(fused), retriever.POOL)

    def test_the_files_a_fusion_depends_on_are_those_of_its_components_by_component(self):
        report = {"bm25": {"files": {"docs.bin": {"sha256": "a"}}}, "medcpt": {"files": {"embeddings.npy": {"sha256": "b"}}}}
        self.assertEqual(retriever.search_files(report, "bm25"), {"docs.bin": "a"})
        self.assertEqual(retriever.search_files(report, "bm25+medcpt.rank"), {"bm25/docs.bin": "a", "medcpt/embeddings.npy": "b"})
        with self.assertRaises(KeyError):
            retriever.search_files(report, "medcpt+bge.score")


class SearchTests(unittest.TestCase):
    def test_bm25_tokens_are_lower_case_words_without_stop_words_and_without_stemming(self):
        self.assertEqual(indexer.tokenize("The patient's HbA1c was 7.5% and NOT in the range; Fevers"),
                         ["patient", "s", "hba1c", "7", "5", "range", "fevers"])
        self.assertEqual(indexer.tokenize("the of and"), [])

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy is not installed here (it is on the researcher's laptop)")
    def test_dense_search_gives_the_best_rows_by_inner_product_across_blocks_with_ties_to_the_lower_row(self):
        import numpy
        rows = [(1, 0, 0), (0, 1, 0), (2, 0, 0), (1, 1, 0), (2, 0, 0), (0, 0, 3), (2, 0, 0)]
        queries = [(1, 0, 0), (0, 0, 1), (1, 1, 0)]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "e.npy")
            with open(path, "wb") as f:
                f.write(indexer.npy_header(len(rows), 3) + b"".join(struct.pack("<3e", *r) for r in rows))
            for block in (2, 3, 100):
                with self.subTest(block=block):
                    found, scores = retriever.dense_search(path, numpy.array(queries, numpy.float32), 3, block=block)
                    for q, query in enumerate(queries):
                        expected = sorted(((sum(a * b for a, b in zip(query, r)), -i) for i, r in enumerate(rows)), reverse=True)[:3]
                        self.assertEqual(found[q].tolist(), [-i for _, i in expected])
                        self.assertEqual(scores[q].tolist(), [s for s, _ in expected])
            found, _ = retriever.dense_search(path, numpy.array(queries, numpy.float32), 20, block=3)
            self.assertEqual(found.shape, (3, 7))                                   # fewer chunks than k: all of them


class BaselinePromptTests(unittest.TestCase):
    def test_the_papers_prompt_is_kept_word_for_word_with_the_numbered_passages_in_front_of_the_question(self):
        q = {"question": "Which drug?", "options": {"A": "Aspirin", "B": "Insulin"}}
        prompt = baseline_rag.baseline_prompt(q, ["First {passage} text.", "Second text."])
        start, end = llm_only.PAPER_PROMPT.split("Here is the question:")
        self.assertTrue(prompt.startswith(start))
        self.assertIn("[1] First {passage} text.\n[2] Second text.\n\nHere is the question: Which drug?\nA. Aspirin\nB. Insulin", prompt)
        self.assertTrue(prompt.endswith(llm_only.ANSWER_FORMAT))
        self.assertEqual(prompt.count("Here is the question:"), 1)
        self.assertNotEqual(baseline_rag.prompt_sha256(), llm_only.prompt_sha256())


class MainTests(unittest.TestCase):
    def test_help_and_an_unknown_command(self):
        with mock.patch("builtins.print"):
            self.assertEqual(main.main([]), 0)
            self.assertEqual(main.main(["no-such-command"]), 2)

    def test_every_stage_has_its_command_and_the_help_lists_each(self):
        commands = {"prepare-medqa", "build-corpus", "build-index", "check-leakage", "retrieve", "baseline-rag", "models", "status", "llm-only", "evaluate", "compare"}
        self.assertEqual(set(main.COMMANDS), commands)
        self.assertTrue(all(re.search(rf"^\s*{c}\s", main.__doc__, re.M) for c in commands))      # 3.13 strips the docstring indentation
