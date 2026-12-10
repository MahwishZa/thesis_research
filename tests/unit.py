"""Unit tests: each function on small hand-made inputs, no network, no key, no credit."""
import gc
import gzip
import http.client
import importlib.util
import io
import json
import math
import os
import re
import struct
import sys
import tarfile
import tempfile
import unittest
import urllib.error
from unittest import mock

from src import main
from src.data import preprocessing
from src.evaluation import evaluate, metrics
from src.models import model
from src.models import embeddings
from src import runner
from src.models import filter as flt
from src.retrieval import corpus, indexer, retriever
from src import utils
from src.utils import read_jsonl, text_sha256, write_text



def run_closed(*args, **kwargs):
    """runner.run with the closed-book prompt, as the closed command uses it."""
    return runner.run(*args, make_prompt=runner.no_retrieval_prompt, **kwargs)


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
    def test_windows_move_96_words_share_32_and_the_last_one_ends_the_document(self):
        words = [f"w{i}" for i in range(300)]
        parts = corpus.chunk_windows(" ".join(words))
        self.assertEqual([len(p.split()) for p in parts], [128, 128, 108])
        self.assertEqual([p.split()[0] for p in parts], ["w0", "w96", "w192"])
        self.assertEqual(parts[1].split()[:32], parts[0].split()[-32:])
        self.assertEqual(parts[-1].split()[-1], "w299")                                  # nothing is lost at the end
        self.assertEqual(set(" ".join(parts).split()), set(words))

    def test_a_text_that_fits_one_window_or_ends_exactly_at_a_window_is_not_cut_again(self):
        self.assertEqual(corpus.chunk_windows("a b c"), ["a b c"])
        self.assertEqual(len(corpus.chunk_windows(" ".join(["x"] * 128))), 1)               # exactly one window
        self.assertEqual([len(p.split()) for p in corpus.chunk_windows(" ".join(["x"] * 224))], [128, 128])   # 96 + 128 ends it
        self.assertEqual([len(p.split()) for p in corpus.chunk_windows(" ".join(["x"] * 129))], [128, 33])
        self.assertEqual(corpus.chunk_windows(""), [])
        self.assertEqual(corpus.chunk_windows("w0 w1 w2 w3 w4 w5", max_words=4, overlap_words=1), ["w0 w1 w2 w3", "w3 w4 w5"])

    def test_a_document_is_cleaned_and_its_line_breaks_become_spaces(self):
        one, two = " ".join(f"a{i}" for i in range(100)), " ".join(f"b{i}" for i in range(100))
        chunks = corpus.Chunks("x")
        self.assertEqual(chunks.add_document("d", f"  {one}\r\n\r\n\r\n{two} "), 200)
        self.assertEqual([c["words"] for c in chunks.items], [128, 104])
        self.assertTrue(chunks.items[0]["text"].endswith("b27") and "\n" not in chunks.items[0]["text"])

    def test_the_pubmed_files_are_spread_over_the_whole_baseline_and_a_title_starts_the_text(self):
        files = corpus.spread_files(1334, 20)
        self.assertEqual((len(set(files)), files[0] < 70, files[-1] > 1264, files == sorted(files)), (20, True, True, True))
        self.assertEqual(corpus.spread_files(10, 10), list(range(1, 11)))
        with self.assertRaises(SystemExit):
            corpus.spread_files(10, 11)
        self.assertEqual(corpus.title_and_text("A title", "Text."), "A title. Text.")
        self.assertEqual(corpus.title_and_text("Is it? ", "Text."), "Is it? Text.")
        self.assertEqual(corpus.title_and_text("", "Text."), "Text.")

    def test_a_pmc_text_keeps_the_body_without_its_header_tables_and_reference_list(self):
        rule = "=" * 30
        head = f"\nJOURNAL INFORMATION\n{rule}\nNLM Title Abbreviation: J\n\nARTICLE INFORMATION\n{rule}\nPMCID: PMC1\n\n"
        text = head + f"\x9f{rule}\x9f\nIntroduction\nFirst paragraph.\nTable 1\tcol\tcol\n1\t2\t3\nSecond paragraph.\nReferences\n1 Smith J 2020\n2 Lee K 2021\n"
        self.assertEqual(corpus.pmc_body(text), ("Introduction\nFirst paragraph.\nSecond paragraph.", True))
        plain = head + f"{rule}\nBody only.\nreferences  \nA reference.\nMore text.\nREFERENCES\n1 Last."
        self.assertEqual(corpus.pmc_body(plain), ("Body only.\nreferences  \nA reference.\nMore text.", True))     # cut at the LAST such line
        self.assertEqual(corpus.pmc_body(head + f"{rule}\nNo list at all."), ("No list at all.", False))
        self.assertIsNone(corpus.pmc_body(head + "There is no third line of equal signs."))
        self.assertIsNone(corpus.pmc_body("Plain text without any rule."))

    def test_an_old_pmc_article_without_a_heading_loses_its_trailing_run_of_reference_lines(self):
        rule = "=" * 30
        head = f"\nJOURNAL INFORMATION\n{rule}\nX\n\nARTICLE INFORMATION\n{rule}\nPMCID: PMC1\n\n{rule}\n"
        refs = ["Kudo I Murakami M Prostaglandin E synthase J Biochem 2002 131 5", "12 Heynekamp JJ Weber WM Substituted stilbenes Bioorg Med Chem 2008 16 9",
                "3. Crofford LJ Clinical experience with COX-2 inhibitors Curr Pharm Des 2000 6 17", "Ikeda-Matsuo Y Ota A Microsomal synthase J Neurosci 2005 25",
                "Van der Berg JA Smith K A cohort study of trial outcomes Lancet 1999 354 1"]
        prose = "We measured the effect in 2004 and found a clear change.\nThe discussion follows."
        self.assertEqual(corpus.pmc_body(head + prose + "\n" + "\n".join(refs) + "\n\n"), (prose, True))
        self.assertEqual(corpus.pmc_body(head + prose + "\n" + "\n".join(refs[:4])), (prose + "\n" + "\n".join(refs[:4]), False))    # only four: kept
        self.assertEqual(corpus.pmc_body(head + "\n".join(refs) + "\n" + prose), ("\n".join(refs) + "\n" + prose, False))   # prose last: kept
        no_year = [r.replace("2002", "").replace("2008", "").replace("2000", "").replace("2005", "").replace("1999", "") for r in refs]
        self.assertEqual(corpus.pmc_body(head + prose + "\n" + "\n".join(no_year))[1], False)                                   # no year: not references
        self.assertEqual(corpus.pmc_body(head + prose + "\nLiterature Cited\n" + "\n".join(refs[:2])), (prose, True))          # other headings count

    def test_english_text_is_told_from_other_languages_by_its_common_words(self):
        english = "The patient was treated with the drug and the results of the trial were reported in the journal. " * 5
        self.assertTrue(corpus.is_english(english))
        self.assertFalse(corpus.is_english("肺癌 是 全世界 癌症 死亡 的 首要 原因 " * 20))
        self.assertFalse(corpus.is_english("El paciente fue tratado con el medicamento y los resultados del ensayo se publicaron en la revista. " * 5))
        self.assertFalse(corpus.is_english(""))
        self.assertFalse(corpus.is_english("xyz " * 2000 + english))                                                 # the first 2,000 words are what counts ...
        self.assertTrue(corpus.is_english(english * 25 + "xyz " * 10000))                                          # ... not the words after them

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
        self.assertEqual({(c["temperature"], c["seed"], c["max_tokens"]) for c in model.MODELS.values()}, {(0.0, 0, 2048)})

    def test_every_model_decodes_greedily_as_in_the_paper(self):
        for name, cfg in model.MODELS.items():
            with self.subTest(model=name):
                self.assertEqual((cfg["temperature"], cfg["seed"]), (0.0, 0))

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


    def test_the_report_gives_the_passages_each_rag_answer_was_given_and_nothing_for_a_closed_book_run(self):
        qs = [{"id": f"q{i}", "options": {"A": "", "B": ""}, "answer": "A"} for i in range(4)]
        preds = {"q0": {"pred": "A", "context_ids": ["a", "b", "c"]}, "q1": {"pred": "A", "context_ids": []}, "q2": {"pred": "B", "context_ids": ["a"]},
                 "q3": {"pred": "A", "context_ids": ["a", "b"]}}
        r = evaluate.report(qs, preds)
        self.assertEqual((r["passages_per_question"], r["questions_without_passages"]), (1.5, 1))
        closed = evaluate.report(qs, {"q0": {"pred": "A"}})
        self.assertEqual((closed["passages_per_question"], closed["questions_without_passages"]), (None, None))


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
                         ("ncbi/MedCPT-Article-Encoder", {"article": 512, "query": 512}, 768))

    def test_medcpt_is_the_only_encoder_query_encoder_and_reranker(self):
        self.assertEqual(sorted(indexer.ENCODERS), ["medcpt"])                            # the paper's retriever; BM25 and BGE were removed
        self.assertEqual(sorted(retriever.QUERY_ENCODERS), ["medcpt"])
        self.assertEqual(sorted(retriever.RERANKERS), ["medcpt"])
        made = []

        class Recorder:
            def __init__(self, kind):
                made.append(kind)
        with mock.patch.object(indexer, "MedCPT", Recorder), mock.patch.object(retriever, "MedCPT", Recorder):
            indexer.ENCODERS["medcpt"]()                                                  # the library is encoded with the article encoder
            retriever.QUERY_ENCODERS["medcpt"]()                                          # and searched with the query encoder
        self.assertEqual(made, ["article", "query"])


class RetrievalTests(unittest.TestCase):
    def test_method_names_are_medcpt_alone_or_with_one_mode(self):
        self.assertEqual(retriever.parse_method("medcpt"), (["medcpt"], None))
        self.assertEqual(retriever.parse_method("medcpt.rat"), (["medcpt"], "rat"))
        self.assertEqual(retriever.parse_method("medcpt.bal"), (["medcpt"], "bal"))
        self.assertEqual(retriever.parse_method("medcpt.baseline"), (["medcpt"], "baseline"))
        for bad in ("bm25", "bge", "bge.rat", "bm25.rat", "bm25.bal", "bge.bal", "medcpt+bge.rank", "medcpt.rank", "medcpt.ce", "medcpt.", ".rat", "medcpt.rat.bal", "", "rat", "bal", "rag2", "medcpt.rag2"):                       # the old name of the baseline method is no method any more
            with self.assertRaises(SystemExit, msg=bad):
                retriever.parse_method(bad)

    def test_rerank_orders_by_the_scorer_keeps_k_ties_keep_the_pool_order_and_batches_do_not_matter(self):
        class Scorer:
            calls = 0

            def score(self, query, passages):
                Scorer.calls += 1
                return [{"a": 1.0, "b": 3.0, "c": 3.0, "d": 2.0, "e": 0.5}[p] for p in passages]
        pool = [("x1", 0.9), ("x2", 0.8), ("x3", 0.7), ("x4", 0.6), ("x5", 0.5)]
        text = {"x1": "a", "x2": "b", "x3": "c", "x4": "d", "x5": "e"}
        for size in (1, 2, 32):
            self.assertEqual(retriever.rerank("q", pool, Scorer(), text, 3, size), [("x2", 3.0), ("x3", 3.0), ("x4", 2.0)])
        self.assertEqual(Scorer.calls, 5 + 3 + 1)
        class Short:
            def score(self, query, passages):
                return [1.0]
        with self.assertRaises(SystemExit):
            retriever.rerank("q", pool, Short(), text, 3)

    def test_the_reasoning_query_drops_the_answer_lines_and_keeps_the_reasoning(self):
        self.assertEqual(retriever.rationale_query("Step one.\n\nStep two: answer is hard.\n**Answer: B.**\n"), "Step one.\n\nStep two: answer is hard.")
        self.assertEqual(retriever.rationale_query("Reasoning.\nFinal Answer: C\n answer: C"), "Reasoning.")
        self.assertEqual(retriever.rationale_query("No answer line, only reasoning about the answer."), "No answer line, only reasoning about the answer.")
        self.assertEqual(retriever.rationale_query("Answer: A"), "")
        self.assertEqual(retriever.rationale_query(None), "")

    def test_interleave_takes_one_hit_from_each_list_in_turn_and_stops_at_k(self):
        lists = [[("a1", 3), ("a2", 2), ("a3", 1)], [("b1", 3)], [("c1", 3), ("c2", 2)]]
        self.assertEqual([h for h, _ in retriever.interleave(lists, 5)], ["a1", "b1", "c1", "a2", "c2"])
        self.assertEqual([h for h, _ in retriever.interleave(lists, 2)], ["a1", "b1"])
        self.assertEqual(len(retriever.interleave(lists, 99)), 6)
        self.assertEqual(retriever.interleave([], 3), [])
        self.assertEqual(retriever.interleave([[], []], 3), [])

    def test_the_files_a_search_depends_on_are_those_of_the_medcpt_index(self):
        report = {"medcpt": {"files": {"embeddings.npy": {"sha256": "b"}, "ids.txt": {"sha256": "c"}}}}
        self.assertEqual(retriever.search_files(report, "medcpt"), {"embeddings.npy": "b", "ids.txt": "c"})
        self.assertEqual(retriever.search_files(report, "medcpt.baseline"), {"embeddings.npy": "b", "ids.txt": "c"})
        with self.assertRaises(KeyError):
            retriever.search_files({}, "medcpt")
        with self.assertRaises(SystemExit):
            retriever.search_files(report, "bm25")

    def test_a_saved_search_is_stale_when_the_questions_the_index_or_the_reasoning_changed(self):
        with tempfile.TemporaryDirectory() as d:
            rationales = os.path.join(d, "closed.jsonl")
            with open(rationales, "w", encoding="utf-8", newline="\n") as f:
                f.write("{}\n")
            report = {"medcpt": {"files": {"embeddings.npy": {"sha256": "b"}}}}
            meta = {"question_file_sha256": "q", "index_files": {"embeddings.npy": "b"}}
            reasoning = {**meta, "rationales": {"file": rationales, "sha256": utils.file_sha256(rationales)}}
            self.assertIsNone(retriever.search_problem("medcpt", meta, report, "q"))
            self.assertIsNone(retriever.search_problem("medcpt.baseline", reasoning, report, "q"))
            self.assertIn("other questions", retriever.search_problem("medcpt", meta, report, "other"))
            self.assertIn("another index", retriever.search_problem("medcpt", {**meta, "index_files": {"embeddings.npy": "x"}}, report, "q"))
            self.assertIn("not built", retriever.search_problem("medcpt", meta, {}, "q"))
            self.assertIn("other rationales", retriever.search_problem("medcpt.rat", {**meta, "rationales": {"file": rationales, "sha256": "0"}}, report, "q"))
            self.assertIn("other rationales", retriever.search_problem("medcpt.baseline", meta, report, "q"))                      # no record of them
            os.remove(rationales)
            self.assertIn("other rationales", retriever.search_problem("medcpt.rat", reasoning, report, "q", d))                  # the run is gone
            moved = os.path.join(d, "results", "no_retrieval", "medqa", "validation", "m", "predictions.jsonl")
            os.makedirs(os.path.dirname(moved))
            with open(moved, "w", encoding="utf-8", newline="\n") as f:
                f.write("{}\n")                                                        # the same content in a renamed folder
            self.assertIsNone(retriever.search_problem("medcpt.rat", reasoning, report, "q", os.path.join(d, "results")))
            self.assertIsNone(retriever.search_problem("medcpt.baseline", reasoning, report, "q", os.path.join(d, "results")))
            with open(moved, "w", encoding="utf-8", newline="\n") as f:
                f.write("{ }\n")                                                       # changed content: not the same run
            self.assertIn("other rationales", retriever.search_problem("medcpt.rat", reasoning, report, "q", os.path.join(d, "results")))


class SearchTests(unittest.TestCase):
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
                        expected = sorted(((sum(a * b for a, b in zip(query, r, strict=True)), -i) for i, r in enumerate(rows)), reverse=True)[:3]
                        self.assertEqual(found[q].tolist(), [-i for _, i in expected])
                        self.assertEqual(scores[q].tolist(), [s for s, _ in expected])
            found, _ = retriever.dense_search(path, numpy.array(queries, numpy.float32), 20, block=3)
            self.assertEqual(found.shape, (3, 7))                                   # fewer chunks than k: all of them
            whole = retriever.dense_search(path, numpy.array(queries, numpy.float32), 3, block=3)
            for group in (1, 2):                                                    # queries scored in groups: the same rows and scores
                grouped = retriever.dense_search(path, numpy.array(queries, numpy.float32), 3, block=3, max_queries=group)
                self.assertEqual((grouped[0].tolist(), grouped[1].tolist()), (whole[0].tolist(), whole[1].tolist()))
            for block in (2, 100):                                                  # only the rows 2 to 5, numbered in the whole matrix
                found, scores = retriever.dense_search(path, numpy.array(queries, numpy.float32), 2, block=block, start=2, stop=5)
                self.assertEqual(found[0].tolist(), [2, 4])                         # query (1,0,0): rows 2 and 4 tie at 2, the lower row first
                self.assertEqual(found[1].tolist(), [2, 3])                         # query (0,0,1): nothing points that way in rows 2 to 4; ties to the lower rows
                self.assertEqual(found[2].tolist(), [2, 3])                         # query (1,1,0): rows 2, 3 and 4 all score 2, the lower rows win
                self.assertEqual(scores[1].tolist(), [0.0, 0.0])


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


class FilterLabelTests(unittest.TestCase):
    def test_perplexity_is_exp_of_minus_the_mean_log_probability_and_none_without_log_probabilities(self):
        self.assertAlmostEqual(flt.perplexity({"logprob_sum": -6.0, "logprob_tokens": 3}), math.exp(2.0))
        self.assertIsNone(flt.perplexity({}))
        self.assertIsNone(flt.perplexity({"logprob_sum": -1.0, "logprob_tokens": 0}))

    def test_tau_selects_the_top_quarter_of_the_differences(self):
        values = [5.0, -1.0, 3.0, 0.0, 9.0, 2.0, 7.0, 1.0]
        tau = flt.threshold(values)
        self.assertEqual((tau, sorted(v for v in values if v >= tau)), (7.0, [7.0, 9.0]))
        ten = [float(i) for i in range(10)]
        self.assertEqual(flt.threshold(ten), 7.0)                         # a quarter of 10 is 2.5: three are selected (never fewer than a quarter)
        self.assertEqual(flt.threshold([4.0]), 4.0)                      # at least one is selected
        self.assertEqual(flt.threshold([1.0, 1.0, 1.0, 1.0]), 1.0)       # a tie selects all of them
        self.assertIsNone(flt.threshold([]))

    def test_the_decision_tree_of_the_papers_figure_2_in_all_eight_cases(self):
        label = flt.label_pair
        self.assertEqual([label(True, True, 5.0, 3.0), label(True, True, 1.0, 3.0), label(True, False, 5.0, 3.0), label(True, False, 1.0, 3.0)],
                         ["helpful", "discard", "not_helpful", "not_helpful"])
        self.assertEqual([label(False, True, 5.0, 3.0), label(False, True, 1.0, 3.0), label(False, False, 5.0, 3.0), label(False, False, 1.0, 3.0)],
                         ["helpful", "helpful", "not_helpful", "discard"])
        self.assertEqual(label(True, True, 5.0, None), "discard")                  # no threshold: the perplexity test is never passed
        self.assertEqual(label(False, False, None, 3.0), "discard")
        self.assertEqual(label(True, True, 3.0, 3.0), "helpful")                   # "at least tau"

    def test_labels_come_from_the_two_answers_and_the_perplexity_difference_of_each_pair(self):
        questions = [{"id": "q0", "answer": "A"}, {"id": "q1", "answer": "B"}]
        closed = {"q0": {"pred": "A", "logprob_sum": -10.0, "logprob_tokens": 10}, "q1": {"pred": "A", "logprob_sum": -20.0, "logprob_tokens": 10}}

        def pair(q, rank, pred, mean):
            return {"question_id": q, "chunk_id": f"c-{q}-{rank}", "rank": rank, "pred": pred, "logprob_sum": -mean * 10, "logprob_tokens": 10}
        pairs = {"q0#1": pair("q0", 1, "A", 0.5), "q0#2": pair("q0", 2, "B", 0.5), "q1#1": pair("q1", 1, "B", 1.0), "q1#2": pair("q1", 2, "A", 1.0),
                 "q9#1": pair("q9", 1, "A", 1.0)}                                  # a pair whose question has no closed-book answer is left out
        rows, report = flt.make_labels(questions, closed, pairs, share=0.25)
        by_id = {r["id"]: r for r in rows}
        self.assertEqual(sorted(by_id), ["q0#1", "q0#2", "q1#1", "q1#2"])
        self.assertAlmostEqual(by_id["q0#1"]["delta_ppl"], math.exp(1.0) - math.exp(0.5), places=5)       # confidence rose a little: below tau
        self.assertEqual({k: v["label"] for k, v in by_id.items()},
                         {"q0#1": "discard", "q0#2": "not_helpful", "q1#1": "helpful", "q1#2": "not_helpful"})
        self.assertEqual(report["tau"], by_id["q1#1"]["delta_ppl"])                # the top quarter of 4 differences: the two largest tie
        self.assertEqual((report["pairs"], report["labels"], report["pairs_with_perplexity"]), (4, {"helpful": 1, "not_helpful": 2, "discard": 1}, 4))
        self.assertEqual((report["closed_book_accuracy"], report["with_passage_accuracy"]), (0.5, 0.5))
        without = {k: {x: y for x, y in v.items() if not x.startswith("logprob")} for k, v in pairs.items()}
        rows, report = flt.make_labels(questions, closed, without)
        self.assertEqual((report["tau"], report["pairs_with_perplexity"], {r["id"]: r["label"] for r in rows}["q0#1"]), (None, 0, "discard"))

    def test_one_pseudo_question_per_passage_with_the_question_and_the_passage_named(self):
        qs = [{"id": "q0", "question": "Q", "options": {"A": "x"}, "answer": "A"}]
        pairs = flt.pair_questions(qs, {"q0": ["c1", "c2", "c3"]}, 2)
        self.assertEqual([(p["id"], p["question_id"], p["chunk_id"], p["rank"]) for p in pairs], [("q0#1", "q0", "c1", 1), ("q0#2", "q0", "c2", 2)])
        self.assertEqual(pairs[0]["options"], {"A": "x"})


class SignalCheckTests(unittest.TestCase):
    """auc_rank, bootstrap_auc and signal_row: the numbers behind `filter-check`."""

    def test_the_rank_auc_is_the_chance_that_a_helpful_item_scores_above_a_not_helpful_one_with_ties_half(self):
        self.assertEqual(flt.auc_rank([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
        self.assertEqual(flt.auc_rank([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0)
        self.assertEqual(flt.auc_rank([0.5, 0.5, 0.5, 0.5], [1, 0, 1, 0]), 0.5)                 # all tied: a coin
        self.assertIsNone(flt.auc_rank([0.1, 0.2], [1, 1]))                                      # one kind only: no AUC
        self.assertIsNone(flt.auc_rank([], []))

    def test_the_rank_auc_equals_comparing_every_pair_also_with_many_ties(self):
        import random
        rng = random.Random(7)
        for size in (2, 5, 30, 200):
            scores = [rng.choice([0.1, 0.2, 0.3, 0.5, 0.9]) for _ in range(size)]            # few values: many ties
            targets = [rng.choice([0, 1]) for _ in range(size)]
            if len(set(targets)) < 2:
                continue
            pos, neg = [s for s, t in zip(scores, targets, strict=True) if t], [s for s, t in zip(scores, targets, strict=True) if not t]
            every_pair = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
            self.assertAlmostEqual(flt.auc_rank(scores, targets), every_pair, places=12)

    def test_quality_reports_the_same_auc_as_the_rank_form(self):
        probabilities, targets = [0.9, 0.4, 0.4, 0.2, 0.7], [1, 1, 0, 0, 0]
        self.assertEqual(flt.quality(probabilities, targets)["auc"], round(flt.auc_rank(probabilities, targets), 4))

    def test_the_interval_draws_whole_questions_again_and_is_the_same_for_the_same_seed(self):
        groups = [f"q{i // 3}" for i in range(60)]                                              # 20 questions with 3 pairs each
        targets = [1 if (i // 3) % 2 else 0 for i in range(60)]                                   # a question's pairs share their label
        perfect, backwards, constant = [float(t) for t in targets], [1.0 - t for t in targets], [0.5] * 60
        self.assertEqual(flt.bootstrap_auc(perfect, targets, groups, 200, 0), (1.0, 1.0))
        self.assertEqual(flt.bootstrap_auc(backwards, targets, groups, 200, 0), (0.0, 0.0))
        self.assertEqual(flt.bootstrap_auc(constant, targets, groups, 200, 0), (0.5, 0.5))
        noisy = [(i * 7919) % 101 / 101 for i in range(60)]
        first, point = flt.bootstrap_auc(noisy, targets, groups, 300, 3), flt.auc_rank(noisy, targets)
        self.assertEqual(first, flt.bootstrap_auc(noisy, targets, groups, 300, 3))
        self.assertNotEqual(first, flt.bootstrap_auc(noisy, targets, groups, 300, 4))             # another seed draws other questions
        self.assertLess(first[0], point - 0.05)                                                    # 20 questions: an interval about 0.2 wide, from the 2.5th
        self.assertGreater(first[1], point + 0.05)                                                 # to the 97.5th percentile (not to the median)

    def test_the_whole_question_is_drawn_not_single_pairs(self):
        # the three pairs of a question carry one score, so a draw of single pairs would give a narrower interval than a draw of questions
        groups = [f"q{i // 3}" for i in range(60)]
        targets = [1 if (i // 3) % 2 else 0 for i in range(60)]
        scores = [((i // 3) * 7919) % 101 / 101 for i in range(60)]
        by_question = flt.bootstrap_auc(scores, targets, groups, 400, 1)
        by_pair = flt.bootstrap_auc(scores, targets, [f"p{i}" for i in range(60)], 400, 1)
        self.assertGreater(by_question[1] - by_question[0], by_pair[1] - by_pair[0])

    def test_a_row_says_above_below_or_no_signal_from_its_interval(self):
        groups = [f"q{i}" for i in range(40)]
        targets = [i % 2 for i in range(40)]
        up = flt.signal_row("f", [float(t) for t in targets], targets, groups, 100, 0)
        down = flt.signal_row("f", [-float(t) for t in targets], targets, groups, 100, 0)
        none = flt.signal_row("f", [0.5] * 40, targets, groups, 100, 0)
        self.assertEqual((up["auc"], up["reading"]), (1.0, "above 0.5"))
        self.assertEqual((down["auc"], down["reading"]), (0.0, "below 0.5"))
        self.assertEqual((none["auc"], none["ci95"], none["reading"]), (0.5, [0.5, 0.5], "interval includes 0.5: no signal shown"))


class RagFilterTests(unittest.TestCase):
    def test_the_filter_input_is_the_authors_text_with_the_question_and_its_options(self):
        q = {"question": "Which drug?", "options": {"A": "Aspirin", "B": "Insulin"}}
        self.assertEqual(flt.filter_input(q, "Aspirin lowers fever."),
                         "Given the following evidence, determine whether it helps answer the provided question.\n\n"
                         "Evidence: Aspirin lowers fever.\n\nQuestion: Which drug?\nA. Aspirin\nB. Insulin")

    def test_about_a_tenth_of_the_questions_are_held_out_by_their_id_alone(self):
        ids = [f"medqa-train-{i:05d}" for i in range(2000)]
        held = [i for i in ids if flt.held_out(i)]
        self.assertTrue(150 < len(held) < 250)
        self.assertEqual(held, [i for i in ids if flt.held_out(i)])                 # the same ones every time
        self.assertTrue(all(not flt.held_out(i, 0.0) for i in ids[:50]) and all(flt.held_out(i, 1.0) for i in ids[:50]))

    def test_discarded_pairs_are_not_trained_on_and_a_question_is_either_trained_on_or_held_out_never_both(self):
        ids = [f"medqa-train-{i:05d}" for i in range(300)]
        questions = [{"id": i, "question": "Q", "options": {"A": "x"}, "answer": "A"} for i in ids]
        labels = [{"question_id": i, "chunk_id": f"c{r}", "label": ["helpful", "not_helpful", "discard"][r % 3]} for i in ids for r in range(3)]
        texts = {f"c{r}": f"passage {r}" for r in range(3)}
        train, held = flt.training_examples(labels, questions, texts)
        self.assertEqual(len(train) + len(held), 600)                                      # 2 of 3 labels per question, discard left out
        self.assertEqual({t for _, t, _ in train + held}, {0, 1})
        self.assertFalse({i for _, _, i in train} & {i for _, _, i in held})
        self.assertTrue(all(flt.held_out(i) for _, _, i in held) and not any(flt.held_out(i) for _, _, i in train))
        self.assertTrue(all("passage 2" not in text for text, _, _ in train + held))

    def test_quality_measures_accuracy_recall_and_auc_from_the_definitions(self):
        q = flt.quality([0.9, 0.5, 0.3, 0.2, 0.6], [1, 1, 0, 0, 0])
        self.assertEqual((q["accuracy"], q["recall"], q["predicted_helpful"]), (0.6, 0.5833, 2))
        self.assertEqual((q["recall_helpful"], q["recall_not_helpful"]), (0.5, 0.6667))                                   # 1 of 2 helpful kept, 2 of 3 others dropped      # 0.5 is not above the threshold
        self.assertAlmostEqual(q["auc"], 5 / 6, places=3)                                # 6 positive-negative pairs, 5 ranked right
        self.assertEqual(flt.quality([0.5, 0.5], [1, 0])["auc"], 0.5)               # a tie counts half
        self.assertIsNone(flt.quality([0.9, 0.8], [1, 1])["auc"])                   # one class only
        self.assertEqual(flt.quality([], [])["accuracy"], None)

    def test_the_cut_off_is_the_value_with_the_best_recall_and_a_constant_filter_has_none(self):
        # helpful pairs score 0.6, 0.7, 0.8; not helpful 0.2, 0.3, 0.65: a cut-off of 0.5 gets 5 of 6 right, a cut-off of 0.65 gets 5 of 6 too, 0.3 gets 5/6
        probabilities, targets = [0.6, 0.7, 0.8, 0.2, 0.3, 0.65], [1, 1, 1, 0, 0, 0]
        cut, score = flt.choose_threshold(probabilities, targets)
        self.assertEqual(flt.quality(probabilities, targets, cut)["recall"], score)
        self.assertEqual(score, max(flt.quality(probabilities, targets, c)["recall"] for c in probabilities))
        self.assertEqual(cut, 0.3)                                                            # the lowest cut-off among the best (a tie goes to the lower)
        # a filter that gives every pair the same score has a recall of 0.5 at the fixed cut-off 0.5 whatever the labels are
        self.assertEqual(flt.quality([0.6] * 4, [1, 1, 0, 0], 0.5)["recall"], 0.5)
        # but with a ranking that is right and every score below 0.5, the chosen cut-off finds it
        low = [0.30, 0.35, 0.10, 0.12]
        self.assertEqual(flt.quality(low, [1, 1, 0, 0], 0.5)["recall"], 0.5)
        self.assertEqual(flt.choose_threshold(low, [1, 1, 0, 0]), (0.12, 1.0))
        self.assertEqual(flt.choose_threshold([0.1, 0.2], [1, 1]), (None, None))                # one kind only: no cut-off to choose

    def test_the_probability_is_the_softmax_of_the_two_label_logits(self):
        self.assertAlmostEqual(flt.helpful_probability(2.0, 2.0), 0.5)
        self.assertAlmostEqual(flt.helpful_probability(math.log(3), 0.0), 0.75)
        self.assertEqual(flt.helpful_probability(1000.0, 0.0), 1.0)                  # no overflow


class MainTests(unittest.TestCase):
    def test_help_and_an_unknown_command(self):
        with mock.patch("builtins.print"):
            self.assertEqual(main.main([]), 0)
            self.assertEqual(main.main(["--help"]), 0)
            self.assertEqual(main.main(["no-such-command"]), 2)

    def test_an_unknown_command_is_named_on_stderr_and_the_help_alone_is_not_an_error(self):
        with mock.patch("builtins.print") as shown:
            main.main(["no-such-command"])
        self.assertTrue(any(c.args == ("unknown command 'no-such-command'",) and c.kwargs.get("file") is sys.stderr for c in shown.call_args_list))
        with mock.patch("builtins.print") as shown:
            main.main(["--help"])
        self.assertFalse(any("unknown command" in str(c) for c in shown.call_args_list))

    def test_every_stage_has_its_command_and_the_help_lists_each(self):
        commands = {"prepare-medqa", "build-corpus", "build-index", "check-leakage", "audit-corpus", "retrieve", "no_retrieval", "standard", "baseline",
                    "filter-labels", "filter-train", "filter-apply", "filter-check", "evaluate", "compare", "models"}
        self.assertEqual(set(main.COMMANDS), commands)
        self.assertTrue(all(re.search(rf"^\s*{c}\s", main.__doc__, re.M) for c in commands))      # 3.13 strips the docstring indentation
