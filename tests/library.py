"""Tests of src/data/, src/retrieval/corpus.py and src/retrieval/indexer.py: the question sets, the library (corpus sources, chunks, leakage check, audit) and the dense index. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
import gzip
import hashlib
import json
import os
import struct
import tempfile
import unittest
import urllib.error
import urllib.parse
from pathlib import Path
from unittest import mock

from src import utils
from src.utils import file_sha256, read_json, read_jsonl, write_json
from tests.offline import (
    CORPUS,
    PUBMED_XML,
    FakeEncoder,
    FakeHub,
    fake_vector,
    logs_of,
    medqa_row,
    write_corpus,
    write_questions,
)
from src.models.embeddings import article_input
from src.data import preprocessing
from src.models import embeddings
from src.retrieval import corpus
from src.retrieval import indexer
from src.retrieval import retriever


class MedqaTests(unittest.TestCase):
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


class PrepareMedqaTests(unittest.TestCase):
    def run_command(self, hub, data, *args, pins=None):
        with mock.patch.object(utils, "http_json", hub.listing), mock.patch.object(utils, "fetch", hub.fetch), \
                mock.patch.object(corpus, "MEDQA_REVISION", None), mock.patch.object(preprocessing, "MEDQA_SHA256", pins or {}):
            return preprocessing.prepare_medqa_main(["--data", data, *args])


    def test_a_changed_raw_file_is_downloaded_again_and_a_pinned_hash_is_enforced(self):
        hub = FakeHub()
        with tempfile.TemporaryDirectory() as d:
            self.run_command(hub, d)
            with open(os.path.join(d, "raw", "evaluation", "medqa", "questions", "train.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(medqa_row("edited")) + "\n")
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 6)
            self.run_command(hub, d, "--revision", "another-commit")                # raw files of another commit are not reused
            self.assertEqual(len(hub.downloads), 9)
            manifest_path = os.path.join(d, "raw", "evaluation", "medqa", "manifest.json")
            with open(manifest_path, encoding="utf-8") as f:
                manifest = json.load(f)
            write_json(manifest_path, {**manifest, "repo": "someone/else"})       # nor raw files of another dataset
            self.run_command(hub, d)
            self.assertEqual(len(hub.downloads), 12)
            with self.assertRaises(SystemExit):
                self.run_command(hub, d, pins={"test": "0" * 64})


class CorpusTests(unittest.TestCase):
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


class CorpusSourceTests(unittest.TestCase):
    def test_a_downloaded_file_is_reused_only_when_intact_and_a_pinned_hash_is_enforced(self):
        def fake(url, path, resume=False, log=None):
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
            self.assertFalse(os.path.exists(path))                                            # the wrong bytes do not stay: the next try downloads again
            self.assertEqual(utils.url_download(d, "https://example.invalid/a.tar.gz", entry["sha256"], False, log)[1]["sha256"], entry["sha256"])


class RecursiveChunkingTests(unittest.TestCase):


    def test_a_larger_pubmed_sample_keeps_the_files_of_the_first_build(self):
        first = corpus.pubmed_file_numbers(1334, 20)
        self.assertEqual(first, corpus.spread_files(1334, 20))
        many = corpus.pubmed_file_numbers(1334, 55)
        self.assertEqual((len(many), len(set(many)), set(first) <= set(many), many == sorted(many)), (55, 55, True, True))
        self.assertTrue(set(corpus.pubmed_file_numbers(1334, 45)) < set(many))                   # a larger sample keeps every file of a smaller one
        self.assertEqual(corpus.van_der_corput(0), 0.0)
        self.assertEqual([corpus.van_der_corput(i) for i in range(1, 5)], [0.5, 0.25, 0.75, 0.125])
        self.assertTrue(all(1 <= n <= 1334 for n in many))
        self.assertEqual(corpus.pubmed_file_numbers(1334, 55), many)
        with self.assertRaises(SystemExit):
            corpus.pubmed_file_numbers(30, 31)

    def test_the_library_size_line_says_how_far_the_target_of_three_percent_is(self):
        target = int(corpus.TARGET_SHARE * corpus.PAPER_CHUNKS)
        part = {"textbooks": {"chunks": 100}, "cpg": {"chunks": 200}}
        self.assertEqual(corpus.library_size(part), (300, ["pubmed", "pmc"]))
        self.assertIn("not built yet: pubmed, pmc", corpus.library_size_line(part))
        full = {s: {"chunks": target // 4 - 1} for s in corpus.SOURCES}
        self.assertIn("4 chunks short", corpus.library_size_line(full))
        full["pmc"]["chunks"] += 4
        self.assertIn("the target is reached", corpus.library_size_line(full))


class BuildCorpusTests(unittest.TestCase):
    def test_the_textbooks_are_downloaded_once_chunked_and_reported(self):
        hub = FakeHub()
        with tempfile.TemporaryDirectory() as d:
            with mock.patch.object(utils, "http_json", hub.listing), mock.patch.object(utils, "fetch", hub.fetch), \
                    mock.patch.object(corpus, "MEDQA_REVISION", None), mock.patch.object(corpus, "TEXTBOOKS_SHA256", {}):
                corpus.build_corpus_main(["--data", d, "--skip-decontamination"])
                corpus.build_corpus_main(["--data", d, "--skip-decontamination"])
                self.assertEqual(len(hub.downloads), 1)
                self.assertTrue(hub.downloads[0].endswith(f"/resolve/{hub.REVISION}/corpus/train.jsonl"))
                chunks = read_jsonl(os.path.join(d, "processed", "corpus", "textbooks.jsonl"))
                self.assertEqual([(c["id"], c["words"], c["text"].split()[0]) for c in chunks],
                                 [("textbook-anatomy_gray-00000", 128, "alpha0"), ("textbook-anatomy_gray-00001", 128, "alpha128"),
                                  ("textbook-anatomy_gray-00002", 44, "alpha256")])         # one unbroken text of 300 words: cut every 128 words, nothing shared
                with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                    report = json.load(f)["textbooks"]
                self.assertEqual((report["books"], report["chunks"], report["empty_books"], report["words_in_books"]), (2, 3, ["empty"], 300))
                self.assertEqual(report["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "textbooks.jsonl")))
                self.assertEqual(report["source"]["revision"], hub.REVISION)
                with mock.patch.object(corpus, "TEXTBOOKS_SHA256", {"textbooks": "0" * 64}), self.assertRaises(SystemExit):
                    corpus.build_corpus_main(["--data", d, "--skip-decontamination"])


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
        return corpus.build_corpus_main(["--data", d, "--source", "pmc", "--pmc-articles", "6", "--skip-decontamination", *args])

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
        real = self.bucket.http_bytes

        def without_text(url):
            if url.endswith(".txt"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            return real(url)
        with mock.patch.object(utils, "http_bytes", without_text):                                         # one missing text file must not stop the whole download
            self.assertEqual(corpus.pmc_article("PMC4000001.1"), (None, "no_text_file"))
        meta, text = self.bucket.articles["PMC11000002.1"]
        self.bucket.articles["PMC11000002.1"] = (meta, text + "changed")                                   # the file no longer matches its MD5
        with self.assertRaises(SystemExit):
            corpus.pmc_article("PMC11000002.1")
        self.bucket.articles["PMC11000003.1"] = (self.bucket.articles["PMC11000003.1"][0], "\x9f")          # (a text that is not UTF-8 is skipped)
        meta = self.bucket.articles["PMC11000003.1"][0]
        self.bucket.articles["PMC11000003.1"] = (meta | {"text_url": f"s3://x/y.txt?md5={hashlib.md5(b'abc').hexdigest()}"}, "abc")
        self.assertEqual(corpus.pmc_article("PMC11000003.1")[1], None)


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


class CorpusSourceBuildTests(unittest.TestCase):
    def fake_fetch(self, url, path, resume=False, log=None):
        self.downloads.append(url)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if url.endswith(corpus.GUIDELINES_FILE):
            sentence = "The treatment of the patient is based on the guideline and the evidence for the use of the drug in the first line of care. "
            records = [{"id": "g1", "source": "who", "title": "Care of adults", "clean_text": sentence * 6 + "\n\n" + sentence * 6, "url": "https://example.invalid/g1"},
                       {"id": "g2", "source": "nice", "title": "Too short", "clean_text": "A short note."},
                       {"id": "g3", "source": "cma", "title": "Francais", "clean_text": "Le traitement du patient est fonde sur la recommandation et les donnees pour l usage du medicament. " * 8},
                       {"id": "g4", "source": "who", "title": "", "clean_text": sentence * 3}]
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
        else:
            with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as f:
                f.write(PUBMED_XML.encode())

    def md5_listing(self, url):
        return f"MD5({url.rsplit('/', 1)[-1][:-4]})= {self.md5}\n"

    def build(self, d, *args):
        listing = lambda url: {"sha": "0123456789abcdef0123456789abcdef01234567", "siblings": [{"rfilename": corpus.GUIDELINES_FILE}, {"rfilename": "README.md"}]}      # noqa: E731
        with mock.patch.object(utils, "fetch", self.fake_fetch), mock.patch.object(utils, "http_text", self.md5_listing), mock.patch.object(utils, "http_json", listing), \
                mock.patch.object(corpus, "GUIDELINES_REVISION", None), mock.patch.object(corpus, "GUIDELINES_SHA256", {}):
            return corpus.build_corpus_main(["--data", d, "--skip-decontamination", *args])

    def test_heading_marks_go_and_the_heading_words_stay(self):
        self.assertEqual(corpus.strip_heading_marks("## Treatment\nGive drug. # Dose\nTen mg"), "Treatment\nGive drug. Dose\nTen mg")
        self.assertEqual(corpus.strip_heading_marks("Item #5 and C# code"), "Item #5 and C# code")           # a # that is not a heading mark stays
        self.assertEqual(corpus.strip_heading_marks("###### Six"), "Six")
        self.assertEqual(corpus.strip_heading_marks("####### seven"), "####### seven")                        # seven is not a markdown heading

    def test_cpg_and_pubmed_sections_join_the_report_and_keep_the_others(self):
        self.downloads = []
        with tempfile.TemporaryDirectory() as d:
            write_json(os.path.join(d, "processed", "corpus", "report.json"), {"textbooks": {"chunks": 3}})
            self.build(d, "--source", "cpg")
            cpg = read_jsonl(os.path.join(d, "processed", "corpus", "cpg.jsonl"))
            self.assertEqual([c["id"] for c in cpg], ["cpg-000000-00000", "cpg-000000-00001", "cpg-000000-00002", "cpg-000003-00000"])      # g1 is three chunks; g2 (too short) and g3 (not English) are skipped
            self.assertTrue(cpg[0]["text"].startswith("Care of adults. The treatment of the patient"))
            self.assertEqual((cpg[0]["origin"], cpg[0]["url"], cpg[3]["origin"], cpg[0]["source"]), ("who", "https://example.invalid/g1", "who", "cpg"))
            self.assertTrue(all(c["words"] <= corpus.MAX_WORDS for c in cpg))
            with tempfile.TemporaryDirectory() as m:
                self.fake_fetch("https://example.invalid/x.xml.gz", os.path.join(m, "x.xml.gz"))
                with open(os.path.join(m, "x.xml.gz"), "rb") as f:
                    self.md5 = hashlib.md5(f.read()).hexdigest()
            self.downloads = []
            self.build(d, "--source", "pubmed", "--pubmed-files", "2")
            self.assertEqual(self.downloads, [corpus.PUBMED_BASELINE + "pubmed26n0334.xml.gz", corpus.PUBMED_BASELINE + "pubmed26n1001.xml.gz"])
            pubmed = read_jsonl(os.path.join(d, "processed", "corpus", "pubmed.jsonl"))
            self.assertEqual([(c["id"], c["pmid"], c["mesh"], c["year"]) for c in pubmed], [("pubmed-101-00000", "101", ["Aspirin"], "2025")])
            self.assertEqual(pubmed[0]["text"], "Aspirin and pain. Background: Pain is common in adults and it lowers the quality of life of many people in every year of their lives. Results: Aspirin helped.")
            with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                report = json.load(f)
            self.assertEqual(report["textbooks"], {"chunks": 3})
            self.assertEqual((report["cpg"]["documents"], report["cpg"]["documents_chunked"], report["cpg"]["under_50_words_skipped"], report["cpg"]["not_english_skipped"]), (4, 2, 1, 1))
            self.assertEqual(report["cpg"]["source"]["fields_found"], ["clean_text", "id", "source", "title", "url"])
            self.assertEqual(report["cpg"]["chunks_by_issuing_body"], {"who": report["cpg"]["chunks"]})
            self.assertEqual({k: report["pubmed"][k] for k in ("citations", "with_abstract", "without_abstract_skipped", "repeated_pmid_skipped")},
                             {"citations": 4, "with_abstract": 1, "without_abstract_skipped": 1, "repeated_pmid_skipped": 2})
            self.assertEqual(report["pubmed"]["sha256"], file_sha256(os.path.join(d, "processed", "corpus", "pubmed.jsonl")))
            self.downloads = []
            self.build(d, "--source", "cpg")
            self.assertEqual(self.downloads, [])                              # the raw file is reused
            with mock.patch.object(self, "md5_listing", side_effect=AssertionError("NCBI was asked")):          # the files of the committed report are checked without NCBI, which
                self.build(d, "--source", "pubmed", "--pubmed-files", "2")                                      # replaces its baseline every year
            self.assertEqual(self.downloads, [])
            with open(os.path.join(d, "processed", "corpus", "report.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["pubmed"], report["pubmed"])                                      # the same files give the same section
            raw = os.path.join(d, "raw", "pubmed", "pubmed26n0334.xml.gz")
            Path(raw).write_bytes(b"changed")                                                                   # a changed file is downloaded again; other bytes than the report's are refused
            other_bytes = lambda url, path, resume=False, log=None: Path(path).write_bytes(b"other")            # noqa: E731
            with mock.patch.object(self, "fake_fetch", other_bytes), self.assertRaises(SystemExit):
                self.build(d, "--source", "pubmed", "--pubmed-files", "2")
            self.assertFalse(os.path.exists(raw))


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
        self.assertEqual(report["question_files"]["test"], file_sha256(os.path.join(self.d, "processed", "evaluation", "medqa", "test.jsonl")))
        with open(os.path.join(self.d, "processed", "corpus", "leakage.json"), encoding="utf-8") as f:
            text = f.read().lower()
        self.assertNotIn("fox", text)
        self.assertNotIn("screen every", text)


class IndexTests(unittest.TestCase):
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

    def test_medcpt_and_bge_are_the_encoders_and_medcpt_alone_re_ranks(self):
        self.assertEqual(sorted(indexer.ENCODERS), ["bge", "medcpt"])                     # the paper's retriever and the general encoder of the hybrid search
        self.assertEqual(sorted(retriever.QUERY_ENCODERS), ["bge", "medcpt"])
        self.assertEqual(sorted(retriever.RERANKERS), ["medcpt"])
        made = []

        class Recorder:
            def __init__(self, kind):
                made.append(kind)
        with mock.patch.object(indexer, "MedCPT", Recorder), mock.patch.object(retriever, "MedCPT", Recorder), \
                mock.patch.object(indexer, "BGESmall", Recorder), mock.patch.object(retriever, "BGESmall", Recorder):
            indexer.ENCODERS["medcpt"]()                                                  # the library is encoded with the article encoder
            retriever.QUERY_ENCODERS["medcpt"]()                                          # and searched with the query encoder
            indexer.ENCODERS["bge"]()
            retriever.QUERY_ENCODERS["bge"]()
        self.assertEqual(made, ["article", "query", "article", "query"])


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

    def test_a_benchmark_encodes_chunks_spread_over_the_corpus_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            write_corpus(d)
            encoder = FakeEncoder()
            with logs_of(self, "build-index") as logs:
                self.build(d, encoder, "--benchmark", "3")
            ordered = [c for source in corpus.SOURCES for c in CORPUS[source]]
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


class EncoderPrecisionTests(unittest.TestCase):
    def test_the_query_encoder_is_exact_and_the_article_encoder_and_cross_encoder_are_fast_on_a_gpu(self):
        self.assertEqual((embeddings.model_precision("article", "cuda"), embeddings.model_precision("cross", "cuda")), ("float16", "float16"))
        for kind, device in (("article", "cpu"), ("query", "cuda"), ("query", "cpu"), ("cross", "cpu")):
            self.assertEqual(embeddings.model_precision(kind, device), "float32", (kind, device))
        self.assertEqual((embeddings.vector_dtype("article"), embeddings.vector_dtype("query")), ("<f2", "<f4"))




class CorpusCleaningTests(unittest.TestCase):
    """The quality rules and the decontamination of src/retrieval/corpus.py, applied to every source after it is built."""

    def chunk(self, text, i=0):
        return {"id": f"x-{i}", "text": text}

    def test_a_chunk_that_is_short_or_mostly_numbers_is_dropped_and_the_drops_are_counted(self):
        prose = "The patient was treated with the drug for the whole week and then recovered fully without any problem at all. " * 2
        table = " ".join(["12.5", "3.4", "0.07", "98", "1,203", "55%"] * 8)
        self.assertIsNone(corpus.chunk_problem(self.chunk(prose)))
        self.assertEqual(corpus.chunk_problem(self.chunk("Table 2. Results")), "under_20_words")
        self.assertEqual(corpus.chunk_problem(self.chunk(table)), "mostly_not_letters")
        kept, dropped = corpus.clean_chunks([self.chunk(prose, 1), self.chunk("Table 2.", 2), self.chunk(table, 3), self.chunk(prose, 4)])
        self.assertEqual(([c["id"] for c in kept], dropped), (["x-1", "x-4"], {"under_20_words": 1, "mostly_not_letters": 1}))

    def test_a_chunk_that_shares_a_run_of_words_with_a_question_is_dropped_whatever_the_case_and_punctuation(self):
        words = [f"word{i}" for i in range(30)]
        runs = {tuple(words[5:15]): {"validation"}, tuple(words[20:30]): {"train", "test"}}
        copied = " ".join(words[:4]) + " " + ", ".join(w.upper() for w in words[5:15]) + " end"
        kept, facts = corpus.decontaminate([self.chunk(copied, 1), self.chunk(" ".join(words[0:9]), 2), self.chunk(" ".join(words[18:30]), 3)], runs)
        self.assertEqual([c["id"] for c in kept], ["x-2"])                                  # nine words of a question are not a run of ten
        self.assertEqual(facts, {"words": 10, "chunks_removed": 2, "chunks_removed_that_shared_a_run_with": {"validation": 1, "train": 1, "test": 1}})

    def test_a_publication_notice_is_told_from_a_paper(self):
        for title in ("Retraction: a study of aspirin.", "Erratum in the dose.", "Correction to: the trial", "[Withdrawn] pain", "Expression of concern: x"):
            self.assertTrue(corpus.NOTICE_TITLE.match(title), title)
        for title in ("Aspirin and pain.", "A correction of the spine by surgery", "Retracting the foreskin"):
            self.assertFalse(corpus.NOTICE_TITLE.match(title), title)

    def test_the_build_drops_the_chunk_of_a_book_that_copies_a_question_and_the_check_then_finds_none(self):
        hub = FakeHub()
        stem = " ".join(f"alpha{i}" for i in range(5, 18)) + " is the question"
        question = {"id": "q1", "question": stem, "options": {"A": "a", "B": "b", "C": "c", "D": "d"}, "answer": "A"}
        with tempfile.TemporaryDirectory() as d:
            for split in ("train", "validation", "test"):
                write_questions(d, "medqa", [{**question, "id": f"{split}-1"}], split)
            with mock.patch.object(utils, "http_json", hub.listing), mock.patch.object(utils, "fetch", hub.fetch), \
                    mock.patch.object(corpus, "MEDQA_REVISION", None), mock.patch.object(corpus, "TEXTBOOKS_SHA256", {}):
                corpus.build_corpus_main(["--data", d])
            chunks = read_jsonl(os.path.join(d, "processed", "corpus", "textbooks.jsonl"))
            self.assertEqual([c["id"] for c in chunks], ["textbook-anatomy_gray-00001", "textbook-anatomy_gray-00002"])      # the first chunk holds alpha5 to alpha17
            report = read_json(os.path.join(d, "processed", "corpus", "report.json"))["textbooks"]
            self.assertEqual((report["chunks_before_cleaning"], report["chunks"], report["decontamination"]["chunks_removed"]), (3, 2, 1))
            self.assertEqual(report["decontamination"]["chunks_removed_that_shared_a_run_with"], {"train": 1, "validation": 1, "test": 1})
            facts = corpus.check_leakage(d, ("validation", "test"), ("textbooks",), n=12)
            self.assertEqual([facts[s]["with_a_shared_run"] for s in ("validation", "test")], [0, 0])               # nothing left to share
