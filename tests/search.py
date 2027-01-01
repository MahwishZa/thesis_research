"""Tests of src/retrieval/ and src/pipelines/: the searches (MedCPT, hybrid, Step-Down pool, re-ranking) and the sub-queries. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from src import runs as runner
from src import utils
from src.utils import (
    file_sha256,
    read_jsonl,
    write_json,
    write_jsonl,
    write_text,
)
from tests.offline import (
    build_fake_index,
    MODEL,
    NEEDS_FAISS,
    NEEDS_NUMPY,
    QUESTIONS,
    SEARCH_CHUNKS,
    SEARCH_QUERIES,
    FakeCrossEncoder,
    FakeEncoder,
    FakeGeneralQueryEncoder,
    FakeQueryEncoder,
    Library,
    expected_hits,
    fake_vector,
    logs_of,
    search,
    search_dir,
    write_corpus,
    write_questions,
    write_replies,
)
from tests.status import check_pipeline
from src.data.preprocessing import load_questions
from src.evaluation import evaluate
from src.pipelines import proposed
from src.pipelines import standard
from src.retrieval import corpus
from src.retrieval import groups
from src.retrieval import indexer
from src.retrieval import retriever
from src.retrieval import subqueries
from src.retrieval import topics


class StepdownAndDuplicateTests(unittest.TestCase):
    """Design 2 of the proposed RAG: the pool of the query lists, the sub-queries and the names of the new methods."""


    def test_the_sub_queries_are_the_json_list_in_the_reply_cleaned_and_capped(self):
        self.assertEqual(retriever.parse_subqueries('["mitral stenosis murmur", " warfarin mechanism ", ""]'), ["mitral stenosis murmur", "warfarin mechanism"])
        self.assertEqual(retriever.parse_subqueries('Here you go:\n```json\n["a b", "c d"]\n```'), ["a b", "c d"])
        self.assertEqual(retriever.parse_subqueries('["Same", "same", "SAME", "other"]'), ["Same", "other"])
        self.assertEqual(len(retriever.parse_subqueries(json.dumps([f"query {i}" for i in range(10)]))), retriever.N_SUBQUERIES)
        self.assertEqual(retriever.parse_subqueries('["ok", 3, null, {"x": 1}]'), ["ok"])                  # only strings are queries
        for bad in ("", None, "no list here", "[unfinished", "[]", '{"a": 1}', "[1, 2]"):
            self.assertIsNone(retriever.parse_subqueries(bad), bad)

    LLAMA_NUMBERED = ("Here are 6 concise medical retrieval queries for the given question:\n\n"
                      '1. **Disease**: "anemia in a 41-year-old woman with preeclampsia, hypertension, polycystic ovarian syndrome, and hypercholesterolemia"\n'
                      '2. **Symptoms/Signs**: "bounding and irregular pulses, diffuse skin pallor, and low hematocrit in a smoker"\n'
                      '3. **Investigation**: "low reticulocyte count and low hematocrit in a patient with anemia"\n'
                      '4. **Mechanism**: "anemia in a patient with a history of preeclampsia and hypertension"\n'
                      '5. **Treatment**: "anemia in a patient with a history of smoking and alcohol use"\n'
                      '6. **Complication**: "anemia in a patient with a family history of breast cancer"\n\n'
                      "Each query targets a specific clinical clue and includes important option terms when useful.")
    LLAMA_OBJECTS = ("Here are 6 concise retrieval search queries targeting different clinical clues:\n\n```\n[\n"
                     '  {"query": "hypertension treatment options for patient with MI"},\n  {"query": "exertional angina management in post-MI patient"},\n'
                     '  {"query": "blood pressure management in patient with MI"},\n  {"query": "diastolic dysfunction treatment options"},\n'
                     '  {"query": "nitrate therapy for angina in post-MI patient"},\n  {"query": "beta blocker therapy for hypertension in patient with MI"}\n]\n```\n\n'
                     "These queries target different aspects of the patient's condition, including:\n\n1. Hypertension treatment options for a patient with a recent myocardial infarction (MI).\n"
                     "2. Management of exertional angina in a post-MI patient.\n3. Blood pressure management in a patient with a recent MI.\n")


    LLAMA_LABEL_THEN_QUERY = ("Here are six concise retrieval search queries targeting different clinical clues:\n\n1. **Disease**\n"
                              '`"hemolytic anemia" AND "childhood history"`\n\n2. **Mechanism**\n`"anemia" AND "metformin"`\n\n'
                              '3. **Diagnosis**\n`"anemia" AND "low reticulocyte count"`\n\n4. **Symptoms/Signs**\n`"diffuse pallor" AND "tiredness"`\n\n'
                              '5. **Investigation**\n`"hemoglobin" AND "hematocrit"`\n\n6. **Complication**\n`"pathogen" AND "myocarditis"`')

    def test_a_label_alone_on_its_line_takes_the_query_from_the_next_line_with_its_own_quotation_marks(self):
        from src.retrieval.retriever import parse_subqueries
        got = parse_subqueries(self.LLAMA_LABEL_THEN_QUERY)
        self.assertEqual(len(got), 6)
        self.assertEqual(got[0], '"hemolytic anemia" AND "childhood history"')                          # backticks off, inner quotation marks kept
        self.assertEqual(got[5], '"pathogen" AND "myocarditis"')
        self.assertNotIn("Disease", " ".join(got))
        self.assertIsNone(parse_subqueries("1. **Disease**\n2. **Mechanism**"))                         # labels with no query on the next line give nothing
        self.assertEqual(parse_subqueries("1. **Disease**\n\n   warfarin dose\n2. **Sign**\nmurmur"), ["warfarin dose", "murmur"])


@NEEDS_FAISS
class FaissIndexTests(Library):
    """src/retrieval/indexer.py: the FAISS flat index against the NumPy exact search, its saved files, and the check command, on random vectors and the fake library."""

    def setUp(self):
        super().setUp()
        import numpy as np
        indexer._CACHE.clear()
        self.np = np
        rng = np.random.default_rng(1)
        self.matrix = rng.normal(size=(200, 8)).astype(np.float16)                  # distinct scores: no ties
        self.path = os.path.join(self.d, "m", "embeddings.npy")
        os.makedirs(os.path.dirname(self.path))
        np.save(self.path, self.matrix)
        self.queries = rng.normal(size=(5, 8)).astype(np.float32)

    def same(self, **kwargs):
        exact = retriever.dense_search(self.path, self.queries, 7, **kwargs)
        fast = indexer.faiss_search(self.path, self.queries, 7, **kwargs)
        self.np.testing.assert_array_equal(fast[0], exact[0])
        self.np.testing.assert_allclose(fast[1], exact[1], rtol=1e-4, atol=1e-4)
        return fast

    def test_the_search_gives_the_rows_and_scores_of_the_exact_search_for_the_whole_file_a_range_and_many_queries(self):
        self.same()
        rows, _ = self.same(start=50, stop=120)
        self.assertTrue(((rows >= 50) & (rows < 120)).all())                          # the rows are numbered in the whole file, inside the range
        grouped = indexer.faiss_search(self.path, self.queries, 7, max_queries=2)
        self.np.testing.assert_array_equal(grouped[0], retriever.dense_search(self.path, self.queries, 7)[0])
        short = indexer.faiss_search(self.path, self.queries, 500, start=10, stop=14)
        self.assertEqual(short[0].shape, (5, 4))                                      # fewer rows than k: all of them
        self.assertEqual(sorted(short[0][0].tolist()), [10, 11, 12, 13])
        with self.assertRaises(SystemExit):
            indexer.faiss_search(self.path, self.queries, 3, start=150, stop=300)


    def test_the_index_is_saved_read_again_and_made_again_when_the_embeddings_change(self):
        np = self.np
        indexer.faiss_search(self.path, self.queries, 3)
        index_file, record_file = indexer.index_files(self.path, 0, 200)
        self.assertTrue(os.path.isfile(index_file) and os.path.isfile(record_file))
        indexer._CACHE.clear()
        with mock.patch.object(indexer, "build_index", side_effect=AssertionError("built again")):
            indexer.faiss_search(self.path, self.queries, 3)                          # read from the saved file
        changed = np.random.default_rng(2).normal(size=(200, 8)).astype(np.float16)
        np.save(self.path, changed)                                                        # another embedding file: the saved index is stale
        indexer._CACHE.clear()
        rows, _ = indexer.faiss_search(self.path, self.queries, 7)
        np.testing.assert_array_equal(rows, retriever.dense_search(self.path, self.queries, 7)[0])
        before = indexer.index_files(self.path, 50, 120)[0]
        indexer.faiss_search(self.path, self.queries, 3, start=50, stop=120)
        self.assertTrue(os.path.isfile(before))                                            # a range has its own index file
        self.assertEqual(len(indexer._CACHE), 1)                                           # one index in memory at a time
        write_text(indexer.index_files(self.path, 50, 120)[1], '{"matrix"')                # a damaged record: the index is built again, no traceback
        indexer._CACHE.clear()
        with mock.patch.object(indexer, "build_index", wraps=indexer.build_index) as built:
            indexer.faiss_search(self.path, self.queries, 3, start=50, stop=120)
        self.assertEqual(built.call_count, 1)


    def test_the_check_command_prints_a_row_for_every_source_and_the_summary(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            indexer.vector_index_check_main(["--queries", "6", "--k", "2", "--data", self.d])
        out = text.getvalue()
        for source in ("textbooks", "cpg", "pubmed", "pmc"):
            self.assertIn(source, out)
        self.assertIn("the same chunks in the same order for", out)
        self.assertTrue(os.path.isdir(os.path.join(self.d, "processed", "index", "medcpt", "faiss")))


class RetrievalTests(unittest.TestCase):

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
        asked = []

        class Recording:
            def score(self, query, passages):
                asked.append((query, list(passages)))
                return [float(len(set(query) & set(p))) for p in passages]
        own = {"x1": "ab", "x2": "bc"}                                                               # x1 and x2 are judged by their own query, the others by "q"
        got = retriever.rerank("q", [("x1", 0), ("x2", 0), ("x3", 0)], Recording(), {"x1": "ab", "x2": "bcd", "x3": "q"}, None, 2, own)
        self.assertEqual(sorted(asked), [("ab", ["ab"]), ("bc", ["bcd"]), ("q", ["q"])])              # one call per query, with the passages that query found
        self.assertEqual(got, [("x1", 2.0), ("x2", 2.0), ("x3", 1.0)])


    def test_the_hits_at_k_of_a_pooled_search_are_k_per_source_pooled_re_ranked_k_kept(self):
        pool = [{"id": "A-2", "rank": 1}, {"id": "B-2", "rank": 1}, {"id": "B-1", "rank": 0}, {"id": "A-1", "rank": 0}]     # 2 per source, best score first
        ids = lambda hits: [h["id"] for h in hits]                                                                           # noqa: E731
        self.assertEqual(ids(retriever.select(pool, 1, True)), ["B-1"])               # k = 1: the better of the two sources' first hits, not the pool's first
        self.assertEqual(ids(retriever.select(pool, 2, True)), ["A-2", "B-2"])
        self.assertEqual(ids(retriever.select(pool, 1, False)), ["A-2"])              # a plain search: the first k
        rng = __import__("random").Random(7)
        for _ in range(300):                                                          # the definition, on random pools with ties
            sources, k_max = rng.randint(1, 4), rng.randint(1, 6)
            lists = [[(f"{s}-{r}", rng.randint(0, 5)) for r in range(rng.randint(0, k_max))] for s in range(sources)]
            whole = [c for lst in lists for c in lst]
            order = sorted(range(len(whole)), key=lambda i: (-whole[i][1], i))      # as rerank: best score first, ties in pool order
            saved = [{"id": whole[i][0], "rank": int(whole[i][0].split("-")[1])} for i in order]
            for k in range(1, k_max + 1):
                part = [c for lst in lists for c in lst[:k]]                          # the authors at k: k per source, pooled, re-ranked, k kept
                expected = [part[i][0] for i in sorted(range(len(part)), key=lambda i: (-part[i][1], i))[:k]]
                self.assertEqual(ids(retriever.select(saved, k, True)), expected)


    def test_a_saved_search_is_stale_when_the_questions_the_index_or_the_reasoning_changed(self):
        with tempfile.TemporaryDirectory() as d:
            rationales = os.path.join(d, "closed.jsonl")
            with open(rationales, "w", encoding="utf-8", newline="\n") as f:
                f.write("{}\n")
            report = {"medcpt": {"files": {"embeddings.npy": {"sha256": "b"}}}}
            meta = {"question_file_sha256": "q", "index_files": {"embeddings.npy": "b"}}
            reasoning = {**meta, "rationales": {"file": rationales, "sha256": utils.file_sha256(rationales)}}
            pooled = {**reasoning, "rerank": {"against": "rationale"}}
            self.assertIsNone(retriever.search_problem("medcpt.opt", meta, report, "q"))
            self.assertIsNone(retriever.search_problem("medcpt.baseline", pooled, report, "q"))
            self.assertIsNone(retriever.search_problem("medcpt.rat", reasoning, report, "q"))                                     # no re-ranking: no rule
            for method, against in (("medcpt.baseline", "question and options"), ("hybrid.ordinary", "rationale"), ("medcpt.baseline", None)):
                files = report if method.startswith("medcpt") else {**report, "bge": report["medcpt"]}
                old = {**reasoning, "index_files": retriever.search_files(files, method), "rerank": {"against": against} if against else {}}
                self.assertIn("not re-ranked against", retriever.search_problem(method, old, files, "q"))
            self.assertIn("other questions", retriever.search_problem("medcpt.opt", meta, report, "other"))
            self.assertIn("another index", retriever.search_problem("medcpt.opt", {**meta, "index_files": {"embeddings.npy": "x"}}, report, "q"))
            self.assertIn("not built", retriever.search_problem("medcpt.opt", meta, {}, "q"))
            self.assertIn("other reasoning", retriever.search_problem("medcpt.rat", {**meta, "rationales": {"file": rationales, "sha256": "0"}}, report, "q"))
            self.assertIn("other reasoning", retriever.search_problem("medcpt.baseline", meta, report, "q"))                      # no record of them
            os.remove(rationales)
            self.assertIn("other reasoning", retriever.search_problem("medcpt.rat", reasoning, report, "q", d))                  # the run is gone
            moved = os.path.join(d, "results", "validation", "llama", "no-retrieval", "predictions.jsonl")
            os.makedirs(os.path.dirname(moved))
            with open(moved, "w", encoding="utf-8", newline="\n") as f:
                f.write("{}\n")                                                        # the same content in a renamed folder
            self.assertIsNone(retriever.search_problem("medcpt.rat", reasoning, report, "q", os.path.join(d, "results")))
            self.assertIsNone(retriever.search_problem("medcpt.baseline", pooled, report, "q", os.path.join(d, "results")))
            with open(moved, "w", encoding="utf-8", newline="\n") as f:
                f.write("{ }\n")                                                       # changed content: not the same run
            self.assertIn("other reasoning", retriever.search_problem("medcpt.rat", reasoning, report, "q", os.path.join(d, "results")))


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


class FakeGeneralEncoder(FakeEncoder):
    """The general encoder of the hybrid search: the same chunks, other numbers (the three numbers of the MedCPT stand-in in the reverse order)."""
    name = "fake-bge"
    def encode(self, items):
        return b"".join(struct.pack("<3e", *reversed(fake_vector(item))) for item in items)


def build_fake_general_index(d):
    """The BGE index of the files in d, made with the general stand-in encoder (same chunks, same order, other numbers)."""
    with mock.patch.dict(indexer.ENCODERS, {"bge": lambda: FakeGeneralEncoder()}):
        indexer.build_index_main(["--data", d, "--batch-size", "2", "--encoder", "bge"])


def write_question_report(d, split="validation"):
    """The report that the question files are checked against (only the split asked for is current)."""
    write_json(os.path.join(d, "processed", "evaluation", "medqa", "report.json"), {"splits": {
        s: {"sha256": file_sha256(os.path.join(d, "processed", "evaluation", "medqa", f"{s}.jsonl")) if s == split else "-", "written": 0}
        for s in ("train", "validation", "test")}})


@NEEDS_NUMPY
class SearchCommandTests(Library):
    def setUp(self):
        super().setUp()
        write_questions(self.d, "medqa", QUESTIONS, "train")

    def retrieved(self, method, split="validation"):
        return read_jsonl(os.path.join(search_dir(self.d, method), f"{split}.jsonl"))

    def meta(self, method, split="validation"):
        with open(os.path.join(search_dir(self.d, method), f"{split}.json"), encoding="utf-8") as f:
            return json.load(f)


    def test_retrieve_writes_the_hits_and_what_they_are_made_from_and_searches_the_test_split_only_whole(self):
        search(self.d, "--method", "medcpt.opt", "--k", "3", "--backend", "numpy")      # the fixture has tied scores: the reference order of ties is the NumPy one (FAISS is checked in FaissIndexTests)
        hits = self.retrieved("medcpt.opt")
        self.assertEqual([h["id"] for h in hits], [q["id"] for q in QUESTIONS[:len(SEARCH_QUERIES)]])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in hits], [expected_hits(q, 3) for q in SEARCH_QUERIES])
        meta = self.meta("medcpt.opt")
        self.assertEqual(meta["hits_by_source"], dict(Counter(x["id"].split("-")[0] for h in hits for x in h["hits"])))
        self.assertTrue(sum(meta["hits_by_source"].values()) > 0)
        self.assertEqual((meta["k"], meta["split"], meta["limit"], meta["question_file_sha256"]),
                         (3, "validation", None, file_sha256(os.path.join(self.d, "processed", "evaluation", "medqa", "validation.jsonl"))))
        self.assertEqual(meta["index_files"], {n: f["sha256"] for n, f in retriever.index_report(self.d)["medcpt"]["files"].items()})
        search(self.d, "--method", "medcpt.opt", "--limit", "2", "--split", "train")
        self.assertEqual(len(self.retrieved("medcpt.opt", "train")), 2)
        write_questions(self.d, "medqa", QUESTIONS, "test")
        with self.assertRaises(SystemExit):                                      # the test split is searched whole, never in part
            search(self.d, "--method", "medcpt.opt", "--split", "test", "--limit", "2")
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medqa", "options", "test.jsonl")))
        search(self.d, "--method", "medcpt.opt", "--split", "test", "--k", "3")
        self.assertEqual([h["id"] for h in self.retrieved("medcpt.opt", "test")], [q["id"] for q in QUESTIONS])


    def test_a_search_of_another_question_set_or_a_missing_one_is_refused_with_the_command_that_makes_it(self):
        write_questions(self.d, "second", QUESTIONS, "validation")
        search(self.d, "--method", "medcpt.opt", "--k", "2")
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "second", "medcpt.opt", "validation", 2)                  # no second search yet
        self.assertIn("--dataset second", str(stop.exception))
        shutil.copytree(retriever.search_folder(self.d, "medqa", "medcpt.opt"), retriever.search_folder(self.d, "second", "medcpt.opt"))
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "second", "medcpt.opt", "validation", 2)                  # a MedQA search put in the second folder
        self.assertIn("was made for the medqa questions", str(stop.exception))

    def test_a_search_needs_the_committed_index_files_unchanged(self):
        with tempfile.TemporaryDirectory() as empty:
            write_questions(empty, "medqa", QUESTIONS, "validation")
            with self.assertRaises(SystemExit):
                search(empty, "--method", "medcpt.opt")                                       # no index report yet
        report_path = os.path.join(self.d, "processed", "index", "report.json")
        with open(report_path, encoding="utf-8") as f:
            report = f.read()
        write_json(report_path, {})
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.opt")                                         # no medcpt section
        write_text(report_path, report)
        search(self.d, "--method", "medcpt.opt")
        with open(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy"), "ab") as f:
            f.write(b"\x01\x00")
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.opt", "--k", "2")

    def test_a_query_encoder_returning_the_wrong_number_of_bytes_stops_the_search(self):
        short = FakeQueryEncoder()
        short.encode = lambda items: FakeQueryEncoder.encode(short, items)[:-1]
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.opt", query_encoder=lambda: short)
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medqa", "options", "validation.jsonl")))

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
            search(self.d, "--method", "medcpt.opt", "--rationales", replies)          # only with a reasoning method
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
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.rat", "validation", 2, model=MODEL)[1]["method"], "medcpt.rat")
        write_jsonl(replies, [{"id": q["id"], "raw_output": "another " + reply(i)} for i, q in enumerate(questions)])      # the run changes
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt.rat", "validation", 2, model=MODEL)

    def test_a_reply_without_reasoning_is_searched_with_the_question_and_its_options(self):
        questions, seen = load_questions(self.d, "medqa", "validation"), []

        class Recorder(FakeQueryEncoder):
            def encode(self, items):
                seen.extend(items)
                return super().encode(items)
        replies = os.path.join(self.d, "closed.jsonl")
        texts = {0: "Answer: A. x", 1: ""}                                                               # only an answer line; a refusal
        write_replies(replies, [{"id": q["id"], "raw_output": texts.get(i, f"Reasoning {i}\nAnswer: A")} for i, q in enumerate(questions)])
        search(self.d, "--method", "medcpt.rat", "--k", "2", "--rationales", replies, query_encoder=Recorder)
        self.assertEqual(seen, [runner.format_question(q) if i in texts else f"Reasoning {i}" for i, q in enumerate(questions)])
        self.assertEqual(self.meta("medcpt.rat")["rationales"]["questions_searched_without_reasoning"], [questions[0]["id"], questions[1]["id"]])

    def test_the_standard_rag_searches_with_the_question_and_its_options_as_the_prompt_shows_them(self):
        questions, seen = load_questions(self.d, "medqa", "validation"), []

        class Recorder(FakeQueryEncoder):
            def encode(self, items):
                seen.extend(items)
                return super().encode(items)
        search(self.d, "--method", "medcpt.opt", "--k", "3", query_encoder=Recorder)
        self.assertEqual(seen, [runner.format_question(q) for q in questions])                           # the same words the model reads in the prompt
        for text, q in zip(seen, questions, strict=True):
            self.assertTrue(all(option in text for option in q["options"].values()))
            self.assertNotIn("Answer", text)                                                          # the right letter is not in the query
        self.assertIn("options", self.meta("medcpt.opt")["query"])
        write_question_report(self.d)
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.opt", "validation", 2)[1]["method"], "medcpt.opt")
        run = lambda *extra: standard.standard_main(["--model", MODEL, "--k", "2", "--dry-run", "--data", self.d, "--results", os.path.join(self.d, "results"), *extra])      # noqa: E731
        with mock.patch.object(runner, "load_hits", wraps=runner.load_hits) as loaded, logs_of(self, "standard") as logs:
            self.assertEqual(run(), 0)
        self.assertEqual(loaded.call_args.args[2], "medcpt.opt")                                         # the standard RAG answers from this search
        self.assertIn("validation/llama/standard/2-passages", "\n".join(logs.output).replace("\\", "/"))
        with self.assertRaises(SystemExit):                                                              # and refuses the reasoning
            run("--method", "medcpt.rat")
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.opt", "--rationales", "x.jsonl")                          # no reasoning in this search

    def test_the_pooled_search_takes_equal_numbers_from_each_source_and_reranks_them_against_the_reasoning(self):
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
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies, reranker=Recording)
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.baseline", "--k", "2")                                                 # needs --rationales
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.opt", "--k", "2", "--rationales", replies)                         # and only a search by reasoning takes them

        def per_source(method, hit_id):
            hits = {h["id"]: [x["id"] for x in h["hits"]] for h in self.retrieved(method)}[hit_id]
            return {s: [i for i in hits if i.split("-")[0] == s] for s in sources}
        for hit in self.retrieved("medcpt.baseline"):                                                                       # the whole pool is kept, best first
            by_source = per_source("medcpt.rat", hit["id"])
            pool = [i for s in sources for i in by_source[s][:2]]                                                             # 2 per source, in source order
            self.assertEqual([x["id"] for x in hit["hits"]], sorted(pool, key=lambda c: (-words[c], pool.index(c))))
            self.assertEqual({x["id"]: x["rank"] for x in hit["hits"]}, {i: by_source[s].index(i) for s in sources for i in by_source[s][:2]})
        self.assertEqual(set(asked), {f"reasoning {i}" for i in range(len(questions))})                                       # the rationale, never the question
        meta = self.meta("medcpt.baseline")
        self.assertEqual(meta["balanced"], {"sources": ["textbooks", "cpg", "pubmed", "pmc"], "hits_per_source": 2})
        self.assertEqual(meta["rerank"]["candidates_per_question"], 6)                                                # 2 + 2 + 1 + 1: PubMed and PMC have one chunk each in the test corpus
        self.assertEqual(meta["rationales"]["sha256"], file_sha256(replies))
        write_question_report(self.d)
        for k in (1, 2):                                                                    # the paper at k: k per source, pooled, re-ranked, k kept
            taken = retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", k, model=MODEL)[0]
            for hit in self.retrieved("medcpt.baseline"):
                by_source = per_source("medcpt.rat", hit["id"])
                pool = [i for s in sources for i in by_source[s][:k]]
                self.assertEqual(taken[hit["id"]], sorted(pool, key=lambda c: (-words[c], pool.index(c)))[:k])
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, model=MODEL)[1]["method"], "medcpt.baseline")
        saved = file_sha256(os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.jsonl"))
        home = os.path.join(self.d, "results", "validation", "llama", "no-retrieval")
        os.makedirs(home)
        shutil.copy(replies, os.path.join(home, "predictions.jsonl"))
        shutil.copy(os.path.join(os.path.dirname(replies), "run.json"), home)
        search(self.d, "--search", "proposed-without-fusion", "--model", "llama", "--k", "2", "--again", "--results", os.path.join(self.d, "results"))       # the plain names make the same search
        self.assertEqual(file_sha256(os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.jsonl")), saved)
        self.assertEqual(self.meta("medcpt.baseline")["method"], "medcpt.baseline")                                      # and record the name the finished runs use
        with self.assertRaises(SystemExit) as stop:
            search(self.d, "--search", "proposed-without-fusion", "--model", "mistral", "--k", "2", "--results", os.path.join(self.d, "results"))
        self.assertIn("no_retrieval --model mistral", str(stop.exception))
        with self.assertRaises(SystemExit) as stop:
            search(self.d, "--search", "proposed-without-fusion", "--k", "2")
        self.assertIn("--model llama", str(stop.exception))
        write_jsonl(os.path.join(home, "predictions.jsonl"), [{"id": q["id"], "raw_output": "other " + str(i)} for i, q in enumerate(questions)])              # the reasoning changes
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, model=MODEL)


class OverlapCrossEncoder(FakeCrossEncoder):
    """Scores a passage by the number of its words that the query also has, so the order depends on WHICH query it is given."""
    asked = []

    def score(self, query, passages):
        OverlapCrossEncoder.asked.append(query)
        words = set(re.findall(r"\w+", query.lower()))
        return [float(len(words & set(re.findall(r"\w+", p.lower())))) for p in passages]


@NEEDS_NUMPY
@NEEDS_NUMPY
class HybridSearchTests(Library):
    """hybrid.baseline is RAG²'s retrieval step with MedCPT and BGE fused inside each source: the two indexes, the fusion, the pool, the refusals."""
    K = 3

    def setUp(self):
        super().setUp()
        self.questions = load_questions(self.d, "medqa", "validation")
        self.rationales = ["insulin glucose diabetes screening in adults", "aspirin fever pain", "guideline diabetes", "fever treatment trial",
                           "aspirin insulin drugs", "pain fever"]
        self.replies = os.path.join(self.d, "closed.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"{self.rationales[i]}\nAnswer: A"} for i, q in enumerate(self.questions)])

    def make(self, method="hybrid.baseline"):
        search(self.d, "--method", method, "--k", str(self.K), "--rationales", self.replies, reranker=OverlapCrossEncoder)

    def saved(self, method="hybrid.baseline"):
        return {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_dir(self.d, method), "validation.jsonl"))}


    def test_the_ordinary_query_goes_through_the_same_pipeline_as_the_reasoning_and_only_the_query_differs(self):
        """hybrid.ordinary is hybrid.baseline with the question and its options as the query: given the same text, both find, fuse, re-rank and keep the same passages."""
        build_fake_general_index(self.d)
        queries, encoded = [runner.format_question(q) for q in self.questions], {"medcpt": [], "bge": []}

        def recording(encoder, name):
            class Recorder(encoder):
                def encode(self, items):
                    encoded[name].extend(items)
                    return super().encode(items)
            return Recorder
        ordinary = lambda *extra: search(self.d, "--method", "hybrid.ordinary", "--k", str(self.K), *extra, reranker=OverlapCrossEncoder,      # noqa: E731
                                         query_encoder=recording(FakeQueryEncoder, "medcpt"), general_encoder=recording(FakeGeneralQueryEncoder, "bge"))
        OverlapCrossEncoder.asked = []
        ordinary()
        self.assertEqual(encoded, {"medcpt": queries, "bge": queries})                              # both encoders search with the words of the prompt
        self.assertEqual(set(OverlapCrossEncoder.asked), set(queries))                             # and the same text re-ranks
        self.assertFalse(any("Answer" in t for t in queries))
        folder = os.path.join(self.d, "processed", "retrieval", "medqa", "hybrid_ordinary")
        saved = read_jsonl(os.path.join(folder, "validation.jsonl"))                                # one search for every model: no model folder
        write_replies(self.replies, [{"id": q["id"], "raw_output": text} for q, text in zip(self.questions, queries, strict=True)])
        self.make("hybrid.baseline")                                                              # the proposed design, given the ordinary query as its reasoning
        self.assertEqual({r["id"]: r["hits"] for r in saved}, self.saved("hybrid.baseline"))
        meta, proposed_meta = (utils.read_json(os.path.join(f, "validation.json")) for f in (folder, search_dir(self.d, "hybrid.baseline")))
        for same in ("fusion", "balanced", "pool", "index_files", "k"):
            self.assertEqual(meta[same], proposed_meta[same], same)
        self.assertEqual(meta["rerank"]["reranker"], proposed_meta["rerank"]["reranker"])
        self.assertEqual((meta["rerank"]["against"], proposed_meta["rerank"]["against"]), ("question and options", "rationale"))
        self.assertNotIn("rationales", meta)
        with self.assertRaises(SystemExit):
            ordinary("--rationales", self.replies)                                                 # no reasoning in this search
        write_question_report(self.d)
        one, two = (retriever.load_hits(self.d, "medqa", "hybrid.ordinary", "validation", 2, model=m) for m in (MODEL, "mistral-small-3.2-24b-instruct"))
        self.assertEqual(one, two)                                                                # both readers get the same passages
        self.assertNotIn("rationales_sha256", one[1])                                             # so no reasoning call is counted in its cost
        with logs_of(self, "proposed") as logs:
            self.assertEqual(proposed.proposed_main(["--model", MODEL, "--method", "hybrid.ordinary", "--k", "2", "--dry-run", "--data", self.d, "--results", os.path.join(self.d, "results")]), 0)
        prints = []                                                                                    # the older and the plain names start the same run: nothing is paid twice
        for words in (["--model", MODEL, "--method", "hybrid.ordinary"], ["--model", "llama", "--search", "proposed-without-reasoning"]):
            with logs_of(self, "proposed") as shown:
                proposed.proposed_main([*words, "--k", "2", "--dry-run", "--data", self.d, "--results", os.path.join(self.d, "results")])
            prints.append(re.search(r"config_sha256 (\w+)", "\n".join(shown.output)).group(1))
        self.assertEqual(prints[0], prints[1])
        self.assertIn("validation/llama/proposed-without-reasoning/2-passages", "\n".join(logs.output).replace("\\", "/"))
        write_json(os.path.join(folder, "validation.json"), {**meta, "rerank": {**meta["rerank"], "against": "rationale"}})
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "hybrid.ordinary", "validation", 2, model=MODEL)
        self.assertIn("not re-ranked against", str(stop.exception))

    def test_a_bge_index_of_other_chunks_or_another_order_is_refused_even_when_its_report_agrees(self):
        build_fake_general_index(self.d)
        ids_path = os.path.join(self.d, "processed", "index", "bge", "ids.txt")
        with open(ids_path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        lines[0], lines[1] = lines[1], lines[0]                                                 # the same chunks in another order
        with open(ids_path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        report = retriever.index_report(self.d)
        report["bge"]["files"]["ids.txt"]["sha256"] = file_sha256(ids_path)                       # the report is made to agree with the file
        write_json(os.path.join(self.d, "processed", "index", "report.json"), report)
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("same chunks in the same order", str(stop.exception))


def write_subqueries(path, lists, model=MODEL, from_replies=None):
    """A finished subqueries run: one record per question with its list of sub-queries (None when the reply held none), and the run.json that names the model
    (and, for sub-queries written from a model's reasoning, the SHA-256 of the closed-book run `from_replies`)."""
    write_jsonl(path, [{"id": f"q{i}", "pred": sub or None, "valid": bool(sub), "raw_output": json.dumps(sub)} for i, sub in enumerate(lists)])
    write_json(os.path.join(os.path.dirname(path), "run.json"), {"settings": {"model": model, "system": "subqueries",
                                                                           **({"rationales_sha256": file_sha256(from_replies)} if from_replies else {})}, "status": "complete"})


@NEEDS_NUMPY
class StepdownSearchTests(Library):
    """medcpt.stepdown is RAG²'s retrieval step searched with the reasoning and the Step-Down sub-queries written from it, the queries' lists taken in turn."""
    K = 3

    def setUp(self):
        super().setUp()
        self.questions = load_questions(self.d, "medqa", "validation")
        self.rationales = ["insulin glucose diabetes screening in adults", "aspirin fever pain", "guideline diabetes", "fever treatment trial",
                           "aspirin insulin drugs", "pain fever"]
        shape = [3, 2, 0, 1, 4, 1]                                                                     # the fake encoder keys on the parity of the length of a text: each sub-query
        self.subs = [[("x" * (2 * m + 1 if len(r) % 2 == 0 else 2 * m + 2)) for m in range(n)]         # is made to differ in parity from its reasoning, so that it finds other chunks
                     for r, n in zip(self.rationales, shape, strict=True)]
        self.replies = os.path.join(self.d, "closed.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"{self.rationales[i]}\nAnswer: A"} for i, q in enumerate(self.questions)])
        self.subfile = os.path.join(self.d, "subs", "predictions.jsonl")
        os.makedirs(os.path.dirname(self.subfile))
        write_subqueries(self.subfile, self.subs, from_replies=self.replies)

    def make(self, method="medcpt.stepdown", *extra):
        args = ["--method", method, "--k", str(self.K), "--rationales", self.replies, *extra]
        if retriever.parse_method(method)[1] == retriever.WITH_SUBQUERIES and "--subqueries" not in extra:
            args += ["--subqueries", self.subfile]
        OverlapCrossEncoder.asked = []
        search(self.d, *args, reranker=OverlapCrossEncoder)

    def saved(self, method):
        return {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_dir(self.d, method), "validation.jsonl"))}


    def expected_pool(self, texts):
        """{chunk id: position} for one question searched with `texts`, as the search should keep it: inside every source the queries' lists taken in turn until k chunks."""
        section = retriever.index_report(self.d)["medcpt"]
        ids = retriever.read_ids(os.path.join(self.d, "processed", "index", "medcpt", "ids.txt"))
        matrix = os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy")
        expected = {}
        for source, (low, high) in section["row_ranges"].items():
            lists = []
            for text in texts:
                rows, scores = retriever.dense_search(matrix, retriever_vectors(FakeQueryEncoder, [text]), self.K, start=low, stop=high)
                lists.append([(ids[int(r)], float(s)) for r, s in zip(rows[0], scores[0], strict=True)])
            expected.update({c: n for n, (c, _) in enumerate(retriever.take_in_turn(lists, self.K)[0])})
        return expected

    def expected_hybrid_pool(self, texts):
        """{chunk id: position} for one question searched with `texts` by both encoders: inside each source every query's two lists are fused on their own, then taken in turn."""
        section = retriever.index_report(self.d)["medcpt"]
        ids = retriever.read_ids(os.path.join(self.d, "processed", "index", "medcpt", "ids.txt"))
        medical = os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy")
        general = os.path.join(self.d, "processed", "index", "bge", "embeddings.npy")
        expected = {}
        for source, (low, high) in section["row_ranges"].items():
            lists = []
            for text in texts:
                med_rows, med_scores = retriever.dense_search(medical, retriever_vectors(FakeQueryEncoder, [text]), self.K, start=low, stop=high)
                gen_rows, gen_scores = retriever.dense_search(general, retriever_vectors(FakeGeneralQueryEncoder, [text]), self.K, start=low, stop=high)
                med = [(ids[int(r)], float(s)) for r, s in zip(med_rows[0], med_scores[0], strict=True)]
                gen = [(ids[int(r)], float(s)) for r, s in zip(gen_rows[0], gen_scores[0], strict=True)]
                lists.append(retriever.fuse(med, gen, self.K))
            expected.update({c: n for n, (c, _) in enumerate(retriever.take_in_turn(lists, self.K)[0])})
        return expected

    def test_the_lists_of_the_queries_are_taken_in_turn_until_k_different_chunks_are_collected(self):
        lists = [[("a", 9), ("b", 8), ("c", 7)], [("d", 9), ("a", 8), ("e", 7)], [("f", 9)]]               # the reasoning's list first, then each sub-query's
        self.assertEqual(retriever.take_in_turn(lists, 4), ([("a", 9), ("d", 9), ("f", 9), ("b", 8)], [0, 1, 2, 0]))       # the best of every list, then the second of every list, ...
        self.assertEqual(retriever.take_in_turn(lists, 2)[0], [("a", 9), ("d", 9)])                      # the pool holds k chunks, however many queries there are
        self.assertEqual(retriever.take_in_turn(lists, 99)[0], [("a", 9), ("d", 9), ("f", 9), ("b", 8), ("c", 7), ("e", 7)])   # "a" once: a chunk is credited to the first list that has it
        self.assertEqual(retriever.take_in_turn([lists[0]], 2), ([("a", 9), ("b", 8)], [0, 0]))            # one query: its own first k, as every other design
        self.assertEqual(retriever.take_in_turn([], 3), ([], []))

    def test_a_hybrid_search_loads_the_general_encoder_once(self):
        build_fake_general_index(self.d)
        loaded = []
        general = lambda *a, **k: loaded.append(FakeGeneralQueryEncoder()) or loaded[-1]        # noqa: E731
        search(self.d, "--method", "hybrid.baseline", "--k", str(self.K), "--rationales", self.replies, general_encoder=general, reranker=OverlapCrossEncoder)
        self.assertEqual(len(loaded), 1)

    def test_the_merge_searches_the_reasoning_and_every_subquery_with_both_encoders_fuses_each_query_and_takes_them_in_turn(self):
        build_fake_general_index(self.d)
        self.make("hybrid.stepdown")
        self.make("medcpt.stepdown")
        self.make("hybrid.baseline")
        merge, pool, hybrid = self.saved("hybrid.stepdown"), self.saved("medcpt.stepdown"), self.saved("hybrid.baseline")
        ranks = lambda hits: {h["id"]: h["rank"] for h in hits}                                    # noqa: E731
        for n, q in enumerate(self.questions):
            self.assertEqual(ranks(merge[q["id"]]), self.expected_hybrid_pool([self.rationales[n], *self.subs[n]]), q["id"])
            self.assertEqual(ranks(pool[q["id"]]), self.expected_pool([self.rationales[n], *self.subs[n]]), q["id"])      # MedCPT alone, the same rule
        # (the three-chunk sources of this small library are filled by every query, so the sets of chunks cannot differ here; take_in_turn is tested on its own)
        self.assertEqual(ranks(merge["q2"]), ranks(hybrid["q2"]))                                  # q2 has no sub-query: design 1's search
        self.assertGreater(utils.read_json(os.path.join(search_dir(self.d, "hybrid.stepdown"), "validation.json"))["stepdown"]["queries_per_question"], 1)
        meta = utils.read_json(os.path.join(search_dir(self.d, "hybrid.stepdown"), "validation.json"))
        self.assertEqual((meta["method"], meta["fusion"]["alpha"], meta["rerank"]["against"], meta["query_encoder_general"]["encoder"]),
                         ("hybrid.stepdown", 0.4, "retrieving query", "fake-bge"))
        self.assertIn("taken in turn", meta["fusion"]["queries"])
        self.assertTrue(meta["subqueries"]["written_from_the_reasoning"])
        self.assertGreaterEqual(meta["seconds"], 0)                                                # the time of the search is recorded (the latency of retrieval)
        for q in self.questions:                                                                   # the budget is that of every design: at most k candidates per source, 4k in all
            self.assertLessEqual(len(merge[q["id"]]), 4 * self.K)
            self.assertLessEqual(len(merge[q["id"]]), len(hybrid[q["id"]]) + 0, "the merge never has a larger pool than design 1")
        self.assertNotIn("queries", utils.read_json(os.path.join(search_dir(self.d, "hybrid.baseline"), "validation.json"))["fusion"])      # design 1's record is unchanged
        self.assertEqual(sorted(meta["index_files"]), ["bge/embeddings.npy", "bge/ids.txt", "medcpt/embeddings.npy", "medcpt/ids.txt"])
        self.assertEqual(meta["subqueries"]["sha256"], file_sha256(self.subfile))
        sub_texts = {t for sub in self.subs for t in sub}
        self.assertTrue(set(OverlapCrossEncoder.asked) <= set(self.rationales))                    # (the last search made above is design 1)
        self.assertTrue(search_dir(self.d, "hybrid.stepdown").endswith(os.path.join("hybrid_stepdown", MODEL)))
        self.make("hybrid.stepdown", "--again")                                                    # asked now holds what the merge's re-ranker was given
        sub_texts = {t for sub in self.subs for t in sub}
        self.assertTrue(set(OverlapCrossEncoder.asked) & sub_texts, "a candidate that a sub-query found is scored against that sub-query")
        self.make("hybrid.stepdown", "--rerank", "rationale")                                      # the other target: the reasoning for every candidate, as design 1
        self.assertTrue(set(OverlapCrossEncoder.asked) <= set(self.rationales))
        self.assertEqual(utils.read_json(os.path.join(search_dir(self.d, "hybrid.stepdown"), "validation.json"))["rerank"]["against"], "rationale")
        self.make("hybrid.stepdown")
        with self.assertRaises(SystemExit):                                                        # the sub-queries are needed
            search(self.d, "--method", "hybrid.stepdown", "--k", "2", "--rationales", self.replies)
        with self.assertRaises(SystemExit):                                                        # the union pool of the first design no longer exists
            self.make("hybrid.stepdownpool")
        retriever.load_hits(self.d, "medqa", "hybrid.stepdown", "validation", 2, model=MODEL)      # current
        with logs_of(self, "proposed") as logs:
            self.assertEqual(proposed.proposed_main(["--model", MODEL, "--method", "hybrid.stepdown", "--k", "2", "--dry-run", "--data", self.d,
                                                     "--results", os.path.join(self.d, "results")]), 0)
        self.assertIn("validation/llama/proposed-with-subqueries/2-passages", "\n".join(logs.output).replace("\\", "/"))
        self.make("medcpt.rat")                                                                    # the first rungs of the ladder run as the proposed RAG
        for method, folder in (("medcpt.rat", "reasoning-query/2-passages"),):
            with logs_of(self, "proposed") as logs:
                self.assertEqual(proposed.proposed_main(["--model", MODEL, "--method", method, "--k", "2", "--dry-run", "--data", self.d,
                                                         "--results", os.path.join(self.d, "results")]), 0)
            self.assertIn(f"validation/llama/{folder}", "\n".join(logs.output).replace("\\", "/"))
        with self.assertRaises(SystemExit):                                                        # the standard RAG has no part of it
            standard.standard_main(["--model", MODEL, "--method", "hybrid.stepdown", "--k", "2", "--dry-run", "--data", self.d,
                                    "--results", os.path.join(self.d, "results")])
        other_reasoning = os.path.join(self.d, "other_closed.jsonl")                              # sub-queries written from another closed-book run are refused
        write_replies(other_reasoning, [{"id": q["id"], "raw_output": f"other {i}\nAnswer: A"} for i, q in enumerate(self.questions)])
        write_subqueries(self.subfile, self.subs, from_replies=other_reasoning)
        with self.assertRaises(SystemExit) as stop:
            self.make("hybrid.stepdown")
        self.assertIn("other reasoning", str(stop.exception))
        write_subqueries(self.subfile, self.subs)                                                  # sub-queries written from the question alone (the supervisor's form) are accepted
        self.make("hybrid.stepdown", "--again")
        self.assertFalse(utils.read_json(os.path.join(search_dir(self.d, "hybrid.stepdown"), "validation.json"))["subqueries"]["written_from_the_reasoning"])
        write_subqueries(self.subfile, self.subs, from_replies=self.replies)
        self.make("hybrid.stepdown")
        rag_run = os.path.join(self.d, "a_rag_run", "predictions.jsonl")                           # the reasoning must come from a no_retrieval run, not from a run made with passages
        write_replies(rag_run, [{"id": q["id"], "raw_output": "with passages"} for q in self.questions])
        utils.write_json(os.path.join(os.path.dirname(rag_run), "run.json"), {"settings": {"model": MODEL, "system": "standard"}, "status": "complete"})
        with self.assertRaises(SystemExit) as stop:
            search(self.d, "--method", "hybrid.stepdown", "--k", "2", "--rationales", rag_run, "--subqueries", self.subfile)
        self.assertIn("not a no_retrieval run", str(stop.exception))
        write_subqueries(self.subfile, [["changed query"]] * 6)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "hybrid.stepdown", "validation", 2, model=MODEL)
        self.assertIn("other sub-queries", str(stop.exception))


    def test_the_score_percentiles_are_read_from_the_kept_passages_by_interpolation(self):
        self.assertEqual(retriever.score_percentiles([]), {})
        got = retriever.score_percentiles([4.0, 0.0, 2.0, 1.0, 3.0])                                # sorted 0 1 2 3 4
        self.assertEqual((got["0"], got["50"], got["100"]), (0.0, 2.0, 4.0))
        self.assertAlmostEqual(got["25"], 1.0)
        self.assertAlmostEqual(got["10"], 0.4)                                                      # between the first two: 0.4 of the way
        self.assertEqual(retriever.score_percentiles([7.5])["90"], 7.5)

    def test_the_absolute_cut_off_keeps_the_passages_above_a_raw_score_and_a_question_may_keep_none(self):
        hits = [{"id": "a", "score": 2.5}, {"id": "b", "score": -0.5}, {"id": "c", "score": 0.0}]
        self.assertEqual([h["id"] for h in retriever.above_score(hits, 0.0)], ["a", "c"])           # at least: equal stays
        self.assertEqual(retriever.above_score(hits, 9.0), [])                                    # unlike tau, not even the best stays
        self.assertEqual(len(retriever.above_score(hits, -9.0)), 3)
        self.make("medcpt.baseline")
        run = lambda *extra: proposed.proposed_main(["--model", MODEL, "--method", "medcpt.baseline", "--k", "3", "--dry-run", "--data", self.d,      # noqa: E731
                                                     "--results", os.path.join(self.d, "results"), *extra])
        def dry(*extra):
            with logs_of(self, "proposed") as logs:
                self.assertEqual(run(*extra), 0)
            return "\n".join(logs.output).replace("\\", "/")
        words = lambda t: int(re.search(r"about ([\d,]+) tokens", t).group(1).replace(",", ""))          # noqa: E731
        low, high = dry("--min-score=-1000"), dry("--min-score", "1000")
        self.assertIn("validation/llama/proposed-without-fusion-cutoff--1000/3-passages", low)
        self.assertIn("score of at least 1000", high)
        self.assertEqual(words(low), words(dry()))                                                 # nothing under -1000: all the passages stay
        self.assertLess(words(high), words(low))                                                   # nothing reaches 1000: every question is asked as with no retrieval
        self.assertNotEqual(re.search(r"config_sha256 (\w+)", low).group(1), re.search(r"config_sha256 (\w+)", high).group(1))
        with self.assertRaises(SystemExit):                                                        # one way to choose the passages, not two
            run("--min-score", "0", "--tau", "0.5")

    def test_the_control_run_is_a_separate_run_with_the_passages_of_other_questions_and_only_for_the_standard_rag(self):
        search(self.d, "--method", "medcpt.opt", "--k", "1")
        run = lambda *extra: standard.standard_main(["--model", MODEL, "--k", "1", "--dry-run", "--data", self.d, "--results", os.path.join(self.d, "results"), *extra])      # noqa: E731

        def dry(*extra):
            with logs_of(self, "standard") as logs:
                self.assertEqual(run(*extra), 0)
            return "\n".join(logs.output).replace("\\", "/")
        with mock.patch.object(runner, "other_question_hits", wraps=runner.other_question_hits) as swapped:
            plain = dry()
            self.assertEqual(swapped.call_count, 0)                                                  # a normal run keeps each question's own passages
            control = dry("--control")
            self.assertEqual(swapped.call_count, 1)                                                  # the control run swaps them
        self.assertIn("validation/llama/standard/1-passages", plain)
        self.assertIn("validation/llama/random-passages/1-passages", control)
        self.assertIn("passages of another question (the control)", control)
        self.assertNotEqual(re.search(r"config_sha256 (\w+)", plain).group(1), re.search(r"config_sha256 (\w+)", control).group(1))
        with self.assertRaises(SystemExit):                                                          # the proposed RAG has no control option
            proposed.proposed_main(["--model", MODEL, "--control", "--dry-run", "--data", self.d])

    def test_a_stepdown_search_needs_its_sub_queries_from_the_same_model_and_goes_stale_when_they_change(self):
        for args in ((), ("--subqueries", self.subfile)):                                       # none; and --subqueries for another method
            with self.subTest(args=args), self.assertRaises(SystemExit):
                search(self.d, "--method", "medcpt.baseline" if args else "medcpt.stepdown", "--k", "2", "--rationales", self.replies, *args)
        other = os.path.join(self.d, "other", "predictions.jsonl")
        os.makedirs(os.path.dirname(other))
        write_subqueries(other, self.subs, model="mistral-small-3.2-24b-instruct")
        with self.assertRaises(SystemExit) as stop:
            self.make("medcpt.stepdown", "--subqueries", other)
        self.assertIn("one model writes both", str(stop.exception))
        self.make()
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.stepdown", "validation", 1, model=MODEL)[1]["method"], "medcpt.stepdown")
        row = lambda: [r for r in check_pipeline(self.d, os.path.join(self.d, "results")) if r[1].startswith("search medqa subqueries-without-fusion")]      # noqa: E731
        self.assertEqual([r[0] for r in row()], ["ok"])                                          # the status check knows the new search
        write_subqueries(self.subfile, [["changed query"]] * 6)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "medcpt.stepdown", "validation", 1, model=MODEL)
        self.assertIn("other sub-queries", str(stop.exception))
        self.assertEqual([r[0] for r in row()], ["PROBLEM"])                                     # and says when it went stale

    def test_a_search_goes_stale_when_the_saved_replies_are_read_differently_and_a_better_reading_needs_no_new_call(self):
        write_jsonl(self.subfile, [{"id": f"q{i}", "pred": None, "valid": False,
                                    "raw_output": 'Sure:\n1. **A**: "first query a"\n2. **B**: "second query b"' if i == 0 else "no queries here"} for i in range(6)])
        self.make()
        meta = utils.read_json(os.path.join(search_dir(self.d, "medcpt.stepdown"), "validation.json"))
        self.assertEqual(meta["subqueries"]["counts"], {"q0": 2, "q1": 0, "q2": 0, "q3": 0, "q4": 0, "q5": 0})      # read from the reply although "pred" is null
        self.assertEqual(meta["stepdown"]["questions_without_subqueries"], 5)
        retriever.load_hits(self.d, "medqa", "medcpt.stepdown", "validation", 1, model=MODEL)                      # current
        with mock.patch.object(retriever, "parse_subqueries", lambda text, letters=None: None):                    # a rule that reads nothing
            with self.assertRaises(SystemExit) as stop:
                retriever.load_hits(self.d, "medqa", "medcpt.stepdown", "validation", 1, model=MODEL)
        self.assertIn("another reading", str(stop.exception))
        meta["subqueries"].pop("counts")                                                                           # a search made before the counts were recorded
        utils.write_json(os.path.join(search_dir(self.d, "medcpt.stepdown"), "validation.json"), meta)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "medcpt.stepdown", "validation", 1, model=MODEL)
        self.assertIn("did not record", str(stop.exception))


    def test_a_subqueries_run_that_misses_a_question_is_refused(self):
        write_subqueries(self.subfile, self.subs[:4])
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("no record for 2 questions", str(stop.exception))


class SubqueriesCommandTests(Library):
    """The subqueries command: the reasoning stepped down by one model, one record per question, resumable, paid only with --allow-paid."""
    validation = False

    def setUp(self):
        super().setUp()
        write_questions(self.d, "medqa", QUESTIONS, "validation")
        self.results = os.path.join(self.d, "results")
        self.replies = os.path.join(self.d, "results", "validation", "llama", "no-retrieval", "predictions.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"Reasoning {i}: suspect insulin resistance.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        self.asked = []
        outer = self
        class Client:
            def __init__(self, *a, **kw):
                pass

            def ask(self, text):
                outer.asked.append(text)
                n = len(outer.asked)
                reply = "I cannot do that." if n == 2 else json.dumps([f"query {n} a", f"query {n} b", f"query {n} a"])
                return {"text": reply, "finish_reason": "stop", "served_by": "fake@host", "tokens_in": 100, "tokens_out": 20}
        self.client = Client

    def command(self, *extra):
        with mock.patch.object(runner, "open_paid_client", lambda *a, **kw: self.client()):
            return subqueries.subqueries_main(["--model", MODEL, "--data", self.d, "--results", self.results, "--rationales", self.replies, *extra])

    def folder(self):
        return os.path.join(self.results, "validation", "llama", "subqueries")


    def test_the_test_split_is_locked_and_a_subqueries_folder_cannot_be_scored(self):
        with self.assertRaises(SystemExit):
            self.command("--allow-paid", "--split", "test")
        self.command("--allow-paid")
        with self.assertRaises(SystemExit):
            evaluate.evaluate_folder(self.folder(), self.d)


    def test_the_prompt_steps_the_reasoning_down_and_the_run_records_whose_reasoning_it_was(self):
        replies = self.replies
        self.command("--allow-paid")
        folder = self.folder()
        self.assertTrue(os.path.isfile(os.path.join(folder, "predictions.jsonl")))
        settings = utils.read_json(os.path.join(folder, "run.json"))["settings"]
        self.assertEqual((settings["prompt"], settings["rationales_sha256"]), (subqueries.REASONING_NAME, file_sha256(replies)))
        first = self.asked[0]
        self.assertIn("Reasoning 0: suspect insulin resistance.", first)                                                  # the model's own reasoning is in the prompt, the answer line is not
        self.assertNotIn("Answer: A", first)
        self.assertIn("Step the reasoning down", first)
        self.assertEqual(settings["model"], MODEL)
        write_replies(replies, [{"id": q["id"], "raw_output": "x"} for q in QUESTIONS], model="mistral-small-3.2-24b-instruct")      # the reasoning of another model is refused
        with self.assertRaises(SystemExit) as stop:
            self.command("--allow-paid")
        self.assertIn("its own reasoning", str(stop.exception))
        with self.assertRaises(SystemExit):                                                                                 # the reasoning is required: no question-alone form
            subqueries.subqueries_main(["--model", MODEL, "--data", self.d, "--results", self.results, "--allow-paid"])


def retriever_vectors(encoder_class, texts):
    return retriever.encode_queries(list(texts), encoder_class(), 32)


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


@NEEDS_NUMPY
class FinishedSearchTests(Library):
    """A finished search is not made again by accident: its fingerprint is part of the runs made from it."""

    def make(self, *extra):
        with mock.patch.object(FakeQueryEncoder, "encode", autospec=True, side_effect=FakeQueryEncoder.encode) as encoded:
            search(self.d, "--search", "proposed-without-reasoning", "--k", "2", *extra)
        return encoded.call_count > 0

    def setUp(self):
        super().setUp()
        build_fake_general_index(self.d)
        write_question_report(self.d)
        self.folder = search_dir(self.d, "hybrid.ordinary")

    def test_a_finished_search_is_left_alone_until_something_it_was_made_from_changes_or_again_is_given(self):
        self.assertTrue(self.make())
        files = [os.path.join(self.folder, f"validation.{end}") for end in ("jsonl", "json")]
        before = [file_sha256(f) for f in files]
        self.assertFalse(self.make())                                                            # nothing is encoded, nothing written
        self.assertEqual([file_sha256(f) for f in files], before)
        self.assertTrue(self.make("--again"))
        self.assertTrue(self.make("--k", "3"))                                                   # another depth is another search
        self.assertTrue(self.make("--k", "2"))
        with mock.patch.object(retriever, "FUSION_ALPHA", 0.5):
            self.assertTrue(self.make())
        self.assertTrue(self.make())
        meta = utils.read_json(files[1])
        write_json(files[1], {k: v for k, v in meta.items() if k != "hits_sha256"})               # a search made before its fingerprint was recorded
        self.assertFalse(self.make())
        write_questions(self.d, "medqa", [{**q, "question": "new " + text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)], "validation")
        self.assertTrue(self.make())

    def test_two_commands_never_write_one_search_or_one_index_together(self):
        lock = utils.take_lock(self._made(self.folder))
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("another command", str(stop.exception))
        os.remove(lock)
        self.assertTrue(self.make())
        self.assertFalse(os.path.exists(lock))                                                    # the lock goes with the command
        index = os.path.join(self.d, "processed", "index", "medcpt")
        before = file_sha256(os.path.join(index, "embeddings.npy"))
        utils.take_lock(index)
        with self.assertRaises(SystemExit):
            build_fake_index(self.d)
        self.assertEqual(file_sha256(os.path.join(index, "embeddings.npy")), before)

    @staticmethod
    def _made(folder):
        os.makedirs(folder, exist_ok=True)
        return folder

    def test_a_damaged_search_is_refused_by_a_run_and_made_again_by_retrieve(self):
        self.make()
        path = os.path.join(self.folder, "validation.jsonl")
        rows = read_jsonl(path)
        rows[0]["hits"].reverse()                                                                 # still valid JSON, every question there: only the fingerprint tells
        write_jsonl(path, rows)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "hybrid.ordinary", "validation", 2)
        self.assertIn("changed since the search was made", str(stop.exception))
        self.assertTrue(self.make())
        retriever.load_hits(self.d, "medqa", "hybrid.ordinary", "validation", 2)


class PerModelSearchTests(Library):
    """The base paper lets the SAME model write the reasoning and answer, so each model keeps its own saved search: one never replaces or stands in
    for another's."""
    def setUp(self):
        super().setUp()
        self.results = os.path.join(self.d, "results")
        self.closed = self.closed_run("llama-3.1-8b-instruct", "Reasoning about case")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))

    def closed_run(self, model, words):
        folder = os.path.join(self.results, "no_retrieval", "validation", model)
        write_replies(os.path.join(folder, "predictions.jsonl"),
                      [{"id": q["id"], "raw_output": f"{words} {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)], model)
        return folder

    def hits_file(self, model):
        return os.path.join(search_dir(self.d, "medcpt.baseline", model), "validation.jsonl")


    def test_a_reasoning_search_names_its_model_and_a_bare_replies_file_cannot_make_one(self):
        with self.assertRaises(SystemExit) as caught:
            retriever.search_folder(self.d, "medqa", "medcpt.baseline")                              # a reasoning search needs a model
        self.assertIn("which model", str(caught.exception))
        self.assertEqual(retriever.search_folder(self.d, "medqa", "medcpt.opt"), retriever.search_folder(self.d, "medqa", "medcpt.opt", "any-model"))   # a plain search is the same for every model
        os.remove(os.path.join(self.closed, "run.json"))                                    # replies with no run.json: whose reasoning is it?
        with self.assertRaises(SystemExit) as caught:
            search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))
        self.assertIn("run.json", str(caught.exception))


class CountingCrossEncoder(FakeCrossEncoder):
    """The fake cross-encoder that counts its calls (one per question here) and can stop the run at a given call, like a crash."""
    calls, crash_at = 0, None

    def score(self, query, passages):
        CountingCrossEncoder.calls += 1
        if CountingCrossEncoder.calls == CountingCrossEncoder.crash_at:
            raise RuntimeError("the GPU ran out of memory")
        return super().score(query, passages)


@NEEDS_NUMPY
class RerankCheckpointTests(Library):
    """A re-ranking that stops goes on from the questions already finished, gives the same search as one that never stopped, and never mixes in
    the checkpoint of another search."""
    def setUp(self):
        super().setUp()
        self.replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        self.out = search_dir(self.d, "medcpt.baseline")
        CountingCrossEncoder.calls, CountingCrossEncoder.crash_at = 0, None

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



NEEDS_UMAP = unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("umap") and importlib.util.find_spec("sklearn"), "umap-learn or scikit-learn is not installed here")


def by_closeness(x, seed, close=0.3):
    """Stands in for the grouping of group-check where umap-learn is not installed: a passage joins the group whose first member is closest to it, if that one is close."""
    import numpy as np
    leaders, labels = [], []
    for row in x - x.mean(axis=0):
        row = row / np.linalg.norm(row)
        near = [float(row @ leader) for leader in leaders]
        if not near or max(near) < close:
            leaders.append(row)
            near.append(1.0)
        labels.append(int(np.argmax(near)))
    return np.eye(len(leaders))[labels]


@NEEDS_NUMPY
class GroupTests(unittest.TestCase):
    """group-check on questions whose topics are known: 4 topics of 10 passages each; passage 40 lies exactly between topics 0 and 1."""

    def setUp(self):
        import numpy as np
        self.np, rng = np, np.random.default_rng(4)
        self.centres = np.linalg.qr(rng.normal(size=(64, 64)))[0][:4]
        self.labels = np.r_[np.repeat(np.arange(4), 10), 0]
        self.x = self.centres[self.labels] + 0.05 * rng.normal(size=(41, 64))
        self.x[40] = self.centres[0] + self.centres[1]
        self.x = (self.x / np.linalg.norm(self.x, axis=1, keepdims=True)).astype(np.float32)

    def library(self, d, questions=3):
        """Corpus, both indexes, questions, the saved proposed search and the answers of the Paper 1 system, as the real commands leave them. Passages of topic 0 name the right
        option (Aspirin), those of topic 1 a wrong one (Insulin); only the last five of topic 0 are beyond the 32 passages that are given to the model."""
        np, chunks = self.np, {"textbooks": [], "cpg": [], "pubmed": [], "pmc": []}
        sources = {"textbooks": "textbook", "cpg": "cpg", "pubmed": "pubmed", "pmc": "pmc"}
        names = [[] for _ in range(questions)]
        for q in range(questions):
            for i, topic in enumerate(self.labels):
                source = list(chunks)[i % 4]
                word = {0: "Aspirin", 1: "Insulin"}.get(int(topic), "Nothing") if i != 40 else "Both"
                name = f"{sources[source]}-d{q}{i}-00000"
                names[q].append(name)
                chunks[source].append({"id": name, "source": source, "doc_id": f"d{q}{i}", "text": f"{word} is written in passage {i} of question {q}.", "row": i})
        order = [c for source in chunks for c in chunks[source]]
        rows = [c.pop("row") for c in order]
        write_corpus(d, chunks)
        index, start = {}, 0
        for source in chunks:
            index[source] = [start, start + len(chunks[source])]
            start += len(chunks[source])
        report = {}
        for encoder in ("medcpt", "bge"):
            folder = os.path.join(d, "processed", "index", encoder)
            os.makedirs(folder)
            np.save(os.path.join(folder, "embeddings.npy"), (2 * self.x[rows]).astype("<f2"))
            write_text(os.path.join(folder, "ids.txt"), "".join(c["id"] + "\n" for c in order))
            report[encoder] = {"row_ranges": index, "files": {n: {"sha256": file_sha256(os.path.join(folder, n))} for n in ("embeddings.npy", "ids.txt")}}
        write_json(os.path.join(d, "processed", "index", "report.json"), report)
        options = {"A": "Aspirin", "B": "Insulin", "C": "Heparin", "D": "Warfarin"}
        path = write_questions(d, "medqa", [{"id": f"q{q}", "dataset": "medqa", "question": f"Question {q}?", "options": options, "answer": "A"} for q in range(questions)], "validation")
        results = os.path.join(d, "results")
        replies = os.path.join(results, "validation", "llama", "no-retrieval", "predictions.jsonl")
        write_replies(replies, [{"id": f"q{q}", "raw_output": "reason", "pred": "B"} for q in range(questions)])
        write_jsonl(os.path.join(results, "validation", "llama", "proposed", "32-passages", "predictions.jsonl"), [{"id": f"q{q}", "pred": "B" if q else "A"} for q in range(questions)])
        best_first = [*range(10, 41), *range(10)]                                     # topic 0 comes last: only its first passage is among the 32
        folder = search_dir(d, "hybrid.baseline")
        write_jsonl(os.path.join(folder, "validation.jsonl"), [{"id": f"q{q}", "hits": [{"id": names[q][i], "score": 50.0 - n, "rank": n // 4} for n, i in enumerate(best_first)]} for q in range(questions)])
        write_json(os.path.join(folder, "validation.json"), {"dataset": "medqa", "method": "hybrid.baseline", "split": "validation", "k": 32, "questions": questions, "limit": None,
                   "question_file_sha256": file_sha256(path), "index_files": {f"{e}/{n}": f["sha256"] for e in report for n, f in report[e]["files"].items()}, "pool": {"kept": "all"},
                   "rerank": {"against": "rationale"}, "rationales": {"file": replies, "sha256": file_sha256(replies)}, "hits_sha256": file_sha256(os.path.join(folder, "validation.jsonl"))})
        return ["--model", "llama", "--data", d, "--results", results]

    def run_check(self, arguments, grouping=by_closeness):
        shown = io.StringIO()
        with mock.patch.object(groups, "topic_groups", grouping), contextlib.redirect_stdout(shown):
            self.assertEqual(groups.group_check_main(arguments), 0)
        return shown.getvalue()

    def test_the_command_reports_the_known_groups_and_what_the_passages_name(self):
        with tempfile.TemporaryDirectory() as d:
            shown = self.run_check(self.library(d))
            report = utils.read_json(os.path.join(d, "processed", "groups", "report.json"))["llama"]
            text = Path(d, "processed", "groups", "examples_llama.txt").read_text(encoding="utf-8")
            self.assertEqual(sorted(os.listdir(os.path.join(d, "processed", "groups"))), ["examples_llama.txt", "report.json"])      # no partial file or lock is left
        self.assertEqual((report["questions"], report["groups"]["median"], report["groups"]["two_starts"]), (3, 4, 1.0))
        self.assertGreater(report["cohesion"]["topic"], 0.8)
        self.assertLess(report["cohesion"]["random"], 0.4)
        self.assertLess(report["cohesion"]["source"], 0.4)
        self.assertAlmostEqual(report["in_two_groups"]["our_rule"], 1 / 41)                            # only passage 40
        self.assertEqual((report["in_two_groups"]["control"], report["in_two_groups"]["raptor_rule"]), (0, 0))
        self.assertEqual(report["coverage"]["paper_1"], 1)                                              # one passage of topic 0 is enough to cover it
        self.assertEqual((report["explanations"]["same_option"], report["explanations"]["different_options"]), (1, 0))
        self.assertEqual(report["room"], {"questions_with_short_options": 3, "right_named": {"chosen": 1, "all": 1}, "a_wrong_one_named": {"chosen": 1 / 3, "all": 1 / 3}, "wrong_answers": 2,
                                          "right_option_of_wrong_answers": {"named_by_the_chosen": 2, "only_by_other_candidates": 0, "by_none": 0}})
        self.assertIn("4 (from 4 to 4), 10 passages each; two starts agree 1.000", shown)
        self.assertIn("A. Aspirin   <- right", text)
        self.assertRegex(text, r"\[\*\] \S+: Insulin is written in passage 1\d")

    def test_room_counts_an_option_that_only_the_other_candidates_name(self):
        question = {"id": "q", "options": {"A": "Aspirin", "B": "Insulin"}, "answer": "A"}
        found = groups.room([question], {"q": ["1", "2"]}, {"q": ["1"]}, {"1": "insulin", "2": "Aspirin and insulin"}, {"q": {"pred": "B"}})
        self.assertEqual(found["right_named"], {"chosen": 0, "all": 1})
        self.assertEqual(found["a_wrong_one_named"], {"chosen": 1, "all": 1})
        self.assertEqual(found["right_option_of_wrong_answers"], {"named_by_the_chosen": 0, "only_by_other_candidates": 1, "by_none": 0})

    def test_a_stopped_check_goes_on_where_it_stopped_and_gives_the_same_report(self):
        with tempfile.TemporaryDirectory() as whole, tempfile.TemporaryDirectory() as broken:
            self.run_check(self.library(whole))
            arguments, calls = self.library(broken), []

            def stops(x, seed):
                calls.append(1)
                if len(calls) > 4:                                                                     # three groupings for each question: in the second one
                    raise KeyboardInterrupt
                return by_closeness(x, seed)

            with self.assertRaises(KeyboardInterrupt):
                self.run_check(arguments, stops)
            partial = os.path.join(broken, "processed", "groups", "llama.partial.jsonl")
            self.assertEqual(len(read_jsonl(partial)), 2)                                              # the settings and the first question
            with open(partial, "a", encoding="utf-8") as f:
                f.write('{"id": "q')                                                                   # a line cut off by a power failure
            calls.clear()
            self.run_check(arguments, lambda x, seed: calls.append(1) or by_closeness(x, seed))
            self.assertEqual(len(calls), 6)                                                            # only the two questions that were missing
            first, second = (utils.read_json(os.path.join(d, "processed", "groups", "report.json"))["llama"] for d in (whole, broken))
            for report in (first, second):
                report.pop("settings")
            self.assertEqual(first, second)

    def test_a_partial_check_of_another_seed_is_refused_until_restart(self):
        with tempfile.TemporaryDirectory() as d:
            arguments = self.library(d)
            with self.assertRaises(KeyboardInterrupt):
                self.run_check(arguments, mock.Mock(side_effect=KeyboardInterrupt))
            with self.assertRaises(SystemExit) as stop:
                self.run_check([*arguments, "--seed", "5"])
            self.assertIn("--restart", str(stop.exception))
            self.run_check([*arguments, "--seed", "5", "--restart"])

    def test_the_halves_of_one_topic_are_not_two_topics(self):
        cut = self.labels.copy()
        cut[5:10] = 4                                                                                  # topic 0 is cut in two
        second = groups.second_groups(self.x, cut)
        self.assertEqual(self.np.flatnonzero(second >= 0).tolist(), [40])
        self.assertEqual(int(second[40]), 1)
        made_up = groups.one_topic_each(self.x, self.labels, self.np.random.default_rng(0))
        self.assertTrue((groups.second_groups(made_up[:40], self.labels[:40]) == -1).all())

    def test_the_agreement_of_two_groupings(self):
        np = self.np
        a = np.repeat([0, 1, 2], 20)
        self.assertEqual(groups.agreement(a, np.repeat([2, 0, 1], 20)), 1)                              # the numbers of the groups do not matter
        self.assertAlmostEqual(groups.agreement(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2])), 0.5714, places=4)      # the textbook example of the adjusted Rand index
        rng = np.random.default_rng(0)
        self.assertLess(abs(groups.agreement(rng.integers(0, 5, 3000), rng.integers(0, 5, 3000))), 0.01)

    @NEEDS_UMAP
    def test_the_real_grouping_finds_the_known_topics(self):
        np, rng = self.np, self.np.random.default_rng(0)
        truth = np.repeat(np.arange(8), 16)
        x = groups.unit(groups.unit(rng.normal(size=(8, 256)))[truth] + 0.8 * groups.unit(rng.normal(size=(128, 256)))).astype(np.float32)
        found = groups.main_groups(groups.topic_groups(x, 0))
        self.assertGreater(groups.agreement(found, truth), 0.9)
        self.assertEqual(found.tolist(), groups.main_groups(groups.topic_groups(x, 0)).tolist())          # the same seed, the same groups


def topics_by_closeness(x, seed, log=None, sizes=topics.SIZES):
    """Stands in for the grouping of textbook-check: passages must be closer to each other than topics that are compared."""
    return groups.main_groups(by_closeness(x, seed, 0.8 if sizes is topics.SIZES else 0.3))


@NEEDS_FAISS
class TopicTests(unittest.TestCase):
    """textbook-check on a library whose topics are known: 4 drugs in 2 families, each in 12 passages of 3 books, and every book with a strong style of its own."""
    DRUGS = ("Aspirin", "Insulin", "Heparin", "Warfarin")                                          # Aspirin and Insulin are one family here, Heparin and Warfarin the other

    def setUp(self):
        import numpy as np
        self.np, rng = np, np.random.default_rng(1)
        axes = np.linalg.qr(rng.normal(size=(64, 64)))[0]
        self.book, self.drug = np.repeat(np.arange(3), 16), np.tile(np.repeat(np.arange(4), 4), 3)   # in the order of the books
        meaning = 1.2 * axes[self.drug // 2] + axes[2 + self.drug] + 0.05 * rng.normal(size=(48, 64))
        self.clean, self.x = groups.unit(meaning).astype(np.float32), groups.unit(meaning + 6 * axes[6 + self.book]).astype(np.float32)

    def library(self, d):
        """Corpus, both indexes, two questions and the saved answers of the Paper 1 system."""
        np = self.np
        chunks = {"textbooks": [{"id": f"textbook-b{b}-{i % 16:05d}", "text": f"{self.DRUGS[t]} is the subject of passage {i}." + (" Insulin differs from it." if i == 0 else "")}
                                for i, (b, t) in enumerate(zip(self.book, self.drug, strict=True))],
                  **{s: [{"id": f"{s}-x-00000", "text": "Aspirin in another source."}] for s in ("cpg", "pubmed", "pmc")}}
        write_corpus(d, chunks)
        report = {}
        for encoder, x in (("medcpt", self.x), ("bge", self.clean)):
            folder = os.path.join(d, "processed", "index", encoder)
            os.makedirs(folder)
            np.save(os.path.join(folder, "embeddings.npy"), np.r_[2 * x, np.ones((3, 64))].astype("<f2"))
            write_text(os.path.join(folder, "ids.txt"), "".join(c["id"] + "\n" for source in chunks for c in chunks[source]))
            report[encoder] = {"row_ranges": {"textbooks": [0, 48], "cpg": [48, 49], "pubmed": [49, 50], "pmc": [50, 51]},
                               "files": {n: {"sha256": file_sha256(os.path.join(folder, n))} for n in ("embeddings.npy", "ids.txt")}}
        write_json(os.path.join(d, "processed", "index", "report.json"), report)
        options = dict(zip("ABCD", self.DRUGS, strict=True))
        write_questions(d, "medqa", [{"id": f"q{q}", "dataset": "medqa", "question": f"Question {q}?", "options": options, "answer": a} for q, a in enumerate("AC")], "validation")
        for model, k, answers in (("llama", 32, "BA"), ("mistral", 16, "AC")):                    # Llama: one wrong drug of the same family, one of the other family
            write_jsonl(os.path.join(d, "results", "validation", model, "proposed", f"{k}-passages", "predictions.jsonl"), [{"id": f"q{q}", "pred": p} for q, p in enumerate(answers)])
        return ["--data", d, "--results", os.path.join(d, "results")]

    def run_check(self, arguments, grouping=topics_by_closeness):
        shown = io.StringIO()
        with mock.patch.object(topics, "raptor_topics", grouping), contextlib.redirect_stdout(shown):
            self.assertEqual(topics.textbook_check_main(arguments), 0)
        return shown.getvalue()

    def test_the_command_reports_the_known_topics_and_the_look_alikes(self):
        with tempfile.TemporaryDirectory() as d:
            shown = self.run_check(self.library(d))
            report = utils.read_json(os.path.join(d, "processed", "topics", "report.json"))
            text = Path(d, "processed", "topics", "examples.txt").read_text(encoding="utf-8")
            self.assertEqual([n for n in os.listdir(os.path.join(d, "processed", "topics")) if "partial" in n or "lock" in n], [])
        found = report["groupings"]
        self.assertEqual((report["passages"], report["books"], report["terms"]), (48, 3, 4))
        self.assertEqual({name: found[name]["topics"] for name in ("as in RAPTOR", "book style removed", "book order")}, {"as in RAPTOR": 3, "book style removed": 4, "book order": 6})
        self.assertEqual((found["as in RAPTOR"]["same_book"], found["as in RAPTOR"]["several_books"]), (1, 0))                # the style of the book decides
        self.assertEqual(found["book style removed"]["several_books"], 1)
        self.assertAlmostEqual(found["book style removed"]["same_book"], 3 * 6 / 66)                                      # 3 books with 4 of the 12 passages each
        self.assertAlmostEqual(report["chance"]["same_book"], 3 * 120 / 1128)
        self.assertEqual((found["book style removed"]["two_starts"], found["book order"]["two_starts"]), (1, None))
        self.assertGreater(found["book style removed"]["similarity"], 0.9)
        self.assertLess(found["as in RAPTOR"]["similarity"], 0.6)
        self.assertGreater(found["book style removed"]["same_term"], 0.95)                                                # one passage of Aspirin also names Insulin
        self.assertEqual((report["comparison_groups"]["topics"], report["comparison_groups"]["groups"]), (4, 2))
        look = report["look_alikes"]
        self.assertEqual((look["right_and_wrong_option"]["couples"], look["right_and_wrong_option"]["same_comparison_group"], look["right_and_wrong_option"]["same_topic"]), (6, 1 / 3, 0))
        self.assertEqual(look["right_and_wrong_option"]["named_by_one_passage"], 1 / 6)                                   # Aspirin with Insulin, in the first question only
        self.assertEqual((look["right_and_chosen_by_llama"]["couples"], look["right_and_chosen_by_llama"]["same_comparison_group"]), (2, 0.5))
        self.assertEqual((look["right_and_chosen_by_mistral"]["couples"], look["right_and_chosen_by_mistral"]["same_comparison_group"]), (0, None))
        self.assertRegex(shown, r"book style removed +4 +12 +0\.\d+ +1\.000 +27\.3% +100\.0%")
        self.assertIn("(12 passages, 3 books)", text)

    def test_a_stopped_check_keeps_the_finished_groupings(self):
        with tempfile.TemporaryDirectory() as d:
            arguments, calls = self.library(d), []

            def stops(x, seed, log=None, sizes=topics.SIZES):
                calls.append(1)
                if len(calls) == 3:
                    raise KeyboardInterrupt
                return topics_by_closeness(x, seed, log, sizes)

            with self.assertRaises(KeyboardInterrupt):
                self.run_check(arguments, stops)
            self.run_check(arguments, stops)
            self.assertEqual(len(calls), 3 + 3)                                                   # the two that were missing and the comparison groups
            with self.assertRaises(SystemExit) as stop:
                self.run_check([*arguments, "--seed", "5"])
            self.assertIn("--restart", str(stop.exception))
            calls.clear()
            calls.extend([1] * 10)
            self.run_check([*arguments, "--seed", "5", "--restart"], stops)
            self.assertEqual(len(calls), 10 + 5)                                                  # all four again

    def test_the_style_of_a_book_is_taken_off_and_its_topics_stay(self):
        np = self.np
        y = topics.without_style(self.x, self.book)
        nearest = lambda x: np.argsort(-(x @ x.T) + 9 * np.eye(48), axis=1)[:, :11]                 # noqa: E731
        self.assertEqual((self.book[nearest(self.x)[:, :8]] == self.book[:, None]).mean(), 1)        # before: the same book first
        self.assertGreater((self.drug[nearest(y)] == self.drug[:, None]).mean(), 0.95)               # after: the 11 other passages about the drug
        np.testing.assert_allclose(np.linalg.norm(y, axis=1), 1, rtol=1e-5)

    def test_the_measures_agree_with_a_plain_count(self):
        np, rng = self.np, self.np.random.default_rng(3)
        labels = rng.integers(0, 7, 48)
        labels[labels == 6] = 8                                                                    # a number that no row has: 6 and 7
        one = [(i, j) for i in range(48) for j in range(i) if labels[i] == labels[j]]
        self.assertEqual(topics.pairs(labels), len(one))
        self.assertAlmostEqual(topics.similarity(self.x, labels), float(np.mean([self.x[i] @ self.x[j] for i, j in one])), places=5)
        self.assertEqual(topics.book_order(np.array([0] * 5 + [1] * 3), 2).tolist(), [0, 0, 1, 1, 2, 3, 3, 4])
        rows = [[0, 1, 2], [3, 4], [5, 6, 7, 8]]                                                   # the second term is named too rarely to count
        self.assertAlmostEqual(topics.same_term(np.array([0, 0, 1, 2, 2, 3, 3, 3, 3]), dict(enumerate(rows))), (1 / 3 + 1) / 2)

    def test_two_options_of_one_topic_are_not_counted_as_neighbours(self):
        labels, groups_of = self.np.array([0, 0, 0, 0, 1, 1, 2, 2]), {0: {0}, 1: {0, 1}, 2: {1}}
        named = {"a": [0, 1], "b": [2, 3], "c": [4, 5], "d": [6, 7], "once": [7]}
        found = topics.look_alikes([("a", "b"), ("a", "c"), ("c", "d"), ("a", "d"), ("a", "once")], labels, groups_of, named)
        self.assertEqual(found, {"couples": 5, "with_topics": 4, "same_topic": 1 / 4, "same_comparison_group": 2 / 4, "named_by_one_passage": 0})

    def test_the_passages_that_name_a_term_are_those_of_names_option(self):
        texts = ["Beta-thalassaemia minor and alpha trait.", "alpha, beta: thalassaemia", "Vitamin B12 (cobalamin)", "vitamin B1", "VITAMIN B12", "", "b12 vitamin"]
        terms = ["beta-thalassaemia", "Vitamin B12", "vitamin", "missing", "+"]
        found = topics.named_by(texts, terms)
        self.assertEqual(found, {t: [i for i, text in enumerate(texts) if t != "+" and topics.names_option(text, t)] for t in terms})
        self.assertEqual((found["beta-thalassaemia"], found["Vitamin B12"]), ([0], [2, 4]))

    def test_k_means_finds_the_known_topics(self):
        found = topics.kmeans_topics(topics.without_style(self.x, self.book), 4, 0)
        self.assertEqual(len(set(found.tolist())), found.max() + 1)
        self.assertGreater(groups.agreement(found, self.drug), 0.6)

    @NEEDS_UMAP
    def test_the_real_grouping_finds_the_known_topics(self):
        np, rng = self.np, self.np.random.default_rng(0)
        truth = np.repeat(np.arange(75), 16)                                                       # more than 1,000 passages: both passes are made
        x = groups.unit(groups.unit(rng.normal(size=(75, 256)))[truth] + 0.8 * groups.unit(rng.normal(size=(1200, 256)))).astype(np.float32)
        found = topics.raptor_topics(x, 0)
        self.assertEqual(len(set(found.tolist())), found.max() + 1)
        self.assertGreater(groups.agreement(found, truth), 0.85)
        self.assertEqual(found.tolist(), topics.raptor_topics(x, 0).tolist())                      # the same seed, the same topics
