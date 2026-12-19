"""Tests of src/retrieval/retriever.py and src/retrieval/subqueries.py: the searches (MedCPT, hybrid, Step-Down pool, re-ranking) and the sub-queries. Unit tests and integration tests (the modules together, on temporary files and fakes) side by side; no network, no key, no credit."""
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
from unittest import mock

from src import runner, utils
from src.data.preprocessing import load_questions
from src.evaluation import evaluate
from src.pipelines import baseline, proposed, standard
from src.retrieval import corpus, indexer, retriever, subqueries, vector_index
from src.utils import (
    file_sha256,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
    write_text,
)
from tests.offline import (
    MODEL,
    NEEDS_FAISS,
    NEEDS_NUMPY,
    QUESTIONS,
    SEARCH_CHUNKS,
    SEARCH_CORPUS,
    SEARCH_QUERIES,
    FakeCrossEncoder,
    FakeEncoder,
    FakeGeneralQueryEncoder,
    FakeQueryEncoder,
    Library,
    build_fake_index,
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


class StepdownAndDuplicateTests(unittest.TestCase):
    """Design 2 of the proposed RAG: the pool of the query lists, the sub-queries and the names of the new methods."""

    def test_a_short_text_has_one_gram_and_a_longer_one_one_per_position(self):
        self.assertEqual(len(retriever.shingles("a b c")), 1)                                      # fewer than four words: one short gram
        self.assertEqual(len(retriever.shingles("a b c d e")), 2)

    def test_the_sub_queries_are_the_json_list_in_the_reply_cleaned_and_capped(self):
        from src.retrieval import subqueries
        self.assertEqual(subqueries.parse_subqueries('["mitral stenosis murmur", " warfarin mechanism ", ""]'), ["mitral stenosis murmur", "warfarin mechanism"])
        self.assertEqual(subqueries.parse_subqueries('Here you go:\n```json\n["a b", "c d"]\n```'), ["a b", "c d"])
        self.assertEqual(subqueries.parse_subqueries('["Same", "same", "SAME", "other"]'), ["Same", "other"])
        self.assertEqual(len(subqueries.parse_subqueries(json.dumps([f"query {i}" for i in range(10)]))), subqueries.N_SUBQUERIES)
        self.assertEqual(subqueries.parse_subqueries('["ok", 3, null, {"x": 1}]'), ["ok"])                  # only strings are queries
        for bad in ("", None, "no list here", "[unfinished", "[]", '{"a": 1}', "[1, 2]"):
            self.assertIsNone(subqueries.parse_subqueries(bad), bad)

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

    def test_llamas_real_replies_are_read_in_all_three_shapes_and_the_prose_after_a_json_list_is_not_added(self):
        from src.retrieval.retriever import parse_subqueries
        numbered = parse_subqueries(self.LLAMA_NUMBERED)
        self.assertEqual(len(numbered), 6)
        self.assertEqual(numbered[0], "anemia in a 41-year-old woman with preeclampsia, hypertension, polycystic ovarian syndrome, and hypercholesterolemia")
        self.assertNotIn("Disease", numbered[0])                                                            # the label is not part of the query
        objects = parse_subqueries(self.LLAMA_OBJECTS)
        self.assertEqual(len(objects), 6)                                                                   # the JSON list, not the numbered prose that repeats it
        self.assertEqual(objects[1], "exertional angina management in post-MI patient")
        self.assertEqual(parse_subqueries('[{"query": "a b"}, {"text": "c d"}, {"n": 3}, 5]'), ["a b", "c d"])    # the first string of an object; others skipped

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

    def test_a_numbered_or_bulleted_list_needs_two_lines_and_only_counts_when_there_is_no_json_list(self):
        from src.retrieval.retriever import parse_subqueries
        self.assertEqual(parse_subqueries("1. mitral stenosis murmur\n2. warfarin mechanism\nDone."), ["mitral stenosis murmur", "warfarin mechanism"])
        self.assertEqual(parse_subqueries("- **Drug**: warfarin dose\n- **Sign**: murmur"), ["warfarin dose", "murmur"])
        self.assertIsNone(parse_subqueries("1. only one line"))
        self.assertEqual(parse_subqueries('["json wins"]\n1. prose one\n2. prose two'), ["json wins"])
        self.assertEqual(parse_subqueries('Look at [1] and [2].\n1. first query here\n2. second query here'), ["first query here", "second query here"])

    def test_the_prompt_is_the_supervisors_with_the_question_and_every_option(self):
        from src.retrieval import subqueries
        q = {"id": "q1", "question": "  A 41-year-old woman has anemia.  ", "options": {"A": "Iron deficiency", "B": "Folate deficiency"}, "answer": "A"}
        text = subqueries.stepdown_prompt(q)
        self.assertTrue(text.startswith(subqueries.SYSTEM_LINE))
        for part in ("into 6 concise retrieval search queries", "Do not answer the question.", "Include important option terms when useful.",
                     "Return only a JSON list of strings.", "Question:\nA 41-year-old woman has anemia.\n\nOptions:\nA. Iron deficiency\nB. Folate deficiency"):
            self.assertIn(part, text)
        self.assertEqual(len(subqueries.prompt_sha256()), 64)

    def test_a_filtered_search_is_told_from_a_plain_one_by_the_name_and_has_its_own_folder(self):
        for name, filtered, plain in (("medcpt.baseline+filter", True, "medcpt.baseline"), ("medcpt.stepdownpool+filter", True, "medcpt.stepdownpool"),
                                      ("medcpt.baseline", False, "medcpt.baseline")):
            with self.subTest(name=name):
                self.assertEqual((retriever.strip_filter(name), retriever.is_filtered(name)), (plain, filtered))
                self.assertEqual(retriever.parse_method(name), retriever.parse_method(plain))
        self.assertEqual(retriever.search_folder("data", "second", "medcpt.baseline+filter", "m1").replace("\\", "/"), "data/processed/retrieval/second/rag2_filter/m1")
        self.assertNotEqual(retriever.search_folder("data", "second", "medcpt.baseline+filter", "m1"), retriever.search_folder("data", "second", "medcpt.baseline", "m1"))
        with self.assertRaises(SystemExit):
            retriever.parse_method("medcpt.baseline+filter+filter")                                    # one filter only

    def test_pooling_keeps_every_list_whole_and_gives_each_chunk_its_best_rank(self):
        lists = [[("a", 1.0), ("b", 0.9), ("c", 0.8)], [("d", 1.0), ("a", 0.9), ("e", 0.8)], []]
        order, best = retriever.pool_queries(lists)
        self.assertEqual([c for c, _ in order], ["a", "d", "b", "c", "e"])                     # rank 0: a, d; rank 1: b (a is known); rank 2: c, e
        self.assertEqual(best, {"a": 0, "d": 0, "b": 1, "e": 2, "c": 2})
        self.assertEqual(retriever.pool_queries([]), ([], {}))

    def test_the_new_search_methods_are_pooled_reasoning_searches_and_belong_to_the_proposed_rag(self):
        from src.pipelines import baseline, proposed
        for name in ("medcpt.stepdownpool", "medcpt.stepdownpool+filter"):
            with self.subTest(name=name):
                self.assertIn(retriever.parse_method(name)[1], retriever.POOLED)
                self.assertIn(retriever.parse_method(name)[1], retriever.REASONING)
                proposed.proposed_search(name)
                with self.assertRaises(SystemExit):
                    baseline.rag2_search(name)
        for bad in ("medcpt.claim", "medcpt.claims", "hybrid.claims", "medcpt.stepdownpool.rat"):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                retriever.parse_method(bad)

    def test_the_two_rag_systems_split_the_methods_between_them(self):
        from src.pipelines import baseline, proposed
        for method in ("medcpt.stepdownpool", "medcpt.stepdownpool+filter", "hybrid.baseline"):
            with self.subTest(system="baseline", method=method), self.assertRaises(SystemExit) as stop:
                baseline.rag2_search(method)
            self.assertIn("proposed", str(stop.exception))
            proposed.proposed_search(method)                                                                 # the proposed RAG takes each of them
        for method in ("medcpt.baseline", "medcpt.baseline+filter", "medcpt.rat", "medcpt.bal", "medcpt", "medcpt+filter"):
            with self.subTest(system="proposed", method=method), self.assertRaises(SystemExit):
                proposed.proposed_search(method)
        baseline.rag2_search("medcpt.baseline+filter")
        self.assertEqual(proposed.DEFAULT_METHOD, "hybrid.baseline+filter")                        # the main candidate

    def test_a_subqueries_run_is_not_scored(self):
        with tempfile.TemporaryDirectory() as d:
            folder = os.path.join(d, "r")
            os.makedirs(folder)
            utils.write_json(os.path.join(folder, "run.json"), {"settings": {"system": "subqueries"}, "status": "complete"})
            utils.write_jsonl(os.path.join(folder, "predictions.jsonl"), [])
            with self.assertRaises(SystemExit) as stop:
                evaluate.evaluate_folder(folder, d)
            self.assertIn("not scored", str(stop.exception))


@NEEDS_FAISS
class FaissIndexTests(Library):
    """src/retrieval/vector_index.py: the FAISS flat index against the NumPy exact search, its saved files, and the check command, on random vectors and the fake library."""

    def setUp(self):
        super().setUp()
        import numpy as np
        vector_index._CACHE.clear()
        self.np = np
        rng = np.random.default_rng(1)
        self.matrix = rng.normal(size=(200, 8)).astype(np.float16)                  # distinct scores: no ties
        self.path = os.path.join(self.d, "m", "embeddings.npy")
        os.makedirs(os.path.dirname(self.path))
        np.save(self.path, self.matrix)
        self.queries = rng.normal(size=(5, 8)).astype(np.float32)

    def same(self, **kwargs):
        exact = retriever.dense_search(self.path, self.queries, 7, **kwargs)
        fast = vector_index.faiss_search(self.path, self.queries, 7, **kwargs)
        self.np.testing.assert_array_equal(fast[0], exact[0])
        self.np.testing.assert_allclose(fast[1], exact[1], rtol=1e-4, atol=1e-4)
        return fast

    def test_the_search_gives_the_rows_and_scores_of_the_exact_search_for_the_whole_file_a_range_and_many_queries(self):
        self.same()
        rows, _ = self.same(start=50, stop=120)
        self.assertTrue(((rows >= 50) & (rows < 120)).all())                          # the rows are numbered in the whole file, inside the range
        grouped = vector_index.faiss_search(self.path, self.queries, 7, max_queries=2)
        self.np.testing.assert_array_equal(grouped[0], retriever.dense_search(self.path, self.queries, 7)[0])
        short = vector_index.faiss_search(self.path, self.queries, 500, start=10, stop=14)
        self.assertEqual(short[0].shape, (5, 4))                                      # fewer rows than k: all of them
        self.assertEqual(sorted(short[0][0].tolist()), [10, 11, 12, 13])
        with self.assertRaises(SystemExit):
            vector_index.faiss_search(self.path, self.queries, 3, start=150, stop=300)

    def test_equal_scores_come_in_the_order_of_the_lower_row(self):
        np = self.np
        twins = np.repeat(np.array([[1, 0], [0, 1], [1, 1]], np.float16), 2, axis=0)      # rows 0, 1 equal; 2, 3 equal; 4, 5 equal
        path = os.path.join(self.d, "t", "embeddings.npy")
        os.makedirs(os.path.dirname(path))
        np.save(path, twins)
        rows, _ = vector_index.faiss_search(path, np.array([[1, 0]], np.float32), 6)
        self.assertEqual(rows[0].tolist(), [0, 1, 4, 5, 2, 3])                           # rows 0, 1, 4 and 5 all score 1 and come lower row first; rows 2 and 3 score 0
        exact = retriever.dense_search(path, np.array([[1, 0]], np.float32), 6)[0]
        self.assertEqual(rows[0].tolist(), exact[0].tolist())

    def test_a_forced_rebuild_that_is_cut_off_leaves_no_record_so_the_half_written_index_is_never_read(self):
        vector_index.load_index(self.path)
        _, record = vector_index.index_files(self.path, 0, 200)
        self.assertTrue(os.path.isfile(record))
        vector_index._CACHE.clear()
        with mock.patch.object(vector_index.faiss_module(), "write_index", side_effect=OSError("cut off")):
            with self.assertRaises(OSError):
                vector_index.load_index(self.path, rebuild=True)
        self.assertFalse(os.path.isfile(record))
        vector_index._CACHE.clear()
        self.assertEqual(vector_index.load_index(self.path).ntotal, 200)               # the next call builds it again, whole
        self.assertTrue(os.path.isfile(record))

    def test_the_index_is_saved_read_again_and_made_again_when_the_embeddings_change(self):
        np = self.np
        vector_index.faiss_search(self.path, self.queries, 3)
        index_file, record_file = vector_index.index_files(self.path, 0, 200)
        self.assertTrue(os.path.isfile(index_file) and os.path.isfile(record_file))
        vector_index._CACHE.clear()
        with mock.patch.object(vector_index, "build_index", side_effect=AssertionError("built again")):
            vector_index.faiss_search(self.path, self.queries, 3)                          # read from the saved file
        changed = np.random.default_rng(2).normal(size=(200, 8)).astype(np.float16)
        np.save(self.path, changed)                                                        # another embedding file: the saved index is stale
        vector_index._CACHE.clear()
        rows, _ = vector_index.faiss_search(self.path, self.queries, 7)
        np.testing.assert_array_equal(rows, retriever.dense_search(self.path, self.queries, 7)[0])
        before = vector_index.index_files(self.path, 50, 120)[0]
        vector_index.faiss_search(self.path, self.queries, 3, start=50, stop=120)
        self.assertTrue(os.path.isfile(before))                                            # a range has its own index file

    def test_an_index_already_in_memory_is_used_again_without_reading_or_building_it(self):
        vector_index.faiss_search(self.path, self.queries, 3)
        for name in vector_index.index_files(self.path, 0, 200):
            os.remove(name)                                                                  # nothing on disk any more: a second search must come from memory
        with mock.patch.object(vector_index, "build_index", side_effect=AssertionError("built again")):
            rows, _ = vector_index.faiss_search(self.path, self.queries, 3)
        self.assertEqual(rows.shape, (5, 3))

    def test_the_comparison_counts_identical_searches_the_same_sets_and_the_largest_score_difference(self):
        np = self.np
        a = (np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), np.array([[3.0, 2.0, 1.0]] * 3, np.float32))
        b = (np.array([[1, 2, 3], [5, 4, 6], [7, 8, 10]]), np.array([[3.0, 2.0, 1.0], [3.0, 2.0, 1.0], [3.0, 2.0, 1.25]], np.float32))
        self.assertEqual(vector_index.comparison(a, b), (1, 2, 0.25))

    def test_the_check_command_prints_a_row_for_every_source_and_the_summary(self):
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            vector_index.vector_index_check_main(["--queries", "6", "--k", "2", "--data", self.d])
        out = text.getvalue()
        for source in ("textbooks", "cpg", "pubmed", "pmc"):
            self.assertIn(source, out)
        self.assertIn("the same chunks in the same order for", out)
        self.assertTrue(os.path.isdir(os.path.join(self.d, "processed", "index", "medcpt", "faiss")))

    def test_retrieve_with_the_faiss_backend_finds_chunks_with_the_scores_of_the_numpy_search_and_says_which_backend(self):
        other = os.path.join(self.dir.name + "_b")
        shutil.copytree(self.d, other)
        try:
            with mock.patch.object(vector_index, "faiss_search", wraps=vector_index.faiss_search) as spy:
                search(self.d, "--method", "medcpt", "--k", "3", "--backend", "numpy")
                self.assertEqual(spy.call_count, 0)                                          # --backend numpy is the reference search
                search(other, "--method", "medcpt", "--k", "3")
                self.assertGreater(spy.call_count, 0)                                        # and the default uses the FAISS index
            scores = lambda d, method: [[round(h["score"], 3) for h in r["hits"]] for r in read_jsonl(os.path.join(retriever.search_folder(d, "medqa", method), "validation.jsonl"))]      # noqa: E731
            self.assertEqual(scores(self.d, "medcpt"), scores(other, "medcpt"))
            self.assertEqual(read_json(os.path.join(search_dir(other, "medcpt"), "validation.json"))["search_backend"], "faiss")
            self.assertEqual(read_json(os.path.join(search_dir(self.d, "medcpt"), "validation.json"))["search_backend"], "numpy")
        finally:
            shutil.rmtree(other, ignore_errors=True)


class RetrievalTests(unittest.TestCase):
    def test_method_names_are_medcpt_alone_or_with_one_mode(self):
        self.assertEqual(retriever.parse_method("medcpt"), (["medcpt"], None))
        self.assertEqual(retriever.parse_method("medcpt.rat"), (["medcpt"], "rat"))
        self.assertEqual(retriever.parse_method("medcpt.bal"), (["medcpt"], "bal"))
        self.assertEqual(retriever.parse_method("medcpt.baseline"), (["medcpt"], "baseline"))
        for bad in ("bm25", "bge", "bge.rat", "bm25.rat", "bm25.bal", "bge.bal", "medcpt+bge.rank", "medcpt.rank", "medcpt.ce", "medcpt.", ".rat", "medcpt.rat.bal", "", "rat", "bal", "rag2", "medcpt.rag2", "medcpt.authors", "medcpt.question"):                       # the old name of the baseline method is no method any more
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

    def test_rerank_without_k_keeps_the_whole_pool_best_first(self):
        class Scorer:
            def score(self, query, passages):
                return [{"a": 1.0, "b": 3.0, "c": 3.0, "d": 2.0, "e": 0.5}[p] for p in passages]
        pool = [("x1", 0.9), ("x2", 0.8), ("x3", 0.7), ("x4", 0.6), ("x5", 0.5)]
        text = {"x1": "a", "x2": "b", "x3": "c", "x4": "d", "x5": "e"}
        self.assertEqual([c for c, _ in retriever.rerank("q", pool, Scorer(), text, None)], ["x2", "x3", "x4", "x1", "x5"])

    def test_a_score_threshold_keeps_the_hits_whose_rescaled_score_is_at_least_tau_and_always_the_best(self):
        ids = lambda hits: [h["id"] for h in hits]                                                                           # noqa: E731
        hits = [{"id": "a", "score": 9.0}, {"id": "b", "score": 8.0}, {"id": "c", "score": 5.0}, {"id": "d", "score": 1.0}]  # rescaled 1, 0.875, 0.5, 0
        self.assertEqual(ids(retriever.above_threshold(hits, 0.5)), ["a", "b", "c"])                  # at least: 0.5 stays
        self.assertEqual(ids(retriever.above_threshold(hits, 0.51)), ["a", "b"])
        self.assertEqual(ids(retriever.above_threshold(hits, 1.0)), ["a"])                            # only the best scores 1
        self.assertEqual(ids(retriever.above_threshold(hits, 0.001)), ["a", "b", "c"])                # the worst scores 0 and goes at any tau above 0
        self.assertEqual(ids(retriever.above_threshold([{"id": h["id"], "score": 10 * h["score"] - 7} for h in hits], 0.5)), ["a", "b", "c"])      # the scale does not matter
        self.assertEqual(ids(retriever.above_threshold([{"id": "x", "score": -1.0}, {"id": "y", "score": -3.0}, {"id": "z", "score": -7.0}], 0.5)), ["x", "y"])   # negative scores
        self.assertEqual(ids(retriever.above_threshold(list(reversed(hits)), 0.5)), ["c", "b", "a"])  # the order of the hits is kept
        self.assertEqual(ids(retriever.above_threshold([{"id": "p", "score": 0.5}, {"id": "q", "score": 0.5}], 1.0)), ["p", "q"])   # equal scores: nothing to tell apart, all stay
        self.assertEqual(retriever.above_threshold([], 0.5), [])

    def test_the_hits_at_k_of_a_pooled_search_are_k_per_source_pooled_re_ranked_k_kept(self):
        pool = [{"id": "A-2", "rank": 1}, {"id": "B-2", "rank": 1}, {"id": "B-1", "rank": 0}, {"id": "A-1", "rank": 0}]     # 2 per source, best score first
        ids = lambda hits: [h["id"] for h in hits]                                                                           # noqa: E731
        self.assertEqual(ids(retriever.select(pool, 1, True)), ["B-1"])               # k = 1: the better of the two sources' first hits, not the pool's first
        self.assertEqual(ids(retriever.select(pool, 2, True)), ["A-2", "B-2"])
        self.assertEqual(ids(retriever.select(pool, 1, False)), ["A-2"])              # a plain search: the first k
        self.assertEqual(ids(retriever.reachable(pool, 2)), ["A-2", "B-2", "B-1"])    # no k takes A-1: the filter need not judge it
        self.assertEqual(ids(retriever.reachable(pool, 1)), ["B-1"])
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
            pooled = {**reasoning, "rerank": {"against": "rationale"}}
            self.assertIsNone(retriever.search_problem("medcpt", meta, report, "q"))
            self.assertIsNone(retriever.search_problem("medcpt.baseline", pooled, report, "q"))
            self.assertIsNone(retriever.search_problem("medcpt.rat", reasoning, report, "q"))                                     # no re-ranking: no rule
            renamed = {**reasoning, "rerank": {"query": "the rationale, the same text as the retrieval query (the authors' released code)"}}
            self.assertIsNone(retriever.search_problem("medcpt.baseline", renamed, report, "q"))                                  # made as medcpt.authors
            for old in ({"query": "the original question text (the paper's text, Figure 1 and Section 3.4)"}, {"query": "the question text"}, {}):
                self.assertIn("against the question", retriever.search_problem("medcpt.baseline", {**reasoning, "rerank": old}, report, "q"))
                self.assertIn("against the question", retriever.search_problem("medcpt.baseline+filter", {**reasoning, "rerank": old}, report, "q"))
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
            self.assertIsNone(retriever.search_problem("medcpt.baseline", pooled, report, "q", os.path.join(d, "results")))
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


class FolderNameTests(unittest.TestCase):
    """Folders and files carry short names; the methods keep theirs, which are part of every run's fingerprint."""

    def test_a_method_has_a_short_folder_name_and_each_folder_name_gives_its_method_back(self):
        from src.retrieval.retriever import METHOD_OF_FOLDER, method_folder
        names = {"medcpt": "question", "medcpt.rat": "rationale", "medcpt.bal": "balanced", "medcpt.baseline": "rag2",
                 "medcpt.baseline+filter": "rag2_filter", "medcpt+filter": "question_filter",
                 "hybrid.baseline": "hybrid_rag2", "hybrid.baseline+filter": "hybrid_rag2_filter",
                 "medcpt.stepdownpool": "stepdownpool", "medcpt.stepdownpool+filter": "stepdownpool_filter",
                 "hybrid.stepdownpool": "hybrid_stepdownpool", "hybrid.stepdownpool+filter": "hybrid_stepdownpool_filter"}
        self.assertEqual({m: method_folder(m) for m in names}, names)
        self.assertEqual(METHOD_OF_FOLDER["rag2_filter"], "medcpt.baseline+filter")
        self.assertEqual(METHOD_OF_FOLDER["stepdownpool_filter"], "medcpt.stepdownpool+filter")
        self.assertEqual(len(METHOD_OF_FOLDER), 14)                                         # seven methods, each also after the filter
        self.assertFalse(any(c in name for name in names.values() for c in "+."))

    def test_a_run_folder_is_named_by_model_design_and_k_and_two_runs_never_share_a_name(self):
        from src.models.model import MODELS, SHORT
        from src.retrieval.retriever import METHOD_OF_FOLDER
        from src.runner import design_name, run_name
        self.assertEqual(set(SHORT), set(MODELS))
        self.assertEqual(len(set(SHORT.values())), len(SHORT))
        for method, name in (("medcpt.baseline+filter", "llama_rag2_k32"), ("hybrid.baseline+filter", "llama_hybrid_k32"), ("hybrid.stepdownpool+filter", "llama_merge_k32"),
                             ("medcpt.stepdownpool+filter", "llama_pool_k32"),
                             ("medcpt.baseline", "llama_rag2_nofilter_k32"), ("medcpt", "llama_standard_k32")):
            self.assertEqual(run_name("llama-3.1-8b-instruct", method, 32), name)
        self.assertEqual(run_name("mistral-small-3.2-24b-instruct", "medcpt.baseline+filter", 10, 0.5), "mistral_rag2_adaptive_k10")
        self.assertEqual(run_name("gpt-4o-mini-2024-07-18", "hybrid.baseline+filter", 4, 0.75), "gpt_hybrid_adaptive0.75_k4")
        designs = {design_name(m) for m in METHOD_OF_FOLDER.values()}
        self.assertEqual(len(designs), len(METHOD_OF_FOLDER))                          # every method of the code has its own design name
        with self.assertRaises(SystemExit):
            design_name("bm25")


class HybridFusionTests(unittest.TestCase):
    """The fusion of the supervisor's hybrid retrieval (Aziz et al. 2026, Eqs. 1 and 2), inside one source."""
    MEDICAL = [("A", 0.82), ("B", 0.80), ("C", 0.70)]
    GENERAL = [("B", 0.75), ("D", 0.74), ("A", 0.60)]

    def test_each_list_is_rescaled_to_0_1_and_a_list_of_equal_scores_gives_each_hit_1(self):
        scaled = retriever.minmax(self.MEDICAL)
        self.assertEqual((scaled["A"], scaled["C"]), (1.0, 0.0))
        self.assertAlmostEqual(scaled["B"], 0.8333333, places=6)
        self.assertEqual(retriever.minmax([("X", 0.5), ("Y", 0.5)]), {"X": 1.0, "Y": 1.0})

    def test_the_fused_score_is_alpha_bge_plus_the_rest_medcpt_and_a_chunk_one_list_missed_scores_0_there(self):
        fused = dict(retriever.fuse(self.MEDICAL, self.GENERAL, 10))
        self.assertAlmostEqual(fused["B"], 0.4 * 1.0 + 0.6 * (0.10 / 0.12), places=6)        # found by both lists: the best
        self.assertAlmostEqual(fused["A"], 0.4 * 0.0 + 0.6 * 1.0, places=6)                  # BGE's worst, MedCPT's best
        self.assertAlmostEqual(fused["D"], 0.4 * (0.14 / 0.15) + 0.6 * 0.0, places=6)        # only BGE found it: 0 on the MedCPT side
        self.assertAlmostEqual(fused["C"], 0.0, places=6)
        self.assertEqual([i for i, _ in retriever.fuse(self.MEDICAL, self.GENERAL, 10)], ["B", "A", "D", "C"])
        self.assertEqual([i for i, _ in retriever.fuse(self.MEDICAL, self.GENERAL, 2)], ["B", "A"])     # the k best

    def test_alpha_decides_the_weights_and_equal_scores_keep_the_medical_order(self):
        self.assertEqual([i for i, _ in retriever.fuse(self.MEDICAL, self.GENERAL, 4, alpha=0.0)][:2], ["A", "B"])     # MedCPT alone
        self.assertEqual([i for i, _ in retriever.fuse(self.MEDICAL, self.GENERAL, 4, alpha=1.0)][:2], ["B", "D"])     # BGE alone
        tie = retriever.fuse([("P", 1.0), ("Q", 1.0)], [("Q", 1.0), ("P", 1.0)], 2)
        self.assertEqual([i for i, _ in tie], ["P", "Q"])
        self.assertEqual(retriever.fuse([], [], 3), [])
        self.assertEqual(retriever.fuse([("A", 1.0)], [], 3), [("A", 0.6)])

    def test_the_hybrid_methods_are_baseline_and_stepdownpool_and_read_both_indexes(self):
        self.assertEqual(retriever.parse_method("hybrid.baseline"), (["medcpt", "bge"], "baseline"))
        self.assertEqual(retriever.parse_method("hybrid.baseline+filter"), (["medcpt", "bge"], "baseline"))
        for name in ("hybrid.stepdownpool", "hybrid.stepdownpool+filter"):      # the merge: both encoders, the sub-queries, pooled
            self.assertEqual(retriever.parse_method(name), (["medcpt", "bge"], "stepdownpool"), name)
        self.assertIn("hybrid.stepdownpool", retriever.METHOD_OF_FOLDER.values())
        self.assertEqual(retriever.search_folder("data", "second", "hybrid.stepdownpool+filter", "m").replace("\\", "/"), "data/processed/retrieval/second/hybrid_stepdownpool_filter/m")
        for bad in ("hybrid", "hybrid.rat", "hybrid.bal", "bge.baseline", "hybrid.stepdown", "hybrid.claims", "medcpt.stepdown", "hybrid.baseline+dedupe"):
            with self.subTest(method=bad), self.assertRaises(SystemExit):
                retriever.parse_method(bad)
        report = {"medcpt": {"files": {"embeddings.npy": {"sha256": "m1"}, "ids.txt": {"sha256": "m2"}}},
                  "bge": {"files": {"embeddings.npy": {"sha256": "b1"}, "ids.txt": {"sha256": "b2"}}}}
        self.assertEqual(retriever.search_files(report, "medcpt.baseline"), {"embeddings.npy": "m1", "ids.txt": "m2"})      # unchanged for the MedCPT methods
        self.assertEqual(retriever.search_files(report, "hybrid.baseline"),
                         {"medcpt/embeddings.npy": "m1", "medcpt/ids.txt": "m2", "bge/embeddings.npy": "b1", "bge/ids.txt": "b2"})
        self.assertEqual(retriever.search_files(report, "hybrid.stepdownpool"), retriever.search_files(report, "hybrid.baseline"))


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

    def test_medcpt_retrieval_ranks_by_inner_product_of_the_query_and_chunk_vectors(self):
        search(self.d, "--method", "medcpt", "--k", "2")
        self.assertEqual([[x["id"] for x in h["hits"]] for h in self.retrieved("medcpt")], [expected_hits(q, 2) for q in SEARCH_QUERIES])

    def test_a_run_takes_the_first_k_hits_of_a_larger_search_and_refuses_a_k_beyond_the_search(self):
        search(self.d, "--method", "medcpt", "--k", "3")
        full = {h["id"]: [x["id"] for x in h["hits"]] for h in self.retrieved("medcpt")}
        for k in (1, 2, 3):                                                      # one search serves every smaller k, as the grid 1, 2, 4, ... 32 does
            taken, _ = retriever.load_hits(self.d, "medqa", "medcpt", "validation", k)
            self.assertEqual(taken, {i: h[:k] for i, h in full.items()})
        with self.assertRaises(SystemExit):                                      # a k beyond the search is never filled up silently
            retriever.load_hits(self.d, "medqa", "medcpt", "validation", 4)

    def test_retrieve_writes_the_hits_and_what_they_are_made_from_and_searches_the_test_split_only_whole(self):
        search(self.d, "--method", "medcpt", "--k", "3", "--backend", "numpy")      # the fixture has tied scores: the reference order of ties is the NumPy one (FAISS is checked in FaissIndexTests)
        hits = self.retrieved("medcpt")
        self.assertEqual([h["id"] for h in hits], [q["id"] for q in QUESTIONS[:len(SEARCH_QUERIES)]])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in hits], [expected_hits(q, 3) for q in SEARCH_QUERIES])
        meta = self.meta("medcpt")
        self.assertEqual(meta["hits_by_source"], dict(Counter(x["id"].split("-")[0] for h in hits for x in h["hits"])))
        self.assertTrue(sum(meta["hits_by_source"].values()) > 0)
        self.assertEqual((meta["k"], meta["split"], meta["limit"], meta["question_file_sha256"]),
                         (3, "validation", None, file_sha256(os.path.join(self.d, "processed", "evaluation", "medqa", "validation.jsonl"))))
        self.assertEqual(meta["index_files"], {n: f["sha256"] for n, f in retriever.index_report(self.d)["medcpt"]["files"].items()})
        search(self.d, "--method", "medcpt", "--limit", "2", "--split", "train")
        self.assertEqual(len(self.retrieved("medcpt", "train")), 2)
        write_questions(self.d, "medqa", QUESTIONS, "test")
        with self.assertRaises(SystemExit):                                      # the test split is searched whole, never in part
            search(self.d, "--method", "medcpt", "--split", "test", "--limit", "2")
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "test.jsonl")))
        search(self.d, "--method", "medcpt", "--split", "test", "--k", "3")
        self.assertEqual([h["id"] for h in self.retrieved("medcpt", "test")], [q["id"] for q in QUESTIONS])

    def test_a_search_is_kept_per_question_set_and_one_set_never_reads_the_search_of_the_other(self):
        second = [{**q, "id": f"c{i}", "dataset": "second", "question": text} for i, (q, text) in enumerate(zip(QUESTIONS, reversed(SEARCH_QUERIES), strict=False))]
        write_questions(self.d, "second", second, "validation")
        search(self.d, "--method", "medcpt", "--k", "2")
        search(self.d, "--dataset", "second", "--method", "medcpt", "--k", "2")
        medqa_hits = self.retrieved("medcpt")
        second_hits = read_jsonl(os.path.join(retriever.search_folder(self.d, "second", "medcpt"), "validation.jsonl"))
        self.assertEqual([h["id"] for h in second_hits], [q["id"] for q in second])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in second_hits], [expected_hits(q["question"], 2) for q in second])
        self.assertEqual([[x["id"] for x in h["hits"]] for h in medqa_hits], [expected_hits(q, 2) for q in SEARCH_QUERIES])       # the MedQA search is untouched
        self.assertEqual((self.meta("medcpt")["dataset"], read_json(os.path.join(retriever.search_folder(self.d, "second", "medcpt"), "validation.json"))["dataset"]),
                         ("medqa", "second"))
        self.assertEqual(set(retriever.load_hits(self.d, "second", "medcpt", "validation", 2)[0]), {q["id"] for q in second})
        self.assertEqual(set(retriever.load_hits(self.d, "medqa", "medcpt", "validation", 2)[0]), {h["id"] for h in medqa_hits})

    def test_a_search_of_another_question_set_or_a_missing_one_is_refused_with_the_command_that_makes_it(self):
        write_questions(self.d, "second", QUESTIONS, "validation")
        search(self.d, "--method", "medcpt", "--k", "2")
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "second", "medcpt", "validation", 2)                  # no second search yet
        self.assertIn("--dataset second", str(stop.exception))
        shutil.copytree(retriever.search_folder(self.d, "medqa", "medcpt"), retriever.search_folder(self.d, "second", "medcpt"))
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "second", "medcpt", "validation", 2)                  # a MedQA search put in the second folder
        self.assertIn("was made for the medqa questions", str(stop.exception))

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
        self.assertFalse(os.path.exists(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "validation.jsonl")))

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
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.rat", "validation", 2, model=MODEL)[1]["method"], "medcpt.rat")
        write_jsonl(replies, [{"id": q["id"], "raw_output": "another " + reply(i)} for i, q in enumerate(questions)])      # the run changes
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt.rat", "validation", 2, model=MODEL)

    def test_a_balanced_search_takes_equal_numbers_from_each_source_and_baseline_reranks_them_against_the_rationale(self):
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
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.bal", "validation", 2)[1]["method"], "medcpt.bal")
        write_jsonl(replies, [{"id": q["id"], "raw_output": "other " + str(i)} for i, q in enumerate(questions)])              # the reasoning changes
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

    def test_a_hybrid_search_needs_the_bge_index_and_stops_without_it_or_when_it_changed(self):
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("build-index --encoder bge", str(stop.exception))
        build_fake_general_index(self.d)
        self.make()
        with open(os.path.join(self.d, "processed", "index", "bge", "embeddings.npy"), "ab") as f:
            f.write(b"\x00")
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("differs", str(stop.exception))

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

    def test_each_source_offers_the_fused_top_k_of_the_two_indexes_and_the_pool_keeps_its_rank_in_its_own_source(self):
        build_fake_general_index(self.d)
        self.make()
        section = retriever.index_report(self.d)["medcpt"]
        ids = retriever.read_ids(os.path.join(self.d, "processed", "index", "medcpt", "ids.txt"))
        for n, q in enumerate(self.questions):
            expected = {}
            for source, (low, high) in section["row_ranges"].items():
                med_rows, med_scores = retriever.dense_search(os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy"),
                                                              retriever_vectors(FakeQueryEncoder, self.rationales), self.K, start=low, stop=high)
                gen_rows, gen_scores = retriever.dense_search(os.path.join(self.d, "processed", "index", "bge", "embeddings.npy"),
                                                              retriever_vectors(FakeGeneralQueryEncoder, self.rationales), self.K, start=low, stop=high)
                med = [(ids[int(r)], float(s)) for r, s in zip(med_rows[n], med_scores[n], strict=True)]
                gen = [(ids[int(r)], float(s)) for r, s in zip(gen_rows[n], gen_scores[n], strict=True)]
                for rank, (chunk, _) in enumerate(retriever.fuse(med, gen, self.K)):
                    expected[chunk] = rank
            self.assertEqual({h["id"]: h["rank"] for h in self.saved()[q["id"]]}, expected, q["id"])

    def test_the_fusion_changes_what_the_search_offers_and_the_saved_search_says_how_it_was_made(self):
        build_fake_general_index(self.d)
        self.make("medcpt.baseline")
        self.make()
        self.assertNotEqual({q: {h["id"]: h["rank"] for h in hits} for q, hits in self.saved("medcpt.baseline").items()},
                            {q: {h["id"]: h["rank"] for h in hits} for q, hits in self.saved().items()})
        meta = utils.read_json(os.path.join(search_dir(self.d, "hybrid.baseline"), "validation.json"))
        self.assertEqual((meta["method"], meta["fusion"]["alpha"], meta["fusion"]["depth"], meta["query_encoder_general"]["encoder"]), ("hybrid.baseline", 0.4, self.K, "fake-bge"))
        self.assertEqual(sorted(meta["index_files"]), ["bge/embeddings.npy", "bge/ids.txt", "medcpt/embeddings.npy", "medcpt/ids.txt"])
        self.assertTrue(os.path.join(search_dir(self.d, "hybrid.baseline")).endswith(os.path.join("hybrid_rag2", MODEL)))
        self.assertEqual(retriever.load_hits(self.d, "medqa", "hybrid.baseline", "validation", 1, model=MODEL)[1]["method"], "hybrid.baseline")

    def test_a_hybrid_search_goes_stale_when_the_bge_index_is_rebuilt_and_the_two_systems_refuse_each_others_searches(self):
        build_fake_general_index(self.d)
        self.make()
        search(self.d, "--method", "medcpt.baseline", "--k", str(self.K), "--rationales", self.replies, reranker=OverlapCrossEncoder)
        for system, method in ((proposed, "medcpt.baseline"), (baseline, "hybrid.baseline")):
            with self.subTest(method=method), self.assertRaises(SystemExit):
                system_main = system.proposed_main if system is proposed else system.baseline_main
                system_main(["--model", MODEL, "--method", method, "--k", "1", "--dry-run", "--dataset", "medqa", "--data", self.d, "--results", os.path.join(self.d, "results")])
        report = retriever.index_report(self.d)
        report["bge"]["files"]["embeddings.npy"]["sha256"] = "0" * 64                     # an index other than the one the search was made with
        write_json(os.path.join(self.d, "processed", "index", "report.json"), report)
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "hybrid.baseline", "validation", 1, model=MODEL)

    def test_the_proposed_command_runs_on_the_hybrid_search_in_its_own_results_folder(self):
        build_fake_general_index(self.d)
        self.make()
        with logs_of(self, "proposed") as logs:
            self.assertEqual(proposed.proposed_main(["--model", MODEL, "--method", "hybrid.baseline", "--k", "1", "--dry-run", "--data", self.d,
                                                     "--results", os.path.join(self.d, "results")]), 0)
        text = "\n".join(logs.output).replace("\\", "/")
        self.assertIn("proposed/medqa/validation/llama_hybrid_nofilter_k1", text)


def write_subqueries(path, lists, model=MODEL):
    """A finished subqueries run: one record per question with its list of sub-queries (None when the reply held none), and the run.json that names the model."""
    write_jsonl(path, [{"id": f"q{i}", "pred": sub or None, "valid": bool(sub), "raw_output": json.dumps(sub)} for i, sub in enumerate(lists)])
    write_json(os.path.join(os.path.dirname(path), "run.json"), {"settings": {"model": model, "system": "subqueries"}, "status": "complete"})


@NEEDS_NUMPY
class StepdownSearchTests(Library):
    """medcpt.stepdownpool is RAG²'s retrieval step searched with the reasoning and the sub-queries, pooled."""
    K = 3

    def setUp(self):
        super().setUp()
        self.questions = load_questions(self.d, "medqa", "validation")
        self.rationales = ["insulin glucose diabetes screening in adults", "aspirin fever pain", "guideline diabetes", "fever treatment trial",
                           "aspirin insulin drugs", "pain fever"]
        self.subs = [["a", "bb", "ccc"], ["dddd", "eeeee"], [], ["f"], ["gg", "hhh", "iiii", "jjjjj"], ["k"]]       # the fake encoder keys on the length of a text
        self.replies = os.path.join(self.d, "closed.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"{self.rationales[i]}\nAnswer: A"} for i, q in enumerate(self.questions)])
        self.subfile = os.path.join(self.d, "subs", "predictions.jsonl")
        os.makedirs(os.path.dirname(self.subfile))
        write_subqueries(self.subfile, self.subs)

    def make(self, method="medcpt.stepdownpool", *extra):
        args = ["--method", method, "--k", str(self.K), "--rationales", self.replies, *extra]
        if retriever.parse_method(method)[1] in retriever.SUBQUERY_MODES and "--subqueries" not in extra:
            args += ["--subqueries", self.subfile]
        OverlapCrossEncoder.asked = []
        search(self.d, *args, reranker=OverlapCrossEncoder)

    def saved(self, method):
        return {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_dir(self.d, method), "validation.jsonl"))}

    def test_the_pool_is_reranked_against_the_reasoning_alone_and_the_search_says_which_sub_queries_it_used(self):
        self.make()
        for n, q in enumerate(self.questions):
            self.assertEqual({h["id"]: h["rank"] for h in self.saved("medcpt.stepdownpool")[q["id"]]}, self.expected_pool([self.rationales[n], *self.subs[n]]), q["id"])
        self.assertTrue(set(OverlapCrossEncoder.asked) <= set(self.rationales), "the re-ranker is asked with the reasoning, never with a sub-query")
        meta = utils.read_json(os.path.join(search_dir(self.d, "medcpt.stepdownpool"), "validation.json"))
        self.assertEqual(meta["method"], "medcpt.stepdownpool")
        self.assertEqual(meta["rerank"]["against"], "rationale")
        self.assertEqual((meta["stepdown"]["queries_per_question"], meta["stepdown"]["questions_without_subqueries"]), (round((4 + 3 + 1 + 2 + 5 + 2) / 6, 3), 1))
        self.assertEqual(meta["subqueries"]["sha256"], file_sha256(self.subfile))

    def test_the_sub_queries_change_what_a_source_offers_and_a_question_without_any_is_searched_as_in_rag2(self):
        """A textbook source of four chunks made so that the fake encoder ranks them A, C, B, D for the reasoning (an even number of letters) and D, B, C, A
        for a sub-query of an odd number of letters: with k = 2 the reasoning alone offers A and C, the reasoning with sub-queries offers A and D."""
        self.K = 2
        texts = {"A": "beta theta", "C": "omega delta kappa beta zeta", "B": "delta zeta delta lambda delta omega theta epsilon alpha",
                 "D": "kappa alpha theta delta sigma omega eta eta lambda gamma zeta iota"}
        write_corpus(self.d, {**SEARCH_CORPUS, "textbooks": [{"id": f"textbook-s-{n}", "text": t} for n, t in texts.items()]})
        shutil.rmtree(os.path.join(self.d, "processed", "index"))
        build_fake_index(self.d)
        self.make()
        self.make("medcpt.baseline")
        step, base = self.saved("medcpt.stepdownpool"), self.saved("medcpt.baseline")
        books = lambda hits: sorted(h["id"].rsplit("-", 1)[1] for h in hits if h["id"].startswith("textbook"))      # noqa: E731
        self.assertEqual((books(base["q0"]), books(step["q0"])), (["A", "C"], ["A", "B", "C", "D"]))
        self.assertEqual({h["id"]: h["rank"] for h in step["q2"]}, {h["id"]: h["rank"] for h in base["q2"]})       # q2 has no sub-query: RAG²'s search

    def expected_pool(self, texts):
        """{chunk id: best rank} for one question searched with `texts`, as the pooled search should keep it: every source's lists pooled."""
        section = retriever.index_report(self.d)["medcpt"]
        ids = retriever.read_ids(os.path.join(self.d, "processed", "index", "medcpt", "ids.txt"))
        matrix = os.path.join(self.d, "processed", "index", "medcpt", "embeddings.npy")
        expected = {}
        for source, (low, high) in section["row_ranges"].items():
            lists = []
            for text in texts:
                rows, scores = retriever.dense_search(matrix, retriever_vectors(FakeQueryEncoder, [text]), self.K, start=low, stop=high)
                lists.append([(ids[int(r)], float(s)) for r, s in zip(rows[0], scores[0], strict=True)])
            expected.update(retriever.pool_queries(lists)[1])
        return expected

    def expected_hybrid_pool(self, texts):
        """{chunk id: best rank} for one question searched with `texts` by both encoders: inside each source every query's two lists are fused on their own, then the queries are pooled."""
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
            expected.update(retriever.pool_queries(lists)[1])
        return expected

    def test_the_merge_searches_the_reasoning_and_every_subquery_with_both_encoders_fuses_each_query_and_pools_them(self):
        build_fake_general_index(self.d)
        self.make("hybrid.stepdownpool")
        self.make("medcpt.stepdownpool")
        self.make("hybrid.baseline")
        merge, pool, hybrid = self.saved("hybrid.stepdownpool"), self.saved("medcpt.stepdownpool"), self.saved("hybrid.baseline")
        ranks = lambda hits: {h["id"]: h["rank"] for h in hits}                                    # noqa: E731
        differs_from_pool = differs_from_hybrid = False
        for n, q in enumerate(self.questions):
            self.assertEqual(ranks(merge[q["id"]]), self.expected_hybrid_pool([self.rationales[n], *self.subs[n]]), q["id"])
            differs_from_pool = differs_from_pool or ranks(merge[q["id"]]) != ranks(pool[q["id"]])
            differs_from_hybrid = differs_from_hybrid or ranks(merge[q["id"]]) != ranks(hybrid[q["id"]])
        self.assertTrue(differs_from_pool, "the fusion changes what the pool holds")
        self.assertTrue(differs_from_hybrid, "the sub-queries change what the pool holds")
        self.assertEqual(ranks(merge["q2"]), ranks(hybrid["q2"]))                                  # q2 has no sub-query: design 1's search
        meta = utils.read_json(os.path.join(search_dir(self.d, "hybrid.stepdownpool"), "validation.json"))
        self.assertEqual((meta["method"], meta["fusion"]["alpha"], meta["rerank"]["against"], meta["query_encoder_general"]["encoder"]),
                         ("hybrid.stepdownpool", 0.4, "rationale", "fake-bge"))
        self.assertIn("pooled", meta["fusion"]["queries"])
        self.assertNotIn("queries", utils.read_json(os.path.join(search_dir(self.d, "hybrid.baseline"), "validation.json"))["fusion"])      # design 1's record is unchanged
        self.assertEqual(sorted(meta["index_files"]), ["bge/embeddings.npy", "bge/ids.txt", "medcpt/embeddings.npy", "medcpt/ids.txt"])
        self.assertEqual(meta["subqueries"]["sha256"], file_sha256(self.subfile))
        self.assertTrue(set(OverlapCrossEncoder.asked) <= set(self.rationales), "the re-ranker is asked with the reasoning, never with a sub-query")
        self.assertTrue(search_dir(self.d, "hybrid.stepdownpool").endswith(os.path.join("hybrid_stepdownpool", MODEL)))
        with self.assertRaises(SystemExit):                                                        # the sub-queries are needed
            search(self.d, "--method", "hybrid.stepdownpool", "--k", "2", "--rationales", self.replies)
        with self.assertRaises(SystemExit):                                                        # only the pooled merge exists, not a turn-taking one
            self.make("hybrid.stepdown")
        retriever.load_hits(self.d, "medqa", "hybrid.stepdownpool", "validation", 2, model=MODEL)      # current
        with logs_of(self, "proposed") as logs:
            self.assertEqual(proposed.proposed_main(["--model", MODEL, "--method", "hybrid.stepdownpool", "--k", "2", "--dry-run", "--data", self.d,
                                                     "--results", os.path.join(self.d, "results")]), 0)
        self.assertIn("proposed/medqa/validation/llama_merge_nofilter_k2", "\n".join(logs.output).replace("\\", "/"))
        with self.assertRaises(SystemExit):                                                        # RAG² has no part of it
            baseline.baseline_main(["--model", MODEL, "--method", "hybrid.stepdownpool", "--k", "2", "--dry-run", "--data", self.d,
                                    "--results", os.path.join(self.d, "results")])
        write_subqueries(self.subfile, [["changed query"]] * 6)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "hybrid.stepdownpool", "validation", 2, model=MODEL)
        self.assertIn("other sub-queries", str(stop.exception))

    def test_variant_a_pools_every_querys_top_k_with_its_best_rank_so_nothing_is_cut_before_the_reranker(self):
        """With the four-chunk textbook of the test above (the reasoning ranks A, C, B, D; a sub-query D, B, C, A) and k = 2 the pool offers all four:
        A and D at rank 0, C and B at rank 1."""
        self.K = 2
        texts = {"A": "beta theta", "C": "omega delta kappa beta zeta", "B": "delta zeta delta lambda delta omega theta epsilon alpha",
                 "D": "kappa alpha theta delta sigma omega eta eta lambda gamma zeta iota"}
        write_corpus(self.d, {**SEARCH_CORPUS, "textbooks": [{"id": f"textbook-s-{n}", "text": t} for n, t in texts.items()]})
        shutil.rmtree(os.path.join(self.d, "processed", "index"))
        build_fake_index(self.d)
        self.make("medcpt.stepdownpool")
        pool = self.saved("medcpt.stepdownpool")
        for n, q in enumerate(self.questions):
            self.assertEqual({h["id"]: h["rank"] for h in pool[q["id"]]}, self.expected_pool([self.rationales[n], *self.subs[n]]), q["id"])
        books = lambda hits: {h["id"].rsplit("-", 1)[1]: h["rank"] for h in hits if h["id"].startswith("textbook")}      # noqa: E731
        self.assertEqual(books(pool["q0"]), {"A": 0, "D": 0, "C": 1, "B": 1})
        meta = utils.read_json(os.path.join(search_dir(self.d, "medcpt.stepdownpool"), "validation.json"))
        self.assertEqual((meta["method"], meta["rerank"]["against"]), ("medcpt.stepdownpool", "rationale"))
        self.assertIn("nothing is cut", meta["stepdown"]["merge"])
        self.assertTrue(set(OverlapCrossEncoder.asked) <= set(self.rationales), "the re-ranker is asked with the reasoning, never with a sub-query")
        self.assertTrue(search_dir(self.d, "medcpt.stepdownpool").endswith(os.path.join("stepdownpool", MODEL)))
        for k in (1, 2, 3):                                                                       # the hits at k are the pool members within the top k of some query
            for q in self.questions:
                chosen = retriever.select(pool[q["id"]], k, True)
                self.assertTrue(all(h["rank"] < k for h in chosen))
        for args in ((), ("--subqueries", self.subfile)):                                          # like stepdown: needs its sub-queries, and only it takes them
            with self.subTest(args=args), self.assertRaises(SystemExit):
                search(self.d, "--method", "medcpt.baseline" if args else "medcpt.stepdownpool", "--k", "2", "--rationales", self.replies, *args)

    def test_a_score_threshold_keeps_of_the_k_best_those_whose_rescaled_score_is_high_enough_and_says_so(self):
        self.make("medcpt.baseline")
        saved = self.saved("medcpt.baseline")
        plain, info = retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", self.K, model=MODEL)
        fewer = same = 0
        for k in (2, self.K):
            for tau in (0.3, 0.6, 1.0):
                got, got_info = retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", k, model=MODEL, tau=tau)
                for qid, rows in saved.items():
                    chosen = retriever.select(rows, k, True)
                    low, high = min(h["score"] for h in chosen), max(h["score"] for h in chosen)
                    expected = [h["id"] for h in chosen if high == low or (h["score"] - low) / (high - low) >= tau]       # written out, not the function's own code
                    self.assertEqual(got[qid], expected, (qid, k, tau))
                    self.assertTrue(got[qid], "the best passage always stays")
                    fewer += len(expected) < len(chosen)
                    same += len(expected) == len(chosen)
                    if tau == 1.0:                                                                  # only what ties for the best score stays
                        self.assertEqual(len(got[qid]), sum(h["score"] == high for h in chosen))
                self.assertEqual(got_info["threshold"]["tau"], tau)
                self.assertEqual(got_info["hits_sha256"], info["hits_sha256"])                    # the same saved search, chosen from differently
        self.assertTrue(fewer and same, "the fixture has questions that lose passages and questions that lose none")
        self.assertNotIn("threshold", info)                                                       # a run without --tau keeps the settings (and the fingerprint) it had
        search(self.d, "--method", "medcpt", "--k", "2")                                            # a plain search for the first refusal
        with self.assertRaises(SystemExit) as stop:                                                 # a plain search has no cross-encoder scores
            retriever.load_hits(self.d, "medqa", "medcpt", "validation", 2, model=MODEL, tau=0.5)
        self.assertIn("score threshold", str(stop.exception))

    def test_the_proposed_command_with_tau_runs_a_plain_rag2_search_in_a_folder_that_names_the_threshold(self):
        self.make("medcpt.baseline")
        run = lambda *extra: proposed.proposed_main(["--model", MODEL, "--method", "medcpt.baseline", "--k", "3", "--dry-run", "--data", self.d,      # noqa: E731
                                                     "--results", os.path.join(self.d, "results"), *extra])
        def dry(*extra):
            with logs_of(self, "proposed") as logs:
                self.assertEqual(run(*extra), 0)
            return "\n".join(logs.output).replace("\\", "/")
        text = dry("--tau", "0.5")
        self.assertIn("proposed/medqa/validation/llama_rag2_nofilter_adaptive_k3", text)
        self.assertIn("medcpt.baseline k=3, adaptive (tau 0.5)", text)
        fingerprint = lambda t: re.search(r"config_sha256 (\w+)", t).group(1)                          # noqa: E731
        words = lambda t: int(re.search(r"hold ([\d,]+) words", t).group(1).replace(",", ""))          # noqa: E731
        near_all, near_all_too, best_only = dry("--tau", "0.0001"), dry("--tau", "0.0002"), dry("--tau", "1")
        self.assertEqual(words(near_all), words(near_all_too))                                        # the same passages ...
        self.assertNotEqual(fingerprint(near_all), fingerprint(near_all_too))                         # ... but another threshold is another run
        self.assertLess(words(best_only), words(near_all))                                            # --tau reaches the selection: fewer passages, shorter prompts
        with self.assertRaises(SystemExit) as stop:                                                  # without --tau plain RAG² is not the proposed RAG
            run()
        self.assertIn("standard RAG or RAG²", str(stop.exception))
        for bad in ("0", "1.5", "-0.2"):
            with self.subTest(tau=bad), self.assertRaises(SystemExit) as stop:
                run("--tau", bad)
            self.assertIn("--tau must be above 0", str(stop.exception))
        for system_main in (baseline.baseline_main, standard.standard_main):                         # RAG² and the standard RAG have no threshold
            with self.subTest(command=system_main.__module__), self.assertRaises(SystemExit):
                system_main(["--model", MODEL, "--k", "3", "--tau", "0.5", "--dry-run", "--data", self.d])

    def test_a_stepdown_search_needs_its_sub_queries_from_the_same_model_and_goes_stale_when_they_change(self):
        for args in ((), ("--subqueries", self.subfile)):                                       # none; and --subqueries for another method
            with self.subTest(args=args), self.assertRaises(SystemExit):
                search(self.d, "--method", "medcpt.baseline" if args else "medcpt.stepdownpool", "--k", "2", "--rationales", self.replies, *args)
        other = os.path.join(self.d, "other", "predictions.jsonl")
        os.makedirs(os.path.dirname(other))
        write_subqueries(other, self.subs, model="mistral-small-3.2-24b-instruct")
        with self.assertRaises(SystemExit) as stop:
            self.make("medcpt.stepdownpool", "--subqueries", other)
        self.assertIn("one model writes both", str(stop.exception))
        self.make()
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, model=MODEL)[1]["method"], "medcpt.stepdownpool")
        row = lambda: [r for r in check_pipeline(self.d, os.path.join(self.d, "results")) if r[1].startswith("search medqa medcpt.stepdownpool")]      # noqa: E731
        self.assertEqual([r[0] for r in row()], ["ok"])                                          # the status check knows the new search
        write_subqueries(self.subfile, [["changed query"]] * 6)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, model=MODEL)
        self.assertIn("other sub-queries", str(stop.exception))
        self.assertEqual([r[0] for r in row()], ["PROBLEM"])                                     # and says when it went stale

    def test_a_search_goes_stale_when_the_saved_replies_are_read_differently_and_a_better_reading_needs_no_new_call(self):
        write_jsonl(self.subfile, [{"id": f"q{i}", "pred": None, "valid": False,
                                    "raw_output": 'Sure:\n1. **A**: "first query a"\n2. **B**: "second query b"' if i == 0 else "no queries here"} for i in range(6)])
        self.make()
        meta = utils.read_json(os.path.join(search_dir(self.d, "medcpt.stepdownpool"), "validation.json"))
        self.assertEqual(meta["subqueries"]["counts"], {"q0": 2, "q1": 0, "q2": 0, "q3": 0, "q4": 0, "q5": 0})      # read from the reply although "pred" is null
        self.assertEqual(meta["stepdown"]["questions_without_subqueries"], 5)
        retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, model=MODEL)                      # current
        with mock.patch.object(retriever, "parse_subqueries", lambda text, letters=None: None):                    # a rule that reads nothing
            with self.assertRaises(SystemExit) as stop:
                retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, model=MODEL)
        self.assertIn("another reading", str(stop.exception))
        meta["subqueries"].pop("counts")                                                                           # a search made before the counts were recorded
        utils.write_json(os.path.join(search_dir(self.d, "medcpt.stepdownpool"), "validation.json"), meta)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, model=MODEL)
        self.assertIn("did not record", str(stop.exception))

    def test_a_subqueries_run_that_was_moved_is_still_known_by_its_content(self):
        self.make()
        results = os.path.join(self.d, "results")
        moved = os.path.join(results, "retrieval", "subqueries", "medqa", "validation", "llama", "predictions.jsonl")
        os.makedirs(os.path.dirname(moved))
        os.replace(self.subfile, moved)                                                                          # the path the search recorded is gone
        retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, results=results, model=MODEL)      # found again by its SHA-256
        write_subqueries(moved, [["changed query"]] * 6)
        with self.assertRaises(SystemExit) as stop:
            retriever.load_hits(self.d, "medqa", "medcpt.stepdownpool", "validation", 1, results=results, model=MODEL)
        self.assertIn("other sub-queries", str(stop.exception))

    def test_a_subqueries_run_that_misses_a_question_is_refused(self):
        write_subqueries(self.subfile, self.subs[:4])
        with self.assertRaises(SystemExit) as stop:
            self.make()
        self.assertIn("no record for 2 questions", str(stop.exception))


class SubqueriesCommandTests(Library):
    """The subqueries command: the supervisor's prompt to one model, one record per question, resumable, paid only with --allow-paid."""
    validation = False

    def setUp(self):
        super().setUp()
        write_questions(self.d, "medqa", QUESTIONS, "validation")
        self.results = os.path.join(self.d, "results")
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
            return subqueries.subqueries_main(["--model", MODEL, "--data", self.d, "--results", self.results, *extra])

    def folder(self):
        return os.path.join(self.results, "retrieval", "subqueries", "medqa", "validation", "llama")

    def test_a_paid_run_needs_allow_paid_and_a_dry_run_needs_no_key_and_asks_nothing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit):
                subqueries.subqueries_main(["--model", MODEL, "--data", self.d, "--results", self.results])
            self.assertEqual(subqueries.subqueries_main(["--model", MODEL, "--data", self.d, "--results", self.results, "--dry-run"]), 0)
        self.assertFalse(os.path.exists(self.folder()))

    def test_every_question_gets_one_record_with_its_sub_queries_and_an_unusable_reply_gets_none(self):
        self.assertEqual(self.command("--allow-paid"), 0)
        saved = {r["id"]: r for r in read_jsonl(os.path.join(self.folder(), "predictions.jsonl"))}
        self.assertEqual(sorted(saved), [q["id"] for q in QUESTIONS])
        self.assertEqual(saved["q0"]["pred"], ["query 1 a", "query 1 b"])                           # the repeat is left out
        self.assertIsNone(saved["q1"]["pred"])
        self.assertEqual((saved["q1"]["valid"], saved["q0"]["valid"]), (False, True))
        self.assertTrue(all("Question:\nQ0\n\nOptions:\nA. x\nB. y" in t or "Options:" in t for t in self.asked))
        info = utils.read_json(os.path.join(self.folder(), "run.json"))
        self.assertEqual((info["status"], info["settings"]["system"], info["settings"]["n_subqueries"], info["settings"]["prompt"]),
                         ("complete", "subqueries", 6, "stepdown_v2_cardio"))
        self.assertEqual(info["settings"]["prompt_sha256"], subqueries.prompt_sha256())

    def test_a_stopped_run_resumes_and_never_asks_a_saved_question_again(self):
        self.command("--allow-paid", "--limit", "2")
        self.assertEqual(len(self.asked), 2)
        self.command("--allow-paid")
        self.assertEqual(len(self.asked), 6)                                                          # only the four missing questions were asked
        self.command("--allow-paid")
        self.assertEqual(len(self.asked), 6)                                                          # a finished run asks nothing

    def test_the_status_check_lists_a_subqueries_run_like_any_other_run(self):
        self.command("--allow-paid")
        rows = [r for r in check_pipeline(self.d, self.results) if r[1].startswith("run subqueries")]
        self.assertEqual(rows, [("ok", "run subqueries/medqa/validation/llama", "complete, 6/6 answered")])

    def test_the_test_split_is_locked_and_a_subqueries_folder_cannot_be_scored(self):
        with self.assertRaises(SystemExit):
            self.command("--allow-paid", "--split", "test")
        self.command("--allow-paid")
        with self.assertRaises(SystemExit):
            evaluate.evaluate_folder(self.folder(), self.d)


def retriever_vectors(encoder_class, texts):
    return retriever.encode_queries(list(texts), encoder_class(), 32)


class BaselineRerankTests(Library):
    """medcpt.baseline is RAG²'s retrieval step: the rationale is the query of the whole step, so the cross-encoder pairs each candidate with the
    rationale, as the paper's Figure 1 draws it and the authors' retriever/rerank.py does; a search re-ranked against the question is refused."""
    def setUp(self):
        super().setUp()
        self.questions = load_questions(self.d, "medqa", "validation")
        self.rationales = ["insulin glucose diabetes screening in adults", "aspirin fever pain", "guideline diabetes", "fever treatment trial",
                           "aspirin insulin drugs", "pain fever"]
        self.replies = os.path.join(self.d, "closed.jsonl")
        write_replies(self.replies, [{"id": q["id"], "raw_output": f"{self.rationales[i]}\nAnswer: A"} for i, q in enumerate(self.questions)])

    def make(self, *extra, k="2", reranker=None):
        OverlapCrossEncoder.asked = []
        search(self.d, "--method", "medcpt.baseline", "--k", k, "--rationales", self.replies, *extra, reranker=reranker or OverlapCrossEncoder)
        return OverlapCrossEncoder.asked

    def saved(self):
        return {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.jsonl"))}

    def test_the_pool_is_re_ranked_against_the_rationale_never_the_question(self):
        asked = self.make()
        self.assertEqual(set(asked), set(self.rationales))
        self.assertFalse(set(asked) & {q["question"] for q in self.questions})
        passages = {c["id"]: c["text"] for c in SEARCH_CHUNKS}
        for i, q in enumerate(self.questions):
            words = set(re.findall(r"\w+", self.rationales[i].lower()))
            scores = [len(words & set(re.findall(r"\w+", passages[h["id"]].lower()))) for h in self.saved()[q["id"]]]
            self.assertEqual(scores, sorted(scores, reverse=True))                          # best first against the rationale
        rerank = utils.read_json(os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.json"))["rerank"]
        self.assertEqual(rerank["against"], "rationale")
        self.assertIn("rationale", rerank["query"])

    def test_the_search_belongs_to_one_model_picks_each_k_from_its_pool_and_needs_the_rationales(self):
        self.make()
        self.assertTrue(search_dir(self.d, "medcpt.baseline").endswith(os.path.join("rag2", MODEL)))
        write_question_report(self.d)
        for k in (1, 2):
            taken = retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", k, model=MODEL)[0]
            for qid, hits in self.saved().items():
                self.assertEqual(taken[qid], [h["id"] for h in retriever.select(hits, k, True)])
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt.baseline", "--k", "2", reranker=OverlapCrossEncoder)          # needs --rationales
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2)                                    # and the model

    def test_a_search_re_ranked_against_the_question_is_refused(self):
        self.make()
        write_question_report(self.d)
        path = os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.json")
        meta = utils.read_json(path)
        write_json(path, {**meta, "rerank": {**meta["rerank"], "against": None, "query": "the original question text (the paper's text, Figure 1)"}})
        with self.assertRaises(SystemExit) as caught:
            retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, model=MODEL)
        self.assertIn("against the question", str(caught.exception))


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
class PerModelSearchTests(Library):
    """The base paper lets the SAME model write the reasoning and answer, so each model keeps its own saved search: one never replaces or stands in
    for another's."""
    def setUp(self):
        super().setUp()
        self.results = os.path.join(self.d, "results")
        self.closed = self.closed_run("llama-3.1-8b-instruct", "Reasoning about case")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))

    def closed_run(self, model, words):
        folder = os.path.join(self.results, "no_retrieval", "medqa", "validation", model)
        write_replies(os.path.join(folder, "predictions.jsonl"),
                      [{"id": q["id"], "raw_output": f"{words} {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)], model)
        return folder

    def hits_file(self, model):
        return os.path.join(search_dir(self.d, "medcpt.baseline", model), "validation.jsonl")

    def test_each_model_has_its_own_search_and_making_one_never_replaces_another(self):
        llama = file_sha256(self.hits_file("llama-3.1-8b-instruct"))
        with self.assertRaises(SystemExit) as caught:                                    # Mistral has no search yet: it is told how to make one
            retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, model="mistral-small-3.2-24b-instruct")
        self.assertIn("retrieve", str(caught.exception))
        self.assertIn("--rationales", str(caught.exception))
        mistral = self.closed_run("mistral-small-3.2-24b-instruct", "Mistral's own reasoning about case")
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(mistral, "predictions.jsonl"))
        self.assertEqual(file_sha256(self.hits_file("llama-3.1-8b-instruct")), llama)       # Llama's search is untouched
        self.assertTrue(os.path.isfile(self.hits_file("mistral-small-3.2-24b-instruct")))
        for model in ("llama-3.1-8b-instruct", "mistral-small-3.2-24b-instruct"):
            self.assertEqual(utils.read_json(os.path.join(search_dir(self.d, "medcpt.baseline", model), "validation.json"))["model"], model)
            self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, model=model)[1]["method"], "medcpt.baseline")

    def test_a_reasoning_search_names_its_model_and_a_bare_replies_file_cannot_make_one(self):
        with self.assertRaises(SystemExit) as caught:
            retriever.search_folder(self.d, "medqa", "medcpt.baseline")                              # a reasoning search needs a model
        self.assertIn("which model", str(caught.exception))
        self.assertEqual(retriever.search_folder(self.d, "medqa", "medcpt"), retriever.search_folder(self.d, "medqa", "medcpt", "any-model"))   # a plain search is the same for every model
        os.remove(os.path.join(self.closed, "run.json"))                                    # replies with no run.json: whose reasoning is it?
        with self.assertRaises(SystemExit) as caught:
            search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", os.path.join(self.closed, "predictions.jsonl"))
        self.assertIn("run.json", str(caught.exception))

    def test_a_renamed_closed_book_run_is_still_known_by_its_content(self):
        moved = os.path.join(self.results, "no_retrieval", "medqa", "validation", "renamed-folder")
        os.rename(self.closed, moved)
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", 2, results=self.results, model="llama-3.1-8b-instruct")[1]["k"], 2)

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
        self.assertTrue(all(len(r["hits"]) == 3 + 2 + 1 + 1 for r in read_jsonl(os.path.join(self.out, "validation.jsonl"))))   # the whole pool of k = 3 (k = 2: 6)
