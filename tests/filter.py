"""Tests of src/models/filter.py: the RAG² filter (labels, training, apply, check). Unit tests and integration tests (the modules together, on temporary files and local fakes) side by side; no network, no key, no credit."""
import contextlib
import glob
import io
import json
import math
import os
import shutil
import unittest
from unittest import mock

from src import runner, utils
from src.data.preprocessing import load_questions
from src.evaluation import evaluate
from src.models import filter as flt
from src.models import model as models
from src.retrieval import corpus, retriever
from src.utils import file_sha256, read_jsonl, write_json, write_jsonl, write_text
from tests.offline import (
    MODEL,
    NEEDS_NUMPY,
    QUESTIONS,
    SEARCH_CHUNKS,
    SEARCH_QUERIES,
    FakeClient,
    FakeCrossEncoder,
    Library,
    logs_of,
    search,
    search_dir,
    write_questions,
    write_replies,
)


class FilterLabelTests(unittest.TestCase):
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

class SignalCheckTests(unittest.TestCase):
    """auc_rank, bootstrap_auc and signal_row: the numbers behind `filter-check`."""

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


@NEEDS_NUMPY
class FilterLabelsCommandTests(Library):
    validation = False
    def setUp(self):
        super().setUp()
        self.calls, self.routes = [], []
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")

    def client(self, probs=True):
        calls = self.calls

        class Fake:
            def __init__(fake, name, log=None, logprobs=False, route=None):
                self.assertTrue(logprobs)                                    # the labels need the log-probabilities of the reasoning
                self.routes.append(route)

            def ask(fake, text):
                calls.append(text)
                reply = {"text": "Reasoning.\nAnswer: " + ("A" if len(text) % 3 else "B"), "finish_reason": "stop", "served_by": "fake@host",
                         "tokens_in": 10, "tokens_out": 5}
                return {**reply, "logprob_sum": -float(len(text) % 7 + 1), "logprob_tokens": 5} if probs else reply
        return Fake

    def command(self, *args, probs=True):
        with mock.patch.object(models, "Client", self.client(probs)), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            return flt.filter_labels_main(["--model", "llama-3.1-8b-instruct", "--questions", "4", "--method", "medcpt", "--data", self.d,
                                                     "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file", *args])    # a later --questions or --method wins

    def folder(self):
        return os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")

    def test_a_dry_run_counts_the_calls_and_writes_nothing_and_a_paid_run_needs_allow_paid(self):
        with logs_of(self, "filter-labels") as logs, mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.command("--dry-run"), 0)
        self.assertIn("4 closed-book calls and 12 one-passage calls", "\n".join(logs.output))
        with self.assertRaises(SystemExit):
            self.command()
        self.assertEqual(self.calls, [])
        self.assertFalse(os.path.exists(self.folder()))

    def test_every_question_is_asked_closed_book_and_with_each_of_its_passages_and_labelled_by_the_papers_tree(self):
        self.command("--allow-paid")
        self.assertEqual(len(self.calls), 4 + 12)
        self.assertEqual(sum("retrieved documents" in c for c in self.calls), 12)
        rows = read_jsonl(os.path.join(self.folder(), "labels.jsonl"))
        self.assertEqual(sorted(r["id"] for r in rows), sorted(f"{q['id']}#{k}" for q in QUESTIONS[:4] for k in (1, 2, 3)))
        with open(os.path.join(self.folder(), "report.json"), encoding="utf-8") as f:
            report = json.load(f)
        self.assertEqual((report["pairs"], sum(report["labels"].values()), report["pairs_with_perplexity"]), (12, 12, 12))
        self.assertIsNotNone(report["tau"])
        closed = {r["id"]: r for r in read_jsonl(os.path.join(self.folder(), "closed_book", "predictions.jsonl"))}
        pairs = {r["id"]: r for r in read_jsonl(os.path.join(self.folder(), "with_passage", "predictions.jsonl"))}
        self.assertTrue(all("logprob_sum" in r for r in [*closed.values(), *pairs.values()]))            # kept with every saved reply
        self.assertEqual({r["id"]: r["label"] for r in rows}, {r["id"]: r["label"] for r in flt.make_labels(
            load_questions(self.d, "medqa", "train")[:4], closed, pairs)[0]})
        hits = {r["id"]: [h["id"] for h in r["hits"]] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "train.jsonl"))}
        self.assertTrue(all(r["chunk_id"] == hits[r["question_id"]][r["rank"] - 1] for r in rows))        # the pair's passage is the question's rank-th hit
        self.assertEqual([r["system"] for r in read_jsonl(os.path.join(self.d, "results", "experiments.jsonl"))], ["filter_labels_closed", "filter_labels_pairs"])
        self.command("--allow-paid")                                                                      # finished: nothing is asked again
        self.assertEqual(len(self.calls), 16)

    def test_a_host_that_returns_no_log_probabilities_stops_the_labelling_and_writes_no_labels(self):
        with self.assertRaises(SystemExit) as stop:
            self.command("--allow-paid", probs=False)
        self.assertIn("log-probabilities", str(stop.exception))
        self.assertFalse(os.path.exists(os.path.join(self.folder(), "labels.jsonl")))

    def closed_only(self, *args, folder=None):
        return self.command("--allow-paid", "--closed-only", "--method", "medcpt.baseline", *args, *(["--folder", folder] if folder else []))

    def test_the_closed_book_stage_alone_asks_only_the_closed_book_questions_and_needs_no_search_and_names_the_next_step(self):
        with logs_of(self, "filter-labels") as logs:
            self.closed_only()                                                                       # there is no medcpt.baseline search yet
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(all("retrieved documents" not in c for c in self.calls))
        self.assertFalse(os.path.exists(os.path.join(self.folder(), "labels.jsonl")) or os.path.exists(os.path.join(self.folder(), "with_passage")))
        self.assertEqual(len(read_jsonl(os.path.join(self.folder(), "closed_book", "predictions.jsonl"))), 4)
        text = "\n".join(logs.output)
        self.assertIn("--method medcpt.baseline --split train", text)
        self.assertIn("--rationales", text)

    def dry_run_text(self, *args):
        with logs_of(self, "filter-labels") as logs:
            self.command("--dry-run", *args)
        return "\n".join(logs.output)

    def test_a_dry_run_says_how_many_calls_are_really_new_and_warns_when_the_saved_run_has_other_settings(self):
        self.command("--allow-paid", "--questions", "2", "--method", "medcpt", "--route", "coreweave/bf16")          # 2 closed + 6 pair calls saved
        shutil.copytree(os.path.join(self.folder(), "closed_book"), os.path.join(self.d, "processed", "filter", "second", "closed_book"))
        text = self.dry_run_text("--closed-only", "--route", "coreweave/bf16", "--folder", "second", "--method", "medcpt.baseline")
        self.assertIn("2 of the 4 questions already have a saved reply", text)
        self.assertIn("2 new calls", text)
        self.assertIn("other settings (model_settings)", self.dry_run_text("--closed-only", "--folder", "second", "--method", "medcpt.baseline"))   # --route forgotten
        text = self.dry_run_text("--route", "coreweave/bf16", "--method", "medcpt")                                  # the whole labelling, in the first folder
        self.assertIn("closed_book: 2 of 4 calls already have a saved reply: 2 new calls", text)
        self.assertIn("with_passage: 6 of 12 calls already have a saved reply: 6 new calls", text)

class FakeFilter:
    """Stands in for the Flan-T5 filter: a passage that mentions Aspirin is helpful (probability 0.9), any other 0.1; keeps the best epoch's file."""
    trained, saves, created, logs, loaded = [], [], [], [], []
    crash_after = None                                                      # an epoch after which the fake training is "killed"

    @classmethod
    def new(cls, base=None, device=None, seed=0, bfloat16=False):
        FakeFilter.created.append((base, bfloat16))
        return cls()

    @classmethod
    def load(cls, folder, device=None):
        FakeFilter.loaded.append(folder)
        return cls()

    def train(self, train, held, epochs, lr, micro_batch, accumulate, optimizer, seed, log, on_epoch=None, start_epoch=1, resume=None, checkpoint=None):
        FakeFilter.trained.append({"train": train, "held": held, "epochs": epochs, "lr": lr, "optimizer": optimizer, "batch": micro_batch * accumulate,
                                   "start_epoch": start_epoch, "resume": resume})
        history = []
        for epoch in range(start_epoch, epochs + 1):
            self.epoch = epoch
            at = min(epoch, 5) - 1                                          # after epoch 5 the fake stays where it was
            metrics = {"epoch": epoch, "train_loss": 1.0 / epoch,           # recall is best at epoch 2, the AUC at epoch 3
                       "held_out": {"recall": [0.5, 0.7, 0.6, 0.6, 0.6][at], "auc": [0.5, 0.6, 0.9, 0.8, 0.7][at]}}
            history.append(metrics)
            stop = on_epoch(epoch, metrics)
            if checkpoint:
                checkpoint(epoch, lambda path: write_text(path, f"optimizer after epoch {epoch}\n"))
            if epoch == FakeFilter.crash_after:
                raise RuntimeError("the laptop went to sleep")
            if stop:                                                        # the real train() stops here too
                break
        return history

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        write_text(os.path.join(folder, "model.safetensors"), f"weights of epoch {self.epoch}\n")
        if flt.LAST not in os.path.normpath(folder).split(os.sep):              # the saves of the kept model, not of the training's last state
            FakeFilter.saves.append(self.epoch)

    def probabilities(self, inputs, batch_size=16, log=None):
        FakeFilter.logs.append(log)                                                                      # filter-apply and filter-check pass their logger
        return [0.9 if "Evidence: Aspirin" in text.replace("Evidence: Aspirin and", "Evidence: Aspirin") else 0.1 for text in inputs]


@NEEDS_NUMPY
class RagFilterCommandTests(Library):
    def setUp(self):
        super().setUp()
        FakeFilter.trained, FakeFilter.saves, FakeFilter.crash_after = [], [], None
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")
        search(self.d, "--method", "medcpt", "--split", "validation", "--k", "3")
        hits = read_jsonl(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "train.jsonl"))
        self.labels = [{"id": f"{r['id']}#{k}", "question_id": r["id"], "chunk_id": h["id"], "rank": k, "label": ["helpful", "not_helpful", "discard"][(n + k) % 3]}
                       for n, r in enumerate(hits) for k, h in enumerate(r["hits"], 1)]
        self.folder = os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)

    def train(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, *args])

    def apply(self, *args, method="medcpt", split="validation"):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", method, "--split", split, "--data", self.d, *args])

    def test_the_filter_judges_the_saved_search_of_the_model_named_and_writes_beside_it(self):
        self.train("--epochs", "1")
        replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies)
        with self.assertRaises(SystemExit) as caught:                                      # a reasoning search needs the model whose search it is
            self.apply(method="medcpt.baseline")
        self.assertIn("which model", str(caught.exception))
        self.apply("--model", MODEL, method="medcpt.baseline")
        out = search_dir(self.d, "medcpt.baseline+filter")
        self.assertTrue(out.endswith(os.path.join("rag2_filter", MODEL)))
        self.assertEqual(utils.read_json(os.path.join(out, "validation.json"))["method"], "medcpt.baseline+filter")
        self.assertEqual(retriever.load_hits(self.d, "medqa", "medcpt.baseline+filter", "validation", 2, model=MODEL)[1]["method"], "medcpt.baseline+filter")
        with self.assertRaises(SystemExit):                                                 # another model has no search to judge
            self.apply("--model", "mistral-small-3.2-24b-instruct", method="medcpt.baseline")

    def test_the_filter_judges_the_search_of_the_question_set_asked_for_and_leaves_the_other_alone(self):
        self.train("--epochs", "1")
        second = [{**q, "id": f"c{i}", "dataset": "second", "question": f"Second case {i} {text}"} for i, (q, text) in enumerate(zip(QUESTIONS, SEARCH_QUERIES, strict=True))]
        write_questions(self.d, "second", second, "validation")
        search(self.d, "--dataset", "second", "--method", "medcpt", "--k", "3")
        self.apply("--dataset", "second")
        out = retriever.search_folder(self.d, "second", "medcpt+filter")
        self.assertEqual(utils.read_json(os.path.join(out, "validation.json"))["dataset"], "second")
        self.assertEqual(set(retriever.load_hits(self.d, "second", "medcpt+filter", "validation", 2)[0]), {q["id"] for q in second})
        self.assertFalse(os.path.exists(retriever.search_folder(self.d, "medqa", "medcpt+filter")))       # MedQA's search was not judged
        with self.assertRaises(SystemExit):
            self.apply("--dataset", "medqa", "--split", "test")                                           # no MedQA test search exists

    def test_training_uses_the_helpful_and_not_helpful_pairs_keeps_the_best_epoch_and_records_it(self):
        with mock.patch.object(flt, "held_out", lambda question_id, share=0.1: question_id in ("q2", "q3")):         # two questions are held out
            self.train("--epochs", "3", "--lr", "0.001", "--optimizer", "adafactor", "--micro-batch", "2", "--accumulate", "3")
        [call] = FakeFilter.trained
        self.assertEqual((call["epochs"], call["lr"], call["optimizer"], call["batch"]), (3, 0.001, "adafactor", 6))
        used = len(call["train"]) + len(call["held"])
        self.assertEqual(used, sum(1 for r in self.labels if r["label"] != "discard"))                  # discarded pairs are not trained on
        self.assertEqual(FakeFilter.saves, [1, 2, 3])                                                   # each epoch had a better AUC than the one before
        with open(os.path.join(self.folder, "training.json"), encoding="utf-8") as f:
            record = json.load(f)
        self.assertEqual((record["kept_epoch"], record["kept_held_out_score"], record["train_pairs"], record["held_out_pairs"]),
                         (3, 0.9, len(call["train"]), len(call["held"])))                               # the AUC decides, not the recall at 0.5
        interval = record["kept_held_out_auc_ci95"]                                                     # how far the kept AUC can be trusted (None when only one kind is held out)
        if len({h[1] for h in call["held"]}) == 2:
            self.assertTrue(0 <= interval[0] <= interval[1] <= 1)
        else:
            self.assertIsNone(interval)
        held = FakeFilter().probabilities([h[0] for h in call["held"]])
        expected, at = flt.choose_threshold(held, [h[1] for h in call["held"]])
        self.assertGreater(len(call["held"]), 1)
        self.assertEqual((record["threshold"], record["held_out_recall_at_threshold"]), (expected, at))
        self.assertIn(expected, (0.1, 0.9))                                                                 # chosen among the values the filter gave
        weights = os.path.join(self.folder, "weights", "model.safetensors")
        self.assertEqual(record["weights_sha256"], file_sha256(weights))
        with open(weights, encoding="utf-8") as f:
            self.assertEqual(f.read(), "weights of epoch 3\n")
        self.assertEqual(record["labels_sha256"], file_sha256(os.path.join(self.folder, "labels.jsonl")))

    def label_by_aspirin(self, discard=0):
        """Labels that the fake filter ranks perfectly: a passage is helpful when it starts with Aspirin. The first `discard` pairs are marked
        discarded instead (in the file, but never to be scored or trained on)."""
        texts = corpus.load_passages(self.d, {r["chunk_id"] for r in self.labels})
        self.labels = [{**r, "label": "discard" if i < discard else "helpful" if texts[r["chunk_id"]].startswith("Aspirin") else "not_helpful"}
                       for i, r in enumerate(self.labels)]
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        self.assertEqual({r["label"] for r in self.labels} - {"discard"}, {"helpful", "not_helpful"})
        self.usable = [r for r in self.labels if r["label"] != "discard"]

    def test_a_filter_without_trained_weights_stops_with_the_way_out(self):
        with self.assertRaises(SystemExit) as caught:
            self.apply()
        self.assertIn("filter-train", str(caught.exception))

    def cross_validate(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter):
            return flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--folds", "2", "--epochs", "2", *args])

    def cv_record(self, name="crossval.json"):
        with open(os.path.join(self.folder, name), encoding="utf-8") as f:
            return json.load(f)

    def test_a_cut_short_night_continues_with_the_unfinished_folds_only(self):
        self.label_by_aspirin()
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 2)
        os.remove(os.path.join(self.folder, "crossval.json"))
        os.remove(os.path.join(self.folder, "crossval", "fold1.json"))                                              # the second fold never finished
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 3)                                                         # one more training, not two
        self.assertEqual(self.cv_record()["out_of_fold"]["auc"], 1.0)
        self.cross_validate()
        self.assertEqual(len(FakeFilter.trained), 3)                                                         # all folds done: nothing is trained again

    def test_saved_folds_made_with_other_settings_or_other_labels_are_never_mixed_in(self):
        self.label_by_aspirin()
        self.cross_validate()
        with self.assertRaises(SystemExit) as caught:
            flt.filter_train_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--folds", "2", "--epochs", "3"])
        self.assertIn("other settings", str(caught.exception))
        self.labels = [dict(r, label="helpful" if i % 2 else "not_helpful") for i, r in enumerate(self.labels)]
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels)
        with self.assertRaises(SystemExit):
            self.cross_validate()

    def test_folds_that_cannot_be_trained_say_why_in_plain_words(self):
        self.label_by_aspirin()
        with self.assertRaises(SystemExit) as caught:
            self.cross_validate("--folds", "4", "--limit-examples", "4")                              # 4 pairs of 2 questions in 4 folds: a fold is empty
        message = str(caught.exception)
        self.assertIn("too few questions", message)
        self.assertIn("label kind", message)
        self.assertFalse(os.path.exists(os.path.join(self.folder, "crossval_check")))                       # nothing was saved

    def test_a_stopped_training_goes_on_after_its_last_finished_epoch_and_ends_as_one_that_never_stopped(self):
        record_path, last = os.path.join(self.folder, "training.json"), os.path.join(self.folder, flt.LAST)
        self.train("--epochs", "5")
        whole = utils.read_json(record_path)
        self.assertFalse(os.path.exists(last))                                                  # a finished training leaves no state behind
        shutil.rmtree(os.path.join(self.folder, "weights"))
        os.remove(record_path)
        FakeFilter.crash_after, FakeFilter.trained = 2, []
        with self.assertRaises(RuntimeError):
            self.train("--epochs", "5")
        self.assertEqual(os.listdir(last), ["epoch2"])                                           # the newest epoch only
        self.assertEqual(utils.read_json(os.path.join(last, "epoch2", "state.json"))["epoch"], 2)
        self.assertEqual((utils.read_json(record_path)["complete"], utils.read_json(record_path)["epochs_done"]), (False, 2))
        FakeFilter.crash_after, FakeFilter.trained = None, []
        self.train("--epochs", "5")
        [call] = FakeFilter.trained
        self.assertEqual((call["start_epoch"], os.path.basename(call["resume"])), (3, "optimizer.pt"))   # epochs 1 and 2 are not repeated
        self.assertEqual(utils.read_json(record_path), whole)
        self.assertFalse(os.path.exists(last))

    def test_the_newest_whole_state_is_used_and_a_state_cut_off_while_written_is_dropped(self):
        last = os.path.join(self.d, "weights_last")
        utils.write_json(os.path.join(last, "epoch2", "state.json"), {"fingerprint": "f", "epoch": 2})
        write_text(os.path.join(last, "epoch3.new", "model.safetensors"), "half written\n")      # no state.json: cut off
        self.assertEqual(flt.resume_state(last, "f"), (os.path.join(last, "epoch2"), {"fingerprint": "f", "epoch": 2}))
        self.assertEqual(os.listdir(last), ["epoch2"])
        utils.write_json(os.path.join(last, "epoch3.new", "state.json"), {"fingerprint": "f", "epoch": 3})   # whole, not yet renamed
        self.assertEqual(flt.resume_state(last, "f")[1]["epoch"], 3)
        utils.write_json(os.path.join(last, "epoch10", "state.json"), {"fingerprint": "f", "epoch": 10})      # 10 is newer than 3 (not by text)
        self.assertEqual(flt.resume_state(last, "f")[1]["epoch"], 10)
        self.assertEqual(flt.resume_state(os.path.join(self.d, "nothing"), "f"), (None, None))

    def test_applying_a_trained_filter_also_reports_its_progress(self):
        self.train()
        with logs_of(self, "filter-apply") as logs:
            self.apply()
        self.assertTrue(any("pairs judged" in line for line in logs.output))

    def test_a_stopped_pass_goes_on_from_the_chunks_already_judged_and_gives_the_same_search(self):
        self.train()
        self.apply("--batch-size", "2")
        out = search_dir(self.d, "medcpt+filter")
        whole = read_jsonl(os.path.join(out, "validation.jsonl"))
        pairs = sum(len(r["hits"]) for r in whole)
        self.assertGreater(pairs, 4)
        os.remove(os.path.join(out, "validation.jsonl"))
        for cache in glob.glob(os.path.join(self.folder, flt.JUDGED + "-*.jsonl")):
            os.remove(cache)                                                                   # a pass that has judged nothing yet
        calls, crash = [], [True]

        class Crashing(FakeFilter):
            def probabilities(self, inputs, batch_size=16, log=None):
                calls.append(len(inputs))
                if len(calls) == 2 and crash[0]:
                    crash[0] = False                                                              # it crashes once, then works
                    raise RuntimeError("the GPU ran out of memory")
                return super().probabilities(inputs, batch_size, log)
        with mock.patch.object(flt, "JUDGE_BATCHES", 1), mock.patch.object(flt, "Filter", Crashing):
            with self.assertRaises(RuntimeError):                                              # stops on the second chunk of 2 pairs
                flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", "medcpt", "--batch-size", "2", "--data", self.d])
            checkpoint = os.path.join(out, "validation.partial.jsonl")
            self.assertEqual(len(read_jsonl(checkpoint)), 1 + 1)                                 # the header and the one finished chunk
            calls.clear()
            flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", "medcpt", "--batch-size", "2", "--data", self.d])
        self.assertEqual(sum(calls), pairs - 2)                                                  # only the pairs after the saved chunk were judged
        self.assertEqual(read_jsonl(os.path.join(out, "validation.jsonl")), whole)
        self.assertFalse(os.path.exists(checkpoint))                                             # a finished pass leaves no checkpoint

    def test_a_pair_is_judged_once_whatever_the_search_the_cut_off_or_the_rerun_and_new_weights_start_again(self):
        self.train()
        judged = []

        class Counting(FakeFilter):
            def probabilities(self, inputs, batch_size=16, log=None):
                judged.append(list(inputs))
                return super().probabilities(inputs, batch_size, log)

        def apply(*args, method="medcpt"):
            with mock.patch.object(flt, "Filter", Counting):
                flt.filter_apply_main(["--filter", "llama-3.1-8b-instruct", "--method", method, "--data", self.d, *args])
        apply()
        first = {text for part in judged for text in part}
        self.assertEqual(sum(len(p) for p in judged), len(first))                              # every pair once
        whole = read_jsonl(os.path.join(search_dir(self.d, "medcpt+filter"), "validation.jsonl"))
        judged.clear()
        FakeFilter.loaded.clear()
        apply("--threshold", "0.3")                                                            # another cut-off: nothing to judge, nothing loaded
        self.assertEqual((judged, FakeFilter.loaded), ([], []))
        self.assertEqual([[h["p_helpful"] for h in r["hits"]] for r in read_jsonl(os.path.join(search_dir(self.d, "medcpt+filter"), "validation.jsonl"))],
                         [[h["p_helpful"] for h in r["hits"]] for r in whole])                # the same probabilities, read back from the file
        search(self.d, "--method", "medcpt.bal", "--split", "validation", "--k", "2")           # another search: only its new pairs are judged
        apply(method="medcpt.bal")
        second = {text for part in judged for text in part}
        self.assertTrue(second)
        self.assertFalse(second & first)
        judged.clear()
        write_text(os.path.join(self.folder, "weights", "model.safetensors"), "weights of a retrained filter\n")      # new weights
        apply()
        self.assertEqual({text for part in judged for text in part}, first)                    # every pair is judged again
        judged.clear()
        self.assertEqual(len(glob.glob(os.path.join(self.folder, flt.JUDGED + "-*.jsonl"))), 2)     # one file per filter: old weights, new weights
        current = flt.judged_path(self.folder, {"weights": file_sha256(os.path.join(self.folder, "weights", "model.safetensors")), "bf16": False})
        self.assertTrue(os.path.isfile(current))                                               # the key of the judged files already on disk is unchanged
        with open(current, "ab") as f:
            f.write(b'{"k": "half-writ')                                                       # a kill in the middle of a write
        judged.clear()
        apply()
        self.assertEqual(judged, [])                                                           # the cut line is dropped, the rest is used

    def test_apply_decides_by_argmax_as_the_authors_unless_a_number_is_asked_for(self):
        self.train()
        out = os.path.join(self.d, "processed", "retrieval", "medqa", "question_filter", "validation.json")

        def helpful():
            with open(out, encoding="utf-8") as f:
                return json.load(f)["filter"]

        self.apply()                                                                # the default: argmax, whatever cut-off training saved
        info = helpful()
        self.assertEqual((info["threshold"], info["rule"].split()[0]), (0.5, "argmax"))
        self.assertTrue(0 < info["helpful"] < info["pairs"])                        # the filter's probabilities are 0.1 and 0.9
        self.apply("--threshold", "0.3")                                            # a number given by hand
        self.assertEqual(helpful()["threshold"], 0.3)
        for wrong in ("0", "1.5", "best", "tuned"):
            with self.assertRaises(SystemExit):
                self.apply("--threshold", wrong)
        self.apply()
        self.assertEqual(helpful()["threshold"], 0.5)

    def test_on_each_pooled_search_the_filter_judges_what_some_k_selects_and_each_k_keeps_its_helpful_ones(self):
        self.train()
        replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        for method in ("medcpt.baseline",):
            with self.subTest(method=method):
                search(self.d, "--method", method, "--k", "2", "--rationales", replies)
                self.apply("--model", MODEL, method=method)
                source = {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_dir(self.d, method), "validation.jsonl"))}
                path = os.path.join(search_dir(self.d, method + "+filter"), "validation.jsonl")
                judged = {r["id"]: r["hits"] for r in read_jsonl(path)}
                for qid, hits in source.items():
                    self.assertEqual([h["id"] for h in judged[qid]], [h["id"] for h in retriever.reachable(hits, 2)])
                self.assertLess(sum(map(len, judged.values())), sum(map(len, source.values())))          # what no k selects is not judged
                for k in (1, 2):
                    kept = retriever.load_hits(self.d, "medqa", method + "+filter", "validation", k, model=MODEL)[0]
                    for qid, hits in source.items():
                        verdict = {h["id"]: h["helpful"] for h in judged[qid]}
                        self.assertEqual(kept[qid], [h["id"] for h in retriever.select(hits, k, True) if verdict[h["id"]]])
                rows = read_jsonl(path)
                del rows[0]["hits"][0]["helpful"]                                                         # a passage at k = 2 that was never judged
                write_jsonl(path, rows)
                with self.assertRaises(SystemExit) as caught:
                    retriever.load_hits(self.d, "medqa", method + "+filter", "validation", 2, model=MODEL)
                self.assertIn("filter-apply again", str(caught.exception))

    def test_the_score_threshold_is_applied_to_the_k_best_before_the_filter_removes_the_unhelpful_ones(self):
        self.train()
        replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies)
        self.apply("--model", MODEL, method="medcpt.baseline")
        path = os.path.join(search_dir(self.d, "medcpt.baseline+filter"), "validation.jsonl")
        rows = read_jsonl(path)
        for r in rows:
            for position, h in enumerate(r["hits"]):                                                 # the saved hits are best first; distinct scores, no ties
                h["score"], h["helpful"] = 10.0 - 3 * position, position > 0                        # the filter drops the best passage of every question and keeps the others
        write_jsonl(path, rows)
        differs = False
        for k in (1, 2):
            for tau in (0.2, 0.5, 1.0):
                got = retriever.load_hits(self.d, "medqa", "medcpt.baseline+filter", "validation", k, model=MODEL, tau=tau)[0]
                for r in rows:
                    chosen = retriever.select(r["hits"], k, True)
                    low, high = min(h["score"] for h in chosen), max(h["score"] for h in chosen)
                    threshold_first = [h["id"] for h in chosen if (high == low or (h["score"] - low) / (high - low) >= tau) and h["helpful"]]
                    helpful = [h for h in chosen if h["helpful"]]
                    filter_first = [h["id"] for h in retriever.above_threshold(helpful, tau)] if helpful else []
                    self.assertEqual(got[r["id"]], threshold_first, (r["id"], k, tau))
                    differs = differs or threshold_first != filter_first
        self.assertTrue(differs, "the two orders give different passages for some question, so the test can tell them apart")

    def test_the_retrieval_check_loads_each_k_on_its_own(self):
        replies = os.path.join(self.d, "replies", "predictions.jsonl")
        write_replies(replies, [{"id": q["id"], "raw_output": f"Reasoning about case {i}.\nAnswer: A"} for i, q in enumerate(QUESTIONS)])
        search(self.d, "--method", "medcpt.baseline", "--k", "2", "--rationales", replies)
        path = os.path.join(search_dir(self.d, "medcpt.baseline"), "validation.jsonl")
        rows = read_jsonl(path)
        for r in rows:                                     # the best passage is second in its own source: k = 1 is not the first of k = 2
            second = next(h for h in r["hits"] if h["rank"] == 1)
            r["hits"] = [second] + [h for h in r["hits"] if h is not second]
        write_jsonl(path, rows)
        seen = {}

        def record(group, hits, passages, ks, seed=0, draws=1000):
            seen[ks[0]] = hits
            return {ks[0]: {"questions": 0}}
        with mock.patch.object(evaluate, "answer_mention", record), contextlib.redirect_stdout(io.StringIO()):
            evaluate.retrieval_check_main(["--search", f"medcpt.baseline:{MODEL}", "--ks", "1,2", "--data", self.d])
        self.assertEqual(seen, {k: retriever.load_hits(self.d, "medqa", "medcpt.baseline", "validation", k, model=MODEL)[0] for k in (1, 2)})
        self.assertTrue(all(seen[1][q] != seen[2][q][:1] for q in seen[1]))

    def test_a_check_run_keeps_nothing_and_bad_labels_stop_the_command(self):
        self.train("--limit-examples", "3", "--epochs", "1")
        self.assertTrue(os.path.isfile(os.path.join(self.folder, "training_check.json")))
        self.assertFalse(os.path.exists(os.path.join(self.folder, "training.json")) or os.path.exists(os.path.join(self.folder, "weights")))
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), [{**r, "label": "helpful"} for r in self.labels])           # one kind of label only
        with self.assertRaises(SystemExit):
            self.train()
        os.remove(os.path.join(self.folder, "labels.jsonl"))
        with self.assertRaises(SystemExit):
            self.train()
        with self.assertRaises(SystemExit):
            self.train("--epochs", "0")

    def test_the_filter_marks_every_hit_and_baseline_asks_only_with_the_helpful_ones_of_the_first_k(self):
        with self.assertRaises(SystemExit):
            self.apply()                                                                                # not trained yet
        self.train()
        self.apply()
        out = os.path.join(self.d, "processed", "retrieval", "medqa", "question_filter")
        rows = read_jsonl(os.path.join(out, "validation.jsonl"))
        base = {r["id"]: r["hits"] for r in read_jsonl(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "validation.jsonl"))}
        passage = {c["id"]: c["text"] for c in SEARCH_CHUNKS}
        for r in rows:
            self.assertEqual([h["id"] for h in r["hits"]], [h["id"] for h in base[r["id"]]])             # the same hits in the same order
            self.assertEqual([h["helpful"] for h in r["hits"]], [passage[h["id"]].startswith("Aspirin") for h in r["hits"]])
            self.assertTrue(all(h["p_helpful"] in (0.9, 0.1) for h in r["hits"]))
        with open(os.path.join(out, "validation.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.assertEqual((meta["method"], meta["source_search"]["sha256"], meta["filter"]["weights"]["sha256"]),
                         ("medcpt+filter", file_sha256(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "validation.jsonl")),
                          file_sha256(os.path.join(self.folder, "weights", "model.safetensors"))))
        self.assertEqual(meta["filter"]["helpful"], sum(h["helpful"] for r in rows for h in r["hits"]))
        self.apply("--threshold", "0.9")                                                                  # "above" the threshold: 0.9 is not above 0.9
        with open(os.path.join(out, "validation.json"), encoding="utf-8") as f:
            self.assertEqual(json.load(f)["filter"]["helpful"], 0)
        self.apply()
        for k in (1, 2, 3):
            kept, info = retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", k)
            self.assertEqual(kept, {r["id"]: [h["id"] for h in r["hits"][:k] if h["helpful"]] for r in rows})
            self.assertEqual(info["method"], "medcpt+filter")
        kept, _ = retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", 1)
        self.assertTrue(any(not ids for ids in kept.values()) and any(ids for ids in kept.values()))        # with k = 1 both cases occur in this test
        sent = []

        class Recording(FakeClient):
            def ask(client, text):
                sent.append(text)
                return FakeClient.ask(client, text)
        with mock.patch.object(models, "Client", Recording), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            runner.rag_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt+filter", "--k", "1", "--allow-paid", "--data", self.d,
                             "--results", os.path.join(self.d, "results"), "--env-file", "no-such-file"], system="baseline", command="baseline",
                            description="", method_help="", default_method="medcpt+filter", check_method=lambda method: None, default_k=1)   # the method guard is tested apart
        self.assertEqual(sum("retrieved documents" in text for text in sent), sum(1 for ids in kept.values() if ids))
        self.assertEqual(sum("retrieved documents" not in text and text.startswith(runner.PAPER_PROMPT.split("{")[0]) for text in sent),
                         sum(1 for ids in kept.values() if not ids))                                     # no helpful passage: the closed-book prompt
        folder = os.path.join(self.d, "results", "baseline", "medqa", "validation", "llama_standard_filter_k1")
        self.assertEqual({p["id"]: p["context_ids"] for p in read_jsonl(os.path.join(folder, "predictions.jsonl"))}, kept)

    def test_a_filtered_search_goes_stale_with_its_search_or_its_filter_and_cannot_be_made_by_retrieve(self):
        self.train()
        self.apply()
        retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", 2)
        with self.assertRaises(SystemExit):
            self.apply(method="medcpt+filter")
        with self.assertRaises(SystemExit):
            search(self.d, "--method", "medcpt+filter")
        with open(os.path.join(self.d, "processed", "evaluation", "medqa", "validation.jsonl"), "ab") as f:            # the questions of the search changed
            f.write(b"\n")
        with self.assertRaises(SystemExit):
            self.apply()
        with open(os.path.join(self.d, "processed", "evaluation", "medqa", "validation.jsonl"), "rb") as f:
            text = f.read()
        with open(os.path.join(self.d, "processed", "evaluation", "medqa", "validation.jsonl"), "wb") as f:
            f.write(text[:-1])
        weights = os.path.join(self.folder, "weights", "model.safetensors")
        with open(weights, "a", encoding="utf-8") as f:
            f.write("changed\n")
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", 2)                           # another filter than the one that judged
        self.train()
        search(self.d, "--method", "medcpt", "--split", "validation", "--k", "4")                       # the search changes: the filtered one is stale
        with self.assertRaises(SystemExit):
            retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", 2)
        self.apply()
        self.assertEqual(len(retriever.load_hits(self.d, "medqa", "medcpt+filter", "validation", 2)[0]), 6)


@NEEDS_NUMPY
class FilterCheckCommandTests(Library):
    """filter-check on a small labelled set: every signal is scored against the labels, with an interval, and nothing but signals.json is written."""
    validation = False
    def setUp(self):
        super().setUp()
        FakeFilter.created = []
        write_questions(self.d, "medqa", [{**q, "question": f"Train question {i} fever"} for i, q in enumerate(QUESTIONS)], "train")
        search(self.d, "--method", "medcpt", "--split", "train", "--limit", "4", "--k", "3")
        hits = read_jsonl(os.path.join(self.d, "processed", "retrieval", "medqa", "question", "train.jsonl"))
        texts = corpus.load_passages(self.d, {h["id"] for r in hits for h in r["hits"]})
        self.labels = [{"id": f"{r['id']}#{k}", "question_id": r["id"], "chunk_id": h["id"], "rank": k,
                        "label": "helpful" if texts[h["id"]].startswith("Aspirin") else "not_helpful"} for r in hits for k, h in enumerate(r["hits"], 1)]
        self.assertEqual({r["label"] for r in self.labels}, {"helpful", "not_helpful"})          # both kinds, or there is nothing to check
        self.folder = os.path.join(self.d, "processed", "filter", "llama-3.1-8b-instruct")
        discarded = [{**r, "id": r["id"] + "-discarded", "label": "discard"} for r in self.labels[:3]]       # in the file, but not to be scored
        write_jsonl(os.path.join(self.folder, "labels.jsonl"), self.labels + discarded)
        write_json(os.path.join(self.folder, "report.json"), {"questions": 4, "per_question": 3})
        write_jsonl(os.path.join(self.folder, "closed_book", "predictions.jsonl"),
                    [{"id": f"q{i}", "logprob_sum": -1.0 * (i + 1), "logprob_tokens": 4} for i in range(4)])

    def check(self, *args):
        with mock.patch.object(flt, "Filter", FakeFilter), mock.patch.dict(flt.RERANKERS, {"medcpt": FakeCrossEncoder}):
            flt.filter_check_main(["--model", "llama-3.1-8b-instruct", "--data", self.d, "--draws", "50", *args])
        with open(os.path.join(self.folder, "signals.json"), encoding="utf-8") as f:
            return json.load(f)

    def rows(self, record):
        return {r["feature"]: r for r in record["features"]}

    def test_every_signal_gets_an_auc_with_an_interval_and_a_filter_that_separates_the_labels_reads_above_0_5(self):
        FakeFilter.logs = []
        record = self.check("--bases", "google/flan-t5-base,google/flan-t5-large")
        self.assertEqual(len(FakeFilter.logs), 2)
        self.assertTrue(all(log is not None for log in FakeFilter.logs))                              # each zero-shot pass reports its progress
        rows = self.rows(record)
        self.assertEqual((record["pairs"], record["questions"], record["draws"], record["not_checked"]), (len(self.labels), 4, 50, {}))
        self.assertIn("not corrected", record["note"])                                                  # eight signals looked at: one may show by chance
        self.assertEqual(record["helpful"] + record["not_helpful"], len(self.labels))
        for name in ("search position (rank 1 = best)", "passage length in words", flt.CONTROL, "MedCPT cross-encoder score against the question",
                     "MedCPT search score (higher = closer to the question)", "closed-book perplexity of the reply (higher = the model is less sure)"):
            self.assertIn(name, rows)
            self.assertLessEqual(rows[name]["ci95"][0], rows[name]["auc"] + 1e-9)
            self.assertGreaterEqual(rows[name]["ci95"][1], rows[name]["auc"] - 1e-9)
        for base in ("google/flan-t5-base", "google/flan-t5-large"):                              # the fake says 0.9 for an Aspirin passage, 0.1 for others
            row = rows[f"zero-shot {base} (no training): P(yes)"]
            self.assertEqual((row["auc"], row["ci95"], row["reading"]), (1.0, [1.0, 1.0], "above 0.5"))
        self.assertEqual(FakeFilter.created, [("google/flan-t5-base", True), ("google/flan-t5-large", True)])         # no training, half the memory
        self.assertEqual(record["zero_shot_models"], ["google/flan-t5-base", "google/flan-t5-large"])

    def test_a_missing_closed_book_run_or_a_stale_search_is_reported_not_guessed(self):
        os.remove(os.path.join(self.folder, "closed_book", "predictions.jsonl"))
        write_questions(self.d, "medqa", [{**q, "question": f"Another train question {i}"} for i, q in enumerate(QUESTIONS)], "train")      # the search is now stale
        record = self.check("--bases", "")
        self.assertEqual(set(record["not_checked"]), {"closed-book perplexity", "MedCPT search score"})
        rows = self.rows(record)
        self.assertNotIn("MedCPT search score (higher = closer to the question)", rows)
        self.assertNotIn("closed-book perplexity of the reply (higher = the model is less sure)", rows)

