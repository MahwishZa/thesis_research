"""The RAG² filter (Sohn et al., NAACL 2025, Section 3.2): one file, four steps, four commands.

  filter-labels  python -m src.main filter-labels --model llama-3.1-8b-instruct --closed-only          (paid; then retrieve --split train, then again without it)
  filter-train   python -m src.main filter-train  --model llama-3.1-8b-instruct                        (free, on a GPU with 16 GB or more for Flan-T5-large)
  filter-apply   python -m src.main filter-apply  --filter llama-3.1-8b-instruct --method medcpt.baseline --model llama-3.1-8b-instruct   (free, on the GPU)
  filter-check   python -m src.main filter-check  --model llama-3.1-8b-instruct                         (free; is there any signal at all?)

Files (data/processed/filter/<name>/): closed_book/ and with_passage/ (saved replies of the labelling, git-ignored), labels.jsonl and report.json
(committed), weights/ (the trained weights, git-ignored), training.json, signals.json (filter-check) and crossval.json (committed).

THE MODEL. A Flan-T5 model that reads ONE passage with the question and says whether the passage helps answer it. Only passages it calls helpful
go into the prompt. Following the authors' repository (dmis-lab/RAG2, classifier README): the input is "Given the following evidence, determine
whether it helps answer the provided question. Evidence: <passage> Question: <question with its options>", the training target is one label
token, and at prediction time the first decoder step's logits of the two label tokens are softmaxed: P(helpful). Deviation: the authors add two
new tokens [HELPFUL] and [NOT_HELPFUL]; here the labels are Flan-T5's own words "yes" and "no", because two new vocabulary rows started from a
loss of about 450 in the first laptop smoke tests (2026-12-08). The decision: the authors take the larger of the two label tokens (argmax, i.e.
P(helpful) > 0.5; classifier README, Evaluation ✔), and so does filter-apply by default (a number between 0 and 1 can be given with --threshold; the cut-off
tuned on held-out train pairs that the first runs used is only recorded in training.json). Other deviations (reported): fewer labelled questions than the paper's pool, an early stop when the
held-out AUC stops improving (patience), and the words yes and no.

THE LABELS (paper Figure 2): for each training question the model answers closed-book and with ONE passage at a time (the top passages of the
paper's retrieval on the train questions: the question's own reasoning as the query, balanced search, re-ranking; the folder of the authors' sample
is called llama3_cot ◻). Closed-book right and right with the passage: helpful if the perplexity of its own reasoning fell by the top 25% of all
differences, else discarded; right then wrong: not helpful; wrong then right: helpful; wrong and wrong: not helpful if the perplexity fell by the
top 25%, else discarded. PPL = exp(-mean log-probability of the generated reasoning) ◻ (our reading of the paper's PPL(x) and PPL(x, d)). Without
log-probabilities (a host that returns none) the perplexity labels cannot be made and the command stops (see --route).

TRAINING reads the labels (discarded pairs are not used) and holds out a tenth of the labelled QUESTIONS (never of the pairs; train questions
only: no evaluation set is touched). APPLYING judges every (question, passage) pair of a saved search that can reach a prompt (for the pooled
medcpt.baseline search: the candidates some k selects) and writes the same search as <method>+filter; `baseline --method <method>+filter --k K`
then takes the hits at K and keeps the helpful ones, and a question left with none is asked without passages. The torch parts run only on the researcher's laptop; the rest is tested here with fakes."""
import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import time

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.evaluation.metrics import auc_rank
from src.models.model import MODELS, open_paid_client
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import (FILTERED, RERANKERS, is_filtered, load_hits, parse_method, reachable,
                                     search_folder)
from src.runner import (NO_RETRIEVAL_NAME, PASSAGES_NAME, config_sha256, format_question, no_retrieval_prompt, no_retrieval_sha256, passages_prompt,
                        passages_sha256, run, saved_answers)
from src.utils import file_sha256, get_logger, read_json, read_jsonl, repair_jsonl, text_sha256, time_left, write_json, write_jsonl


# ---- the model ----
HELPFUL_WORD, NOT_HELPFUL_WORD = "yes", "no"
INSTRUCTION = "Given the following evidence, determine whether it helps answer the provided question."
DEFAULT_BASE = "google/flan-t5-base"
PAPER_BASE = "google/flan-t5-large"
MAX_TOKENS = 512
WEIGHTS = "model.safetensors"
CLOSED, WITH_PASSAGE = "closed_book", "with_passage"       # in a filter's folder: the replies without passages, and with one passage each (git-ignored)
CROSSVAL, SIGNALS, WEIGHTS_DIR = "crossval", "signals", "weights"      # the held-out folds (crossval.json is their summary), filter-check's record (signals.json), the trained weights (git-ignored)


def filter_folder(data, name):
    """Where one filter's labels, weights and training record live: data/processed/filter/<name>."""
    return os.path.join(data, "processed", "filter", name)


def filter_input(question, passage):
    """The filter's input text for one question (with its options) and one passage."""
    return f"{INSTRUCTION}\n\nEvidence: {passage}\n\nQuestion: {format_question(question)}"


def held_out(question_id, share=0.1):
    """True for about `share` of the questions, decided by the question's id alone (the same questions every time, whatever else changes)."""
    return int(hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000 < share


def pair_example(row, by_id, texts):
    """(input text, 1 for helpful / 0 for not helpful, question id) of one label row."""
    return filter_input(by_id[row["question_id"]], texts[row["chunk_id"]]), 1 if row["label"] == "helpful" else 0, row["question_id"]


def training_examples(labels, questions, texts):
    """([train], [held-out]) lists of (input text, 1 for helpful / 0 for not helpful, question id) from the label rows; discarded pairs are left out."""
    by_id = {q["id"]: q for q in questions}
    train, held = [], []
    for row in labels:
        if row["label"] in ("helpful", "not_helpful"):
            (held if held_out(row["question_id"]) else train).append(pair_example(row, by_id, texts))
    return train, held


def quality(probabilities, targets, threshold=0.5):
    """Accuracy, recall and the area under the ROC curve (rank form, ties half) of P(helpful) against the 0/1 targets. recall_helpful is the share
    of the helpful passages that are kept, recall_not_helpful the share of the not-helpful passages that are dropped, and `recall` is the average of
    the two (a filter that says "helpful" to everything has recall_helpful 1, recall_not_helpful 0 and recall 0.5)."""
    predicted = [1 if p > threshold else 0 for p in probabilities]
    positives = [p for p, t in zip(probabilities, targets, strict=True) if t == 1]
    negatives = [p for p, t in zip(probabilities, targets, strict=True) if t == 0]
    tpr = sum(1 for p in positives if p > threshold) / len(positives) if positives else None
    tnr = sum(1 for p in negatives if p <= threshold) / len(negatives) if negatives else None
    auc = auc_rank(probabilities, targets)
    return {"examples": len(targets), "accuracy": round(sum(1 for a, b in zip(predicted, targets, strict=True) if a == b) / len(targets), 4) if targets else None,
            "recall_helpful": None if tpr is None else round(tpr, 4), "recall_not_helpful": None if tnr is None else round(tnr, 4),
            "recall": round((tpr + tnr) / 2, 4) if tpr is not None and tnr is not None else None,
            "auc": None if auc is None else round(auc, 4), "predicted_helpful": sum(predicted)}


def choose_threshold(probabilities, targets):
    """(threshold, recall) of the cut-off, chosen among the values the filter produced, with the best recall on these
    examples (the earliest, i.e. the lowest, on a tie); (None, None) when the examples hold only one kind. A passage is helpful when P(helpful) is
    ABOVE the cut-off. A fixed cut-off of 0.5 gives a recall of exactly 0.5 to a filter that has learned only the share of helpful
    pairs, whatever its ranking is worth; the cut-off must be chosen on held-out train examples, never on an evaluation set."""
    positives = sum(targets)
    if not 0 < positives < len(targets):
        return None, None
    best = (None, -1.0)
    for cut in sorted(set(probabilities)):
        score = quality(probabilities, targets, cut)["recall"]
        if score > best[1]:
            best = (cut, score)
    return best


def helpful_probability(logit_helpful, logit_not):
    """Softmax of the two label-token logits: P(helpful)."""
    top = max(logit_helpful, logit_not)
    a, b = math.exp(logit_helpful - top), math.exp(logit_not - top)
    return a / (a + b)


class Filter:
    """A Flan-T5 filter: Filter.new(base) to train, Filter.load(folder) to use; train(...), probabilities(inputs), save(folder)."""

    def __init__(self, tokenizer, model, device):
        self.tokenizer, self.model, self.device = tokenizer, model, device
        self.ids = []
        for word in (HELPFUL_WORD, NOT_HELPFUL_WORD):
            pieces = tokenizer(word, add_special_tokens=False)["input_ids"]
            if len(pieces) != 1:
                raise SystemExit(f"the label word {word!r} is {len(pieces)} tokens for this tokenizer; it must be exactly one")
            self.ids.append(pieces[0])

    @classmethod
    def new(cls, base=DEFAULT_BASE, device=None, seed=0, bfloat16=False):
        """The pre-trained model `base`; bfloat16=True halves its memory (for using it without training: the zero-shot check)."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForSeq2SeqLM.from_pretrained(base)
        if bfloat16:
            model = model.to(torch.bfloat16)
        torch.manual_seed(seed)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(tokenizer, model.to(device), device)

    @classmethod
    def load(cls, folder, device=None):
        """The trained filter in `folder`."""
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSeq2SeqLM.from_pretrained(folder).eval()
        return cls(AutoTokenizer.from_pretrained(folder), model.to(device), device)

    def save(self, folder):
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)

    def probabilities(self, inputs, batch_size=16, log=None):
        """P(helpful) for each input text, in the order given; with `log`, a progress line about every 100 batches (a long pass is otherwise silent)."""
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for number, start in enumerate(range(0, len(inputs), batch_size), 1):
                if log and number % 100 == 0:
                    log.info(f"{start:,} of {len(inputs):,} pairs judged")
                batch = self.tokenizer(inputs[start:start + batch_size], truncation=True, padding=True, max_length=MAX_TOKENS,
                                       return_tensors="pt").to(self.device)
                first = torch.full((batch["input_ids"].shape[0], 1), self.model.config.decoder_start_token_id, device=self.device)
                logits = self.model(**batch, decoder_input_ids=first).logits[:, 0, :].float()
                out += [helpful_probability(float(row[self.ids[0]]), float(row[self.ids[1]])) for row in logits.cpu()]
        return out

    def train(self, train, held, epochs, lr, micro_batch, accumulate, optimizer, seed, log, on_epoch=None, start_epoch=1, resume=None,
              checkpoint=None):
        """Trains on the (text, target, id) examples; after each epoch measures the held-out examples and calls on_epoch(epoch, metrics); training
        stops early when on_epoch returns True. Returns the list of per-epoch metrics of this session. Weights stay in float32; the forward pass runs
        in bfloat16 on a GPU that supports it (an Ampere card or newer; a T4 does not, and then runs in float32); activations are recomputed (gradient
        checkpointing): a base-size model then fits 4 GB with Adafactor ◻, Flan-T5-large with AdamW needs about 16 GB ◻ (not measured here).
        After each epoch (and its on_epoch) `checkpoint(epoch, save)` is called, where save(path) writes the optimizer and the random-number states
        to one file; a training that stopped goes on with start_epoch (the next epoch) and resume (that file), from where it was."""
        import random
        import time
        import torch
        random.seed(seed)
        torch.manual_seed(seed)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.Adafactor(params, lr=lr) if optimizer == "adafactor" else torch.optim.AdamW(params, lr=lr)
        if resume:                                    # the optimizer and the random-number streams as they were after the last finished epoch
            saved = torch.load(resume, map_location="cpu")
            opt.load_state_dict(saved["optimizer"])
            random.setstate(saved["python_random"])
            torch.set_rng_state(saved["torch_random"])
            if saved.get("cuda_random") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(saved["cuda_random"])

        def save(path):
            torch.save({"optimizer": opt.state_dict(), "python_random": random.getstate(), "torch_random": torch.get_rng_state(),
                        "cuda_random": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)
        getattr(self.model, "activation_checkpointing_enable", self.model.gradient_checkpointing_enable)()
        half = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        log.info(f"forward pass in {'bfloat16' if half else 'float32'} on {self.device}")
        history = []
        for epoch in range(start_epoch, epochs + 1):
            step = 0                      # micro-batches since the last update: restarts with each epoch
            self.model.train()
            started = time.perf_counter()
            order = list(range(len(train)))
            random.shuffle(order)
            total, count = 0.0, 0
            for first in range(0, len(order), micro_batch):
                chunk = [train[i] for i in order[first:first + micro_batch]]
                batch = self.tokenizer([c[0] for c in chunk], truncation=True, padding=True, max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
                targets = torch.tensor([[self.ids[0] if c[1] else self.ids[1], self.tokenizer.eos_token_id] for c in chunk], device=self.device)
                with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16, enabled=half):
                    out = self.model(**batch, labels=targets)
                    loss = out.loss
                if step == 0 and epoch == 1:       # where does the loss come from? the per-token loss and the label logits of the first batch
                    logits = out.logits.float().detach()
                    per_token = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none")
                    log.info(f"first batch: loss {float(loss.detach()):.2f}; per target token {[round(float(x), 2) for x in per_token]}; "
                             f"largest logit {float(logits[:, 0].max()):.1f}; label logits {[round(float(logits[0, 0, i]), 1) for i in self.ids]}; "
                             f"vocabulary {logits.shape[-1]}, ids {self.ids}")
                (loss / accumulate).backward()
                total, count, step = total + float(loss.detach()), count + 1, step + 1
                if step % accumulate == 0:
                    opt.step()
                    opt.zero_grad()
            opt.step()
            opt.zero_grad()
            seconds = time.perf_counter() - started
            metrics = {"epoch": epoch, "train_loss": round(total / max(1, count), 4), "seconds": round(seconds, 1),
                       "pairs_per_second": round(len(train) / max(seconds, 1e-9), 2),
                       "held_out": quality(self.probabilities([h[0] for h in held]), [h[1] for h in held]) if held else None}
            log.info(f"epoch {epoch}/{epochs}: train loss {metrics['train_loss']}, {metrics['seconds']} s ({metrics['pairs_per_second']} pairs per second), "
                     f"held-out {metrics['held_out']}")
            history.append(metrics)
            stop = bool(on_epoch and on_epoch(epoch, metrics))
            if checkpoint:
                checkpoint(epoch, save)
            if stop:
                log.info(f"stopped after epoch {epoch}: the held-out AUC has not improved for the allowed epochs")
                break
        return history


# ---- the labels ----
TOP_SHARE = 0.25


def perplexity(record):
    """exp(-mean log-probability) of the generated reply, or None when the host returned no log-probabilities."""
    tokens = record.get("logprob_tokens")
    return math.exp(-record["logprob_sum"] / tokens) if tokens else None


def threshold(differences, share=TOP_SHARE):
    """tau: the value such that "difference >= tau" selects the top `share` of the differences (at least one); None for no differences."""
    ordered = sorted(differences, reverse=True)
    return ordered[max(1, math.ceil(share * len(ordered))) - 1] if ordered else None


def label_pair(closed_right, pair_right, difference, tau):
    """The label of one pair by the paper's decision tree (Figure 2): "helpful", "not_helpful" or "discard"."""
    lower = difference is not None and tau is not None and difference >= tau
    if closed_right:
        return "not_helpful" if not pair_right else "helpful" if lower else "discard"
    return "helpful" if pair_right else "not_helpful" if lower else "discard"


def make_labels(questions, closed, pairs, share=TOP_SHARE):
    """(labels, report) from the closed-book records {question id: record} and the pair records {pair id: record}, each pair record naming its
    question_id, chunk_id and rank. A pair without both answers is left out."""
    answer = {q["id"]: q["answer"] for q in questions}
    rows = []
    for pair_id, p in sorted(pairs.items()):
        c = closed.get(p["question_id"])
        if c is None:
            continue
        ppl_closed, ppl_pair = perplexity(c), perplexity(p)
        difference = None if ppl_closed is None or ppl_pair is None else ppl_closed - ppl_pair
        rows.append({"id": pair_id, "question_id": p["question_id"], "chunk_id": p["chunk_id"], "rank": p["rank"],
                     "closed_right": c.get("pred") == answer[p["question_id"]], "pair_right": p.get("pred") == answer[p["question_id"]],
                     "delta_ppl": None if difference is None else round(difference, 6)})
    tau = threshold([r["delta_ppl"] for r in rows if r["delta_ppl"] is not None], share)
    for r in rows:
        r["label"] = label_pair(r["closed_right"], r["pair_right"], r["delta_ppl"], tau)
    counts = {label: sum(1 for r in rows if r["label"] == label) for label in ("helpful", "not_helpful", "discard")}
    report = {"pairs": len(rows), "labels": counts, "tau": tau, "top_share": share,
              "pairs_with_perplexity": sum(1 for r in rows if r["delta_ppl"] is not None),
              "closed_book_accuracy": round(sum(1 for q in {r["question_id"] for r in rows} if closed[q].get("pred") == answer[q])
                                            / max(1, len({r["question_id"] for r in rows})), 4),
              "with_passage_accuracy": round(sum(r["pair_right"] for r in rows) / max(1, len(rows)), 4)}
    return rows, report


def pair_questions(questions, hits, per_question):
    """One pseudo-question per (question, passage): the question itself with the id "<id>#<rank>" and the passage's id."""
    return [{**q, "id": f"{q['id']}#{rank}", "question_id": q["id"], "chunk_id": chunk, "rank": rank}
            for q in questions for rank, chunk in enumerate(hits[q["id"]][:per_question], 1)]


def filter_labels_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-labels", description="Labels for the RAG² filter: train questions answered "
                                 "closed-book and with one passage at a time, labelled by the paper's perplexity rule (paid: needs --allow-paid).")
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--questions", type=int, default=2000, help="the first N train questions (default 2000)")
    ap.add_argument("--method", default="medcpt.baseline", help="the saved train search whose passages are labelled (default medcpt.baseline: RAG²'s "
                    "retrieval, the same one the filter will judge; the labels of 2026-12-09 and 2026-12-13 came from train searches re-ranked against "
                    "the question, before 2026-12-15; medcpt is the plain question search of the first labelling)")
    ap.add_argument("--folder", help="write to data/processed/filter/<FOLDER> instead of one named after the model (train, apply and check then take "
                    "that name); copy <old folder>/closed_book here to keep the closed-book replies already paid for")
    ap.add_argument("--closed-only", action="store_true", help="only the closed-book replies of the questions: they are the reasoning that makes the "
                    "search (retrieve --split train --method medcpt.baseline --rationales <folder>/closed_book/predictions.jsonl); then run again without this")
    ap.add_argument("--per-question", type=int, default=3, help="passages per question, each alone (default 3)")
    ap.add_argument("--workers", type=int, default=1, help="calls at the same time (default 1)")
    ap.add_argument("--route", help="the host tag to use instead of the model's pinned host, e.g. coreweave/bf16, which returns log-probabilities "
                    "(see models --endpoints); recorded in the settings; a deviation to report")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the number of calls, the size of the prompts and the first two prompts; no call")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")
    a = ap.parse_args(argv)
    if a.questions < 1 or a.per_question < 1 or a.workers < 1:
        raise SystemExit("--questions, --per-question and --workers must be at least 1")
    log = get_logger("filter-labels")
    if a.method.endswith(FILTERED):
        raise SystemExit(f"{a.method}: label the passages of an unfiltered search that was saved by retrieve (the filter does not exist yet)")
    parse_method(a.method)
    questions = load_questions(a.data, "medqa", "train")[:a.questions]
    folder = filter_folder(a.data, a.folder or a.model)
    qpath = question_file(a.data, "medqa", "train")
    base = {"dataset": "medqa", "split": "train", "questions": qpath.replace("\\", "/"), "questions_sha256": text_sha256(qpath), "model": a.model,
            "model_settings": {**MODELS[a.model], "route": [a.route]} if a.route else MODELS[a.model], "logprobs": True}
    closed_settings = {**base, "system": "filter_labels_closed", "prompt": NO_RETRIEVAL_NAME, "prompt_sha256": no_retrieval_sha256()}
    registry = os.path.join(a.results, "experiments.jsonl")
    if a.closed_only:
        words = sum(len(no_retrieval_prompt(q).split()) for q in questions)
        log.info(f"{len(questions)} closed-book calls with {a.model}; the prompts hold {words:,} words (about {words * 1.4:,.0f} tokens in ◻); "
                 f"config {config_sha256(closed_settings)[:12]}")
        if a.dry_run:
            saved, problem = saved_answers(os.path.join(folder, CLOSED), questions, closed_settings)
            log.info(problem or f"{saved} of the {len(questions)} questions already have a saved reply in {folder}/closed_book: {len(questions) - saved} new calls")
            log.info(f"--- {questions[0]['id']}\n{no_retrieval_prompt(questions[0])}")
            return 0
        client = open_paid_client(a.model, a.allow_paid, a.env_file, log, logprobs=True, route=a.route)
        run(questions, client.ask, os.path.join(folder, CLOSED), closed_settings, workers=a.workers, log=log, registry=registry, make_prompt=no_retrieval_prompt)
        log.info(f"closed-book replies saved in {folder}/closed_book. Next: python -m src.main retrieve --method {a.method} --split train --k 10 "
                 f"--limit {len(questions)} --rationales {folder}/closed_book/predictions.jsonl   (free, on the GPU), then this command again without --closed-only")
        return 0
    hits, retrieval = load_hits(a.data, "medqa", a.method, "train", a.per_question, limit=len(questions), model=a.model)
    texts = load_passages(a.data, {c for q in questions for c in hits[q["id"]][:a.per_question]})
    pairs = pair_questions(questions, hits, a.per_question)

    def pair_prompt(q):
        return passages_prompt(q, [texts[q["chunk_id"]]])

    # the search file's hash is left out so that a later run with more questions goes on with the replies already saved (each pair names its passage)
    pair_settings = {**base, "system": "filter_labels_pairs", "prompt": PASSAGES_NAME, "prompt_sha256": passages_sha256(),
                     "retrieval": {k: v for k, v in retrieval.items() if k != "hits_sha256"}, "per_question": a.per_question}
    words = sum(len(no_retrieval_prompt(q).split()) for q in questions) + sum(len(pair_prompt(q).split()) for q in pairs)
    log.info(f"{len(questions)} closed-book calls and {len(pairs)} one-passage calls with {a.model}; the prompts hold {words:,} words in all "
             f"(about {words * 1.4:,.0f} tokens in ◻); config {config_sha256(closed_settings)[:12]} / {config_sha256(pair_settings)[:12]}")
    if a.dry_run:
        for name, items, settings in ((CLOSED, questions, closed_settings), (WITH_PASSAGE, pairs, pair_settings)):
            saved, problem = saved_answers(os.path.join(folder, name), items, settings)
            log.info(problem or f"{name}: {saved} of {len(items)} calls already have a saved reply: {len(items) - saved} new calls")
        for q in questions[:1]:
            log.info(f"--- {q['id']}\n{no_retrieval_prompt(q)}")
        for q in pairs[:1]:
            log.info(f"--- {q['id']}\n{pair_prompt(q)}")
        return 0
    client = open_paid_client(a.model, a.allow_paid, a.env_file, log, logprobs=True, route=a.route)
    run(questions, client.ask, os.path.join(folder, CLOSED), closed_settings, workers=a.workers, log=log, registry=registry, make_prompt=no_retrieval_prompt)
    run(pairs, client.ask, os.path.join(folder, WITH_PASSAGE), pair_settings, workers=a.workers, log=log, registry=registry, make_prompt=pair_prompt,
        extra=lambda q: {"question_id": q["question_id"], "chunk_id": q["chunk_id"], "rank": q["rank"]})
    closed = {r["id"]: r for r in read_jsonl(os.path.join(folder, CLOSED, "predictions.jsonl"))}
    pair_records = {r["id"]: r for r in read_jsonl(os.path.join(folder, WITH_PASSAGE, "predictions.jsonl"))}
    rows, report = make_labels(questions, closed, pair_records)
    with_ppl = report["pairs_with_perplexity"]
    if with_ppl < 0.99 * len(rows):
        raise SystemExit(f"the host returned log-probabilities for {with_ppl} of {len(rows)} pairs, so the perplexity labels cannot be made: use another host (--route)")
    write_jsonl(os.path.join(folder, "labels.jsonl"), rows)
    write_json(os.path.join(folder, "report.json"), {"model": a.model, "method": a.method, "questions": len(questions), "per_question": a.per_question,
                                                      "closed_settings": closed_settings,
                                                      "pair_settings": pair_settings, **report})
    log.info(f"labels: {report['labels']} of {report['pairs']} pairs, tau {report['tau']}, closed-book accuracy {report['closed_book_accuracy']:.1%}, "
             f"with one passage {report['with_passage_accuracy']:.1%} -> {folder}")
    return 0


# ---- training ----
def fold_of(question_id, folds):
    """The fold (0 to folds - 1) of a question, decided by its id alone: the pairs of one question are never split between training and testing."""
    return int(hashlib.sha256(f"fold:{question_id}".encode()).hexdigest()[:8], 16) % folds


def free_gpu():
    """Lets go of the GPU memory of a model that is no longer used (the next fold loads a new one)."""
    import gc
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cross_validate(a, log, folder, labels, questions, texts):
    """K-fold cross-validation BY QUESTION of the fine-tuning: each fold trains a fresh model on the other folds' pairs and scores its own pairs, so
    every labelled pair gets one out-of-fold probability from a model that never saw its question; the epoch count is fixed beforehand (nothing is
    chosen on the scored fold). A finished fold is saved at once and skipped when the command is run again, so a night that is cut short loses at
    most one fold. Writes <folder>/crossval.json (crossval_check.json with --limit-examples)."""
    by_id = {q["id"]: q for q in questions}
    usable = [r for r in labels if r["label"] in ("helpful", "not_helpful")]
    if a.limit_examples:
        usable = usable[:a.limit_examples]
    examples = [pair_example(r, by_id, texts) for r in usable]
    targets, groups = [e[1] for e in examples], [e[2] for e in examples]
    if len(set(targets)) < 2:
        raise SystemExit("the labels hold one kind only: there is nothing to train")
    tag = CROSSVAL + ("_check" if a.limit_examples else "")
    settings = {"base": a.base, "folds": a.folds, "epochs": a.epochs, "lr": a.lr, "optimizer": a.optimizer, "micro_batch": a.micro_batch,
                "accumulate": a.accumulate, "seed": a.seed, "pairs": len(examples), "labels_sha256": file_sha256(os.path.join(folder, "labels.jsonl"))}
    log.info(f"{a.folds}-fold cross-validation by question on {len(examples)} labelled pairs ({sum(targets)} helpful) of {len(set(groups))} questions: "
             f"{a.base}, {a.epochs} epochs per fold, {a.optimizer} lr {a.lr}, batch {a.micro_batch} x {a.accumulate}; a finished fold is kept, run again to continue")
    probabilities, results = [0.0] * len(examples), []
    for fold in range(a.folds):
        path = os.path.join(folder, tag, f"fold{fold}.json")
        held_at = [i for i, g in enumerate(groups) if fold_of(g, a.folds) == fold]
        if os.path.isfile(path):
            record = read_json(path)
            if record["settings"] != settings:
                raise SystemExit(f"{path} was made with other settings (or other labels): delete the folder {os.path.dirname(path)} to start again")
            log.info(f"fold {fold + 1}/{a.folds}: already done ({len(held_at)} pairs), kept")
        else:
            held_set = set(held_at)
            train = [e for i, e in enumerate(examples) if i not in held_set]
            held = [examples[i] for i in held_at]
            if not held or len({e[1] for e in train}) < 2:
                raise SystemExit(f"fold {fold + 1}: {len(held)} pairs to score and {len(train)} to train on ({len({e[1] for e in train})} label kind(s) among them): "
                                 f"too few questions ({len(set(groups))}) for {a.folds} folds, so a fold is empty or its training pairs have one label kind only; "
                                 f"use fewer folds or more pairs")
            log.info(f"fold {fold + 1}/{a.folds}: training on {len(train)} pairs, scoring {len(held)}")
            curve, started = [], time.perf_counter()
            flt = Filter.new(a.base, seed=a.seed + fold)
            flt.train(train, held, a.epochs, a.lr, a.micro_batch, a.accumulate, a.optimizer, a.seed + fold, log, on_epoch=lambda _epoch, m, curve=curve: curve.append(m))
            record = {"fold": fold, "settings": settings, "pairs": [usable[i]["id"] for i in held_at],
                      "probabilities": [round(p, 6) for p in flt.probabilities([e[0] for e in held])], "per_epoch_held_out": curve,
                      "seconds": round(time.perf_counter() - started, 1)}
            write_json(path, record)
            del flt
            free_gpu()
        for i, p in zip(held_at, record["probabilities"], strict=True):
            probabilities[i] = p
        results.append({"fold": fold, "pairs": len(held_at), "auc": auc_rank(record["probabilities"], [targets[i] for i in held_at]),
                        "seconds": record["seconds"],
                        "auc_per_epoch": [(m.get("held_out") or {}).get("auc") for m in record["per_epoch_held_out"]]})
    row = signal_row(f"fine-tuned {a.base}, {a.folds}-fold out-of-fold", probabilities, targets, groups, 1000, a.seed)
    fold_aucs = [r["auc"] for r in results if r["auc"] is not None]
    mean_auc = sum(fold_aucs) / len(fold_aucs) if fold_aucs else None
    reference = []
    if os.path.isfile(os.path.join(folder, f"{SIGNALS}.json")):                  # the untrained models of filter-check, on the same pairs
        reference = [r for r in read_json(os.path.join(folder, f"{SIGNALS}.json"))["features"] if r["feature"].startswith("zero-shot")]
    write_json(os.path.join(folder, f"{tag}.json"), {"settings": settings, "folds": results, "out_of_fold": row, "mean_of_fold_aucs": mean_auc,
                                                     "untrained_reference_from_check_json": reference,
                                                     "note": "AUC of P(helpful) against the labels; every pair scored by a model that never saw its question; "
                                                             "the epoch count was fixed beforehand; the interval draws questions again (as in filter-check)"})
    log.info(f"out-of-fold AUC {row['auc']:.3f} [{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}] ({row['reading']}); mean of the {len(fold_aucs)} fold AUCs "
             f"{mean_auc if mean_auc is None else round(mean_auc, 3)}; AUC by fold {[None if r['auc'] is None else round(r['auc'], 3) for r in results]}")
    for r in reference:
        log.info(f"  untrained, same pairs: {r['feature']}  AUC {r['auc']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]")
    return 0


LAST = "weights_last"            # the newest finished epoch of a training under way: weights, optimizer, progress (git-ignored; removed at the end)
EPOCH_FOLDER = re.compile(r"epoch(\d+)(\.new)?")


def resume_state(last, fingerprint):
    """(folder, state) of the newest whole epoch that a training which stopped saved in `last` (one folder per epoch, epoch<N>, whole when its
    state.json is there: it is written last), or (None, None). A folder cut off while it was written is removed. A state made with other
    settings or labels stops the command: it is never mixed in or deleted silently."""
    if not os.path.isdir(last):
        return None, None
    whole = []
    for name in os.listdir(last):
        found, path = EPOCH_FOLDER.fullmatch(name), os.path.join(last, name)
        if found and os.path.isfile(os.path.join(path, "state.json")):
            whole.append((int(found.group(1)), path))
        else:
            shutil.rmtree(path, ignore_errors=True)
    if not whole:
        return None, None
    path = max(whole)[1]
    state = read_json(os.path.join(path, "state.json"))
    if state.get("fingerprint") != fingerprint:
        raise SystemExit(f"{last} holds a stopped training with other settings or labels: run the same command as before to finish it, "
                         f"or delete the folder {last} to start again")
    return path, state


def save_state(last, flt, save_optimizer, state):
    """Writes the weights, the optimizer (save_optimizer(path)) and `state` (state.json last) into a new folder for this epoch, then removes the
    older epochs; a folder that cannot be removed yet (Windows keeps a file open while it is in use) is removed at the end of the training."""
    path = os.path.join(last, f"epoch{state['epoch']}")
    new = path + ".new"
    shutil.rmtree(new, ignore_errors=True)
    flt.save(new)
    save_optimizer(os.path.join(new, "optimizer.pt"))
    write_json(os.path.join(new, "state.json"), state)
    shutil.rmtree(path, ignore_errors=True)
    os.replace(new, path)
    for name in os.listdir(last):
        if name != os.path.basename(path):
            shutil.rmtree(os.path.join(last, name), ignore_errors=True)


def filter_train_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-train", description="Trains the RAG² filter (Flan-T5) on the labels of filter-labels.")
    ap.add_argument("--model", required=True, help="the answering model whose labels to train on (the folder data/processed/filter/<model>)")
    ap.add_argument("--base", default=PAPER_BASE, help=f"the Flan-T5 model to start from (default {PAPER_BASE}, the paper's; it needs a GPU with about "
                    f"16 GB ◻; on a 4 GB laptop GPU only {DEFAULT_BASE} fits, a deviation)")
    ap.add_argument("--epochs", type=int, default=40, help="at most this many passes over the training pairs (the paper: 40)")
    ap.add_argument("--patience", type=int, default=5, help="stop when the held-out AUC has not improved for this many epochs (0: never; the paper "
                    "trains a fixed 40 epochs: a reported deviation that saves rented-GPU hours)")
    ap.add_argument("--lr", type=float, default=3e-5, help="learning rate (the paper: 3e-5)")
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw", help="adamw (the usual); adafactor needs far less GPU memory")
    ap.add_argument("--micro-batch", type=int, default=2, help="pairs per forward pass (lower it if the GPU runs out of memory)")
    ap.add_argument("--accumulate", type=int, default=8, help="micro-batches per update (batch size = micro-batch x accumulate; the paper: 16)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-examples", type=int, help="train on no more than this many pairs (a quick check that it runs; the result is not kept)")
    ap.add_argument("--folds", type=int, help="instead of one training: K-fold cross-validation by question (about 5), one fresh model per fold, "
                    "reported as one out-of-fold AUC with a 95%% interval to compare with filter-check; saves each finished fold, so it can run overnight "
                    "and be continued; writes crossval.json and no weights")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if min(a.epochs, a.micro_batch, a.accumulate) < 1 or (a.limit_examples is not None and a.limit_examples < 2) or (a.folds is not None and a.folds < 2):
        raise SystemExit("--epochs, --micro-batch and --accumulate must be at least 1, --limit-examples at least 2, --folds at least 2")
    if a.patience < 0:
        raise SystemExit("--patience cannot be negative")
    log = get_logger("filter-train")
    folder = filter_folder(a.data, a.model)
    labels_path = os.path.join(folder, "labels.jsonl")
    if not os.path.isfile(labels_path):
        raise SystemExit(f"{labels_path} is not there: run python -m src.main filter-labels --model {a.model} first")
    labels = read_jsonl(labels_path)
    questions = load_questions(a.data, "medqa", "train")
    texts = load_passages(a.data, {r["chunk_id"] for r in labels if r["label"] != "discard"})
    if a.folds:
        return cross_validate(a, log, folder, labels, questions, texts)
    train, held = training_examples(labels, questions, texts)
    if a.limit_examples:
        train, held = train[:a.limit_examples], held[:max(2, a.limit_examples // 5)]
    if not train or len({t for _, t, _ in train}) < 2:
        raise SystemExit(f"{len(train)} usable training pairs with {len({t for _, t, _ in train})} label kinds: the filter needs helpful and not helpful pairs")
    log.info(f"{len(train)} training pairs ({sum(t for _, t, _ in train)} helpful), {len(held)} held-out pairs ({sum(t for _, t, _ in held)} helpful); "
             f"{a.base}, {a.epochs} epochs, {a.optimizer} lr {a.lr}, batch {a.micro_batch} x {a.accumulate}")
    model_dir = os.path.join(folder, WEIGHTS_DIR if not a.limit_examples else WEIGHTS_DIR + "_check")
    best = {"score": None, "epoch": None, "probabilities": None}
    held_texts, held_targets, held_groups = [h[0] for h in held], [h[1] for h in held], [h[2] for h in held]
    record_path = os.path.join(folder, "training.json" if not a.limit_examples else "training_check.json")
    seen = []
    last = os.path.join(folder, LAST)
    fingerprint = {"base": a.base, "lr": a.lr, "optimizer": a.optimizer, "micro_batch": a.micro_batch, "accumulate": a.accumulate, "seed": a.seed,
                   "labels_sha256": file_sha256(labels_path), "train_pairs": len(train), "held_out_pairs": len(held)}
    saved, state = (None, None) if a.limit_examples else resume_state(last, fingerprint)     # a quick check is never resumed and leaves no state
    if state and os.path.isfile(os.path.join(model_dir, WEIGHTS)):
        flt = Filter.load(saved)
        best.update(state["best"])
        seen.extend(state["history"])
        log.info(f"going on after epoch {state['epoch']} of a training that stopped (kept so far: epoch {best['epoch']}, held-out score "
                 f"{best['score']}); the epochs already done are not repeated")
    else:
        if state:
            log.warning(f"{last} holds a stopped training, but the kept model in {model_dir} is gone: the training starts again")
        state = None
        flt = Filter.new(a.base, seed=a.seed)

    def write_record(history, complete):
        """training.json, rewritten after every epoch (complete false) and at the end (true), so that a stopped run still leaves the kept epoch,
        its cut-off and the history so far, and `filter-apply` can use them."""
        threshold, at_threshold = choose_threshold(best["probabilities"], held_targets) if best["probabilities"] else (None, None)
        interval = None
        if best["probabilities"] and len(set(held_targets)) == 2:                 # how far the kept held-out AUC can be trusted: whole questions drawn again
            interval = [round(x, 4) for x in bootstrap_auc(best["probabilities"], held_targets, held_groups)]
        write_json(record_path, {
            "model": a.model, "base": a.base, "epochs": a.epochs, "patience": a.patience, "epochs_done": len(history), "complete": complete,
            "stopped_early": complete and len(history) < a.epochs, "lr": a.lr, "optimizer": a.optimizer,
            "batch": a.micro_batch * a.accumulate, "seed": a.seed, "train_pairs": len(train), "held_out_pairs": len(held),
            "helpful_in_train": sum(t for _, t, _ in train), "labels_sha256": file_sha256(labels_path), "history": history,
            "kept_epoch": best["epoch"], "kept_held_out_score": best["score"], "kept_held_out_auc_ci95": interval,
            "threshold": threshold if threshold is not None else 0.5, "held_out_recall_at_threshold": at_threshold,
            "weights_sha256": file_sha256(os.path.join(model_dir, WEIGHTS)),
            "note": "the epoch with the best held-out AUC is kept (recall if there is no AUC); the cut-off is the one with the best held-out "
                    "recall (0.5 when the held-out pairs hold one kind only); the held-out pairs are train questions never trained on"})
        return threshold, at_threshold

    def keep_best(epoch, metrics):
        held_out = metrics["held_out"] or {}
        score = held_out.get("auc") if held_out.get("auc") is not None else held_out.get("recall")      # how well it ranks, not one cut-off
        if score is None or best["score"] is None or score > best["score"]:
            best.update(score=score, epoch=epoch, probabilities=flt.probabilities(held_texts) if held_texts else None)
            flt.save(model_dir)
        seen.append(metrics)
        write_record(seen, False)
        return bool(a.patience) and best["epoch"] is not None and epoch - best["epoch"] >= a.patience

    def save_last(epoch, save_optimizer):
        save_state(last, flt, save_optimizer, {"fingerprint": fingerprint, "epoch": epoch, "history": seen, "best": best})

    flt.train(train, held, a.epochs, a.lr, a.micro_batch, a.accumulate, a.optimizer, a.seed, log, on_epoch=keep_best,
              start_epoch=state["epoch"] + 1 if state else 1, resume=os.path.join(saved, "optimizer.pt") if state else None,
              checkpoint=None if a.limit_examples else save_last)
    threshold, at_threshold = write_record(seen, True)
    shutil.rmtree(last, ignore_errors=True)                          # the training is finished: its last state is not needed any more
    log.info(f"kept epoch {best['epoch']} (held-out score {best['score']}), cut-off {threshold if threshold is not None else 0.5} "
             f"(held-out recall {at_threshold}) -> {model_dir}")
    return 0


# ---- checking whether any signal for "helpful" exists (before more labels or training are paid for) ----
def bootstrap_auc(scores, targets, groups, draws=1000, seed=0):
    """(low, high): the 95% interval of the AUC when whole GROUPS (the three pairs of one question) are drawn again with replacement `draws`
    times (the percentile bootstrap, Efron 1979); the same seed gives the same interval."""
    members = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    ids, rng, values = list(members), random.Random(seed), []
    for _ in range(draws):
        picked = [i for g in (rng.choice(ids) for _ in ids) for i in members[g]]
        value = auc_rank([scores[i] for i in picked], [targets[i] for i in picked])
        if value is not None:
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[min(len(values) - 1, int(0.975 * len(values)))]


def signal_row(feature, scores, targets, groups, draws, seed):
    """One line of the check: the AUC of `feature` as a score for "helpful", its 95% interval and what that says."""
    low, high = bootstrap_auc(scores, targets, groups, draws, seed)
    return {"feature": feature, "auc": round(auc_rank(scores, targets), 4), "ci95": [round(low, 4), round(high, 4)],
            "reading": "above 0.5" if low > 0.5 else "below 0.5" if high < 0.5 else "interval includes 0.5: no signal shown"}


CONTROL = "random numbers (a control: its interval should include 0.5)"


def file_features(data, folder, report, rows, texts, seed):
    """({feature: one score per row}, {feature: why it is missing}) from the saved files alone, for the labelled `rows`."""
    rng = random.Random(seed)
    features = {"search position (rank 1 = best)": [-r["rank"] for r in rows],
                "passage length in words": [len(texts[r["chunk_id"]].split()) for r in rows],
                CONTROL: [rng.random() for _ in rows]}
    missing = {}
    try:
        load_hits(data, "medqa", "medcpt", "train", report["per_question"], limit=report["questions"])      # the saved search is the one the labels used
        scores = {(r["id"], h["id"]): h["score"] for r in read_jsonl(os.path.join(search_folder(data, "medqa", "medcpt"), "train.jsonl")) for h in r["hits"]}
        features["MedCPT search score (higher = closer to the question)"] = [scores[(r["question_id"], r["chunk_id"])] for r in rows]
    except (SystemExit, KeyError, OSError) as e:
        missing["MedCPT search score"] = str(e)[:200]
    closed_path = os.path.join(folder, CLOSED, "predictions.jsonl")
    if os.path.isfile(closed_path):
        closed = {r["id"]: perplexity(r) for r in read_jsonl(closed_path)}
        if all(closed.get(r["question_id"]) is not None for r in rows):
            features["closed-book perplexity of the reply (higher = the model is less sure)"] = [closed[r["question_id"]] for r in rows]
        else:
            missing["closed-book perplexity"] = "the saved closed-book replies have no log-probabilities for some questions"
    else:
        missing["closed-book perplexity"] = f"{closed_path} is not there"
    return features, missing


def filter_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-check", description="Is there any signal for 'helpful' in the labelled train pairs? "
                                 "The AUC of free signals and of the pre-trained Flan-T5 used as it is (no training), each with a 95% interval; free.")
    ap.add_argument("--model", required=True, help="the answering model whose labels to check (the folder data/processed/filter/<model>)")
    ap.add_argument("--bases", default=f"{DEFAULT_BASE},google/flan-t5-large", help="the pre-trained Flan-T5 models to use without training, "
                    "separated by commas (default: base and large; large in bfloat16 needs about 2 GB of GPU memory ◻); empty: none")
    ap.add_argument("--no-models", action="store_true", help="use the saved files only: no Flan-T5 and no cross-encoder")
    ap.add_argument("--draws", type=int, default=1000, help="bootstrap draws for the intervals (default 1000)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8, help="pairs per forward pass of Flan-T5 (lower it if the GPU runs out of memory)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.draws < 10 or a.batch_size < 1:
        raise SystemExit("--draws must be at least 10 and --batch-size at least 1")
    log = get_logger("filter-check")
    folder = filter_folder(a.data, a.model)
    labels_path = os.path.join(folder, "labels.jsonl")
    if not os.path.isfile(labels_path):
        raise SystemExit(f"{labels_path} is not there: run python -m src.main filter-labels --model {a.model} first")
    report = read_json(os.path.join(folder, "report.json"))
    rows = [r for r in read_jsonl(labels_path) if r["label"] in ("helpful", "not_helpful")]
    targets, groups = [1 if r["label"] == "helpful" else 0 for r in rows], [r["question_id"] for r in rows]
    if len(set(targets)) < 2:
        raise SystemExit("the labels hold one kind only: there is nothing to check")
    questions = {q["id"]: q for q in load_questions(a.data, "medqa", "train")}
    texts = load_passages(a.data, {r["chunk_id"] for r in rows})
    features, missing = file_features(a.data, folder, report, rows, texts, a.seed)
    bases = [] if a.no_models else [b.strip() for b in a.bases.split(",") if b.strip()]
    if not a.no_models:
        log.info("MedCPT cross-encoder scores ...")
        reranker, by_question = RERANKERS["medcpt"](), {}
        for i, r in enumerate(rows):
            by_question.setdefault(r["question_id"], []).append(i)
        scores = [0.0] * len(rows)
        for qid, idx in by_question.items():
            for i, s in zip(idx, reranker.score(questions[qid]["question"], [texts[rows[i]["chunk_id"]] for i in idx]), strict=True):
                scores[i] = s
        features["MedCPT cross-encoder score against the question"] = scores
    inputs = [filter_input(questions[r["question_id"]], texts[r["chunk_id"]]) for r in rows]
    for base in bases:
        log.info(f"zero-shot {base} on {len(inputs)} pairs ...")
        features[f"zero-shot {base} (no training): P(yes)"] = Filter.new(base, bfloat16=True).probabilities(inputs, a.batch_size, log)
    table = [signal_row(name, scores, targets, groups, a.draws, a.seed) for name, scores in features.items()]
    log.info(f"{len(rows)} labelled pairs of {len(set(groups))} train questions ({sum(targets)} helpful, {len(targets) - sum(targets)} not helpful); "
             f"AUC above 0.5 = a higher value goes with 'helpful'; 95% interval by questions drawn again {a.draws} times")
    for row in table:
        log.info(f"  {row['feature']:78s} AUC {row['auc']:.3f} [{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}]  {row['reading']}")
    for name, why in missing.items():
        log.info(f"  {name}: not checked ({why})")
    log.info(f"  {len(table)} signals were looked at, each interval at 95% and not corrected for that: by chance about one in twenty shows a "
             f"signal, so a lone interval just above 0.5 is weak evidence (the random control shows what chance does)")
    write_json(os.path.join(folder, f"{SIGNALS}.json"), {
        "model": a.model, "labels_sha256": file_sha256(labels_path), "pairs": len(rows), "questions": len(set(groups)), "helpful": sum(targets),
        "not_helpful": len(targets) - sum(targets), "draws": a.draws, "seed": a.seed, "zero_shot_models": bases,
        "zero_shot_precision": "bfloat16" if bases else None, "features": table, "not_checked": missing,
        "note": "train questions only; the AUC of a feature is how well it ranks helpful pairs above not-helpful ones; the interval draws whole questions "
                "again (the three pairs of a question share their closed-book answer); every interval is at 95% and not corrected for the number of "
                "signals looked at, so about one in twenty shows a signal by chance"})
    return 0


JUDGE_BATCHES = 100      # batches judged between two saves of a filter-apply pass


def judge_resumably(flt, inputs, batch_size, checkpoint, fingerprint, log):
    """P(helpful) for every input, in order. After every JUDGE_BATCHES batches the probabilities so far are appended to the file `checkpoint`, so a
    pass that stops (a crash, Ctrl+C, no memory) goes on from there when the same command is run again; a checkpoint of another pass (other
    `fingerprint`: other pairs, filter or settings) is thrown away, never mixed in."""
    chunk = batch_size * JUDGE_BATCHES
    repair_jsonl(checkpoint)
    saved = read_jsonl(checkpoint) if os.path.isfile(checkpoint) else []
    probabilities = []
    if saved and saved[0].get("fingerprint") == fingerprint:
        probabilities = [p for r in saved[1:] for p in r["p"]]
        if probabilities:
            log.info(f"going on: {len(probabilities):,} of {len(inputs):,} pairs were judged before the stop")
    else:
        write_jsonl(checkpoint, [{"fingerprint": fingerprint}])
    first, started = len(probabilities), time.perf_counter()
    with open(checkpoint, "a", encoding="utf-8", newline="\n") as f:
        for start in range(len(probabilities), len(inputs), chunk):
            part = flt.probabilities(inputs[start:start + chunk], batch_size)
            f.write(json.dumps({"p": part}) + "\n")
            f.flush()
            probabilities += part
            log.info(f"{len(probabilities):,} of {len(inputs):,} pairs judged"
                     f"{time_left(len(probabilities) - first, len(inputs) - first, time.perf_counter() - started)}")
    return probabilities


# ---- applying ----
JUDGED = "judged"     # judged-<12 hex>.jsonl: every pair one filter (its weights) has judged: (SHA-256 of its input text, P(helpful)); a pair is judged
                      # once, whatever search or cut-off asks; one file per filter, so retrained weights never throw another's away (git-ignored)


def judged_path(folder, head):
    """The cache file of the filter `head` names (its weights)."""
    key = hashlib.sha256(json.dumps(head, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return os.path.join(folder, f"{JUDGED}-{key}.jsonl")


def load_judged(path, head):
    """{SHA-256 of an input text: P(helpful)} of the pairs judged by the filter `head` names (its weights). A file whose header names
    another filter is started again, never mixed in. A half-written last line is cut off."""
    repair_jsonl(path)
    saved = read_jsonl(path) if os.path.isfile(path) else []
    if saved and saved[0] == head:
        return {r["k"]: r["p"] for r in saved[1:]}
    write_jsonl(path, [head])
    return {}


def remember_judged(path, judged):
    """Appends {key: P(helpful)} to the file `load_judged` reads."""
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        for key, p in judged.items():
            f.write(json.dumps({"k": key, "p": p}) + "\n")


ARGMAX = "argmax"


def decision(value):
    """(threshold, rule) of --threshold: "argmax" (the authors' rule: the larger of the two label tokens, P(helpful) > 0.5) or a number between 0 and 1."""
    if value == ARGMAX:
        return 0.5, "argmax of the two label tokens (P(helpful) > 0.5), as the authors decide"
    try:
        number = float(value)
    except ValueError:
        number = None
    if number is None or not 0 < number < 1:
        raise SystemExit(f"--threshold {value}: use {ARGMAX} or a number between 0 and 1")
    return number, "a cut-off given by hand"


def filter_apply_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-apply", description="Marks each passage of a saved search helpful or not, with the "
                                 "trained filter (its weights from filter-train); writes <method>+filter.")
    ap.add_argument("--filter", required=True, help="the name of the filter (the folder data/processed/filter/<name>): its trained weights")
    ap.add_argument("--method", required=True, help="the saved search to judge, e.g. medcpt.baseline")
    ap.add_argument("--model", choices=sorted(MODELS), help="the answering model whose own saved search to judge (needed for medcpt.baseline and "
                    "medcpt.rat: each model has its own search)")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS), help="the question set whose saved search to judge (default medqa)")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--threshold", default=ARGMAX, help=f"a passage is helpful when P(helpful) is above this: {ARGMAX} (default; 0.5, the larger of "
                    "the two label tokens, as the authors decide) or a number between 0 and 1")
    ap.add_argument("--batch-size", type=int, default=8, help="pairs per forward pass (lower it if the GPU runs out of memory)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    log = get_logger("filter-apply")
    if is_filtered(a.method):
        raise SystemExit(f"{a.method} is already filtered")
    folder = filter_folder(a.data, a.filter)
    weights = os.path.join(folder, WEIGHTS_DIR, WEIGHTS)
    if not os.path.isfile(weights):
        raise SystemExit(f"{weights} is not there: run python -m src.main filter-train --model {a.filter} first")
    training = read_json(os.path.join(folder, "training.json")) if os.path.isfile(os.path.join(folder, "training.json")) else None
    threshold, rule = decision(a.threshold)                       # a wrong --threshold stops before the long pass
    source = search_folder(a.data, a.dataset, a.method, a.model)
    meta = read_json(os.path.join(source, f"{a.split}.json"))
    load_hits(a.data, a.dataset, a.method, a.split, meta["k"], meta["limit"], model=a.model)           # the search must be current, and complete for the questions it covers
    rows = read_jsonl(os.path.join(source, f"{a.split}.jsonl"))
    if meta.get("pool"):                         # a pooled search: only the candidates some k selects can reach a prompt, so only they are judged
        rows = [{"id": r["id"], "hits": reachable(r["hits"], meta["k"])} for r in rows]
    questions = {q["id"]: q for q in load_questions(a.data, a.dataset, a.split)}
    texts = load_passages(a.data, {h["id"] for r in rows for h in r["hits"]})
    inputs = [filter_input(questions[r["id"]], texts[h["id"]]) for r in rows for h in r["hits"]]
    out = search_folder(a.data, a.dataset, a.method + FILTERED, a.model)
    checkpoint = os.path.join(out, f"{a.split}.partial.jsonl")
    head = {"weights": file_sha256(weights), "bf16": False}      # "bf16": False stays in the key, so the judged-pair files already made are still found
    cache = judged_path(folder, head)
    judged = load_judged(cache, head)
    keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in inputs]
    todo = [text for text, key in zip(inputs, keys, strict=True) if key not in judged]
    log.info(f"{len(inputs):,} pairs, {len(todo):,} to judge now, the others were judged before by this filter")
    if todo:
        fingerprint = hashlib.sha256(json.dumps({"weights": file_sha256(weights), "batch": a.batch_size, "chunk": JUDGE_BATCHES,
                                                 "pairs": hashlib.sha256("\n".join(todo).encode("utf-8")).hexdigest()}, sort_keys=True).encode("utf-8")).hexdigest()
        new = judge_resumably(Filter.load(os.path.join(folder, WEIGHTS_DIR)), todo, a.batch_size, checkpoint, fingerprint, log)
        fresh = {hashlib.sha256(text.encode("utf-8")).hexdigest(): p for text, p in zip(todo, new, strict=True)}
        remember_judged(cache, fresh)
        judged.update(fresh)
    probabilities = [judged[key] for key in keys]
    out_rows, position = [], 0
    for r in rows:
        hits = []
        for h in r["hits"]:
            hits.append({**h, "helpful": probabilities[position] > threshold, "p_helpful": round(probabilities[position], 4)})
            position += 1
        out_rows.append({"id": r["id"], "hits": hits})
    kept = sum(h["helpful"] for r in out_rows for h in r["hits"])
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"), out_rows)
    write_json(os.path.join(out, f"{a.split}.json"), {
        **meta, "method": a.method + FILTERED, "source_search": {"method": a.method, "file": os.path.join(source, f"{a.split}.jsonl").replace("\\", "/"),
                                                                 "sha256": file_sha256(os.path.join(source, f"{a.split}.jsonl"))},
        "filter": {"name": a.filter, "threshold": threshold, "rule": rule, "pairs": len(inputs), "helpful": kept,
                   "weights": {"file": weights.replace("\\", "/"), "sha256": file_sha256(weights)}, "training": training}})
    if os.path.isfile(checkpoint):
        os.remove(checkpoint)                                                   # the search is saved: the checkpoint is not needed any more
    log.info(f"{a.method}: {kept} of {len(inputs)} passages judged helpful ({kept / max(1, len(inputs)):.1%}) for {len(rows)} {a.split} questions -> {out}")
    return 0
