"""The RAG² filter (Sohn et al., NAACL 2025, Section 3.2): one file, three steps, three commands.

  filter-labels  python -m src.main filter-labels --model llama-3.1-8b-instruct --questions 1000     (paid: needs --allow-paid)
  filter-train   python -m src.main filter-train  --model llama-3.1-8b-instruct                        (free, on the GPU)
  filter-apply   python -m src.main filter-apply  --filter llama-3.1-8b-instruct --method medcpt.baseline   (free, on the GPU)

Files (data/processed/filter/<model>/): closed/ and pairs/ (saved replies of the labelling, git-ignored), labels.jsonl and report.json
(committed), model/ (the trained weights, git-ignored) and training.json (committed).

THE MODEL. A Flan-T5 model that reads ONE passage with the question and says whether the passage helps answer it. Only passages it calls helpful
go into the prompt. Following the authors' repository (dmis-lab/BASELINE, classifier README): the input is "Given the following evidence, determine
whether it helps answer the provided question. Evidence: <passage> Question: <question with its options>", the training target is one label
token, and at prediction time the first decoder step's logits of the two label tokens are softmaxed: P(helpful). Deviation: the authors add two
new tokens [HELPFUL] and [NOT_HELPFUL]; here the labels are Flan-T5's own words "yes" and "no", because two new vocabulary rows started from a
loss of about 450 in the first laptop smoke tests (2026-12-08). The decision threshold at prediction time is not stated by the paper ◻. Other
deviations (reported): a smaller model for fewer epochs on labels of the first training questions (her laptop GPU has 4 GB).

THE LABELS (paper Figure 2): for each training question the model answers closed-book and with ONE passage at a time (the top passages of the
standard search). Closed-book right and right with the passage: helpful if the perplexity of its own reasoning fell by the top 25% of all
differences, else discarded; right then wrong: not helpful; wrong then right: helpful; wrong and wrong: not helpful if the perplexity fell by the
top 25%, else discarded. PPL = exp(-mean log-probability of the generated reasoning) ◻ (our reading of the paper's PPL(x) and PPL(x, d)). Without
log-probabilities (--correctness-only) the perplexity test is never passed, so only the correctness branches label.

TRAINING reads the labels (discarded pairs are not used) and holds out a tenth of the labelled QUESTIONS (never of the pairs; train questions
only: no evaluation set is touched). APPLYING judges every (question, passage) pair of a saved search and writes the same search as
<method>+filter; `baseline --method <method>+filter --k K` then takes the first K hits and keeps the helpful ones, and a question left with none
is asked without passages. The torch parts run only on the researcher's laptop; the rest is tested here with fakes."""
import argparse
import hashlib
import math
import os

from src.data.preprocessing import load_questions, question_file
from src.models.model import MODELS, open_paid_client
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import FILTERED, load_hits
from src.runner import (NO_RETRIEVAL_NAME, PASSAGES_NAME, config_sha256, format_question, no_retrieval_prompt, no_retrieval_sha256, passages_prompt,
                        passages_sha256, run)
from src.utils import file_sha256, get_logger, read_json, read_jsonl, text_sha256, write_json, write_jsonl


# ---- the model ----
HELPFUL_WORD, NOT_HELPFUL_WORD = "yes", "no"
INSTRUCTION = "Given the following evidence, determine whether it helps answer the provided question."
DEFAULT_BASE = "google/flan-t5-base"
MAX_TOKENS = 512
WEIGHTS = "model.safetensors"


def filter_folder(data, name):
    """Where one filter's labels, weights and training record live: data/processed/filter/<name>."""
    return os.path.join(data, "processed", "filter", name)


def filter_input(question, passage):
    """The filter's input text for one question (with its options) and one passage."""
    return f"{INSTRUCTION}\n\nEvidence: {passage}\n\nQuestion: {format_question(question)}"


def held_out(question_id, share=0.1):
    """True for about `share` of the questions, decided by the question's id alone (the same questions every time, whatever else changes)."""
    return int(hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:8], 16) / 0x100000000 < share


def training_examples(labels, questions, texts):
    """([train], [held-out]) lists of (input text, 1 for helpful / 0 for not helpful, question id) from the label rows; discarded pairs are left out."""
    by_id = {q["id"]: q for q in questions}
    train, held = [], []
    for row in labels:
        if row["label"] not in ("helpful", "not_helpful"):
            continue
        example = (filter_input(by_id[row["question_id"]], texts[row["chunk_id"]]), 1 if row["label"] == "helpful" else 0, row["question_id"])
        (held if held_out(row["question_id"]) else train).append(example)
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
    auc = (sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives) / (len(positives) * len(negatives))) if positives and negatives else None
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
    def new(cls, base=DEFAULT_BASE, device=None, seed=0):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(base)
        model = AutoModelForSeq2SeqLM.from_pretrained(base)
        torch.manual_seed(seed)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return cls(tokenizer, model.to(device), device)

    @classmethod
    def load(cls, folder, device=None):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = AutoModelForSeq2SeqLM.from_pretrained(folder).eval()
        return cls(AutoTokenizer.from_pretrained(folder), model.to(device), device)

    def save(self, folder):
        self.model.save_pretrained(folder)
        self.tokenizer.save_pretrained(folder)

    def probabilities(self, inputs, batch_size=16):
        """P(helpful) for each input text, in the order given."""
        import torch
        self.model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(inputs), batch_size):
                batch = self.tokenizer(inputs[start:start + batch_size], truncation=True, padding=True, max_length=MAX_TOKENS,
                                       return_tensors="pt").to(self.device)
                first = torch.full((batch["input_ids"].shape[0], 1), self.model.config.decoder_start_token_id, device=self.device)
                logits = self.model(**batch, decoder_input_ids=first).logits[:, 0, :].float()
                out += [helpful_probability(float(row[self.ids[0]]), float(row[self.ids[1]])) for row in logits.cpu()]
        return out

    def train(self, train, held, epochs, lr, micro_batch, accumulate, optimizer, seed, log, on_epoch=None):
        """Trains on the (text, target, id) examples; after each epoch measures the held-out examples and calls on_epoch(epoch, metrics).
        Returns the list of per-epoch metrics. Weights stay in float32, the forward pass runs in bfloat16 on a GPU, activations are recomputed
        (gradient checkpointing): a base-size model then fits 4 GB with Adafactor ◻ (not measured here)."""
        import random
        import time
        import torch
        random.seed(seed)
        torch.manual_seed(seed)
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt = torch.optim.Adafactor(params, lr=lr) if optimizer == "adafactor" else torch.optim.AdamW(params, lr=lr)
        getattr(self.model, "activation_checkpointing_enable", self.model.gradient_checkpointing_enable)()
        history, step = [], 0
        for epoch in range(1, epochs + 1):
            self.model.train()
            started = time.perf_counter()
            order = list(range(len(train)))
            random.shuffle(order)
            total, count = 0.0, 0
            for first in range(0, len(order), micro_batch):
                chunk = [train[i] for i in order[first:first + micro_batch]]
                batch = self.tokenizer([c[0] for c in chunk], truncation=True, padding=True, max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
                targets = torch.tensor([[self.ids[0] if c[1] else self.ids[1], self.tokenizer.eos_token_id] for c in chunk], device=self.device)
                with torch.autocast(device_type=self.device.split(":")[0], dtype=torch.bfloat16, enabled=self.device != "cpu"):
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
            if on_epoch:
                on_epoch(epoch, metrics)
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
    ap.add_argument("--per-question", type=int, default=3, help="passages per question, each alone (default 3)")
    ap.add_argument("--workers", type=int, default=1, help="calls at the same time (default 1)")
    ap.add_argument("--route", help="the host tag to use instead of the model's pinned host, e.g. coreweave/bf16, which returns log-probabilities "
                    "(see models --endpoints); recorded in the settings; a deviation to report")
    ap.add_argument("--correctness-only", action="store_true", help="label without log-probabilities (the perplexity test is never passed); "
                    "use only when the host returns none")
    ap.add_argument("--allow-paid", action="store_true", help="allow the calls, which cost credit")
    ap.add_argument("--dry-run", action="store_true", help="print the number of calls, the size of the prompts and the first two prompts; no call")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    ap.add_argument("--env-file", default=".env")
    a = ap.parse_args(argv)
    if a.questions < 1 or a.per_question < 1 or a.workers < 1:
        raise SystemExit("--questions, --per-question and --workers must be at least 1")
    log = get_logger("filter-labels")
    questions = load_questions(a.data, "medqa", "train")[:a.questions]
    hits, retrieval = load_hits(a.data, "medcpt", "train", a.per_question, limit=len(questions))
    texts = load_passages(a.data, {c for q in questions for c in hits[q["id"]][:a.per_question]})
    pairs = pair_questions(questions, hits, a.per_question)

    def pair_prompt(q):
        return passages_prompt(q, [texts[q["chunk_id"]]])

    folder = filter_folder(a.data, a.model)
    qpath = question_file(a.data, "medqa", "train")
    base = {"dataset": "medqa", "split": "train", "questions": qpath.replace("\\", "/"), "questions_sha256": text_sha256(qpath), "model": a.model,
            "model_settings": {**MODELS[a.model], "route": [a.route]} if a.route else MODELS[a.model], "logprobs": True}
    closed_settings = {**base, "system": "filter_labels_closed", "prompt": NO_RETRIEVAL_NAME, "prompt_sha256": no_retrieval_sha256()}
    # the search file's hash is left out so that a later run with more questions goes on with the replies already saved (each pair names its passage)
    pair_settings = {**base, "system": "filter_labels_pairs", "prompt": PASSAGES_NAME, "prompt_sha256": passages_sha256(),
                     "retrieval": {k: v for k, v in retrieval.items() if k != "hits_sha256"}, "per_question": a.per_question}
    words = sum(len(no_retrieval_prompt(q).split()) for q in questions) + sum(len(pair_prompt(q).split()) for q in pairs)
    log.info(f"{len(questions)} closed-book calls and {len(pairs)} one-passage calls with {a.model}; the prompts hold {words:,} words in all "
             f"(about {words * 1.4:,.0f} tokens in ◻); config {config_sha256(closed_settings)[:12]} / {config_sha256(pair_settings)[:12]}")
    if a.dry_run:
        for q in questions[:1]:
            log.info(f"--- {q['id']}\n{no_retrieval_prompt(q)}")
        for q in pairs[:1]:
            log.info(f"--- {q['id']}\n{pair_prompt(q)}")
        return 0
    client = open_paid_client(a.model, a.allow_paid, a.env_file, log, logprobs=True, route=a.route)
    registry = os.path.join(a.results, "experiments.jsonl")
    run(questions, client.ask, os.path.join(folder, "closed"), closed_settings, workers=a.workers, log=log, registry=registry, make_prompt=no_retrieval_prompt)
    run(pairs, client.ask, os.path.join(folder, "pairs"), pair_settings, workers=a.workers, log=log, registry=registry, make_prompt=pair_prompt,
        extra=lambda q: {"question_id": q["question_id"], "chunk_id": q["chunk_id"], "rank": q["rank"]})
    closed = {r["id"]: r for r in read_jsonl(os.path.join(folder, "closed", "predictions.jsonl"))}
    pair_records = {r["id"]: r for r in read_jsonl(os.path.join(folder, "pairs", "predictions.jsonl"))}
    rows, report = make_labels(questions, closed, pair_records)
    with_ppl = report["pairs_with_perplexity"]
    if with_ppl < 0.99 * len(rows) and not a.correctness_only:
        raise SystemExit(f"the host returned log-probabilities for {with_ppl} of {len(rows)} pairs, so the perplexity labels cannot be made; "
                         f"run again with --correctness-only to label by correctness alone (a deviation from the paper), or use another host")
    write_jsonl(os.path.join(folder, "labels.jsonl"), rows)
    write_json(os.path.join(folder, "report.json"), {"model": a.model, "questions": len(questions), "per_question": a.per_question,
                                                      "correctness_only": a.correctness_only, "closed_settings": closed_settings,
                                                      "pair_settings": pair_settings, **report})
    log.info(f"labels: {report['labels']} of {report['pairs']} pairs, tau {report['tau']}, closed-book accuracy {report['closed_book_accuracy']:.1%}, "
             f"with one passage {report['with_passage_accuracy']:.1%} -> {folder}")
    return 0


# ---- training ----
def filter_train_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-train", description="Trains the RAG² filter (Flan-T5) on the labels of filter-labels.")
    ap.add_argument("--model", required=True, help="the answering model whose labels to train on (the folder data/processed/filter/<model>)")
    ap.add_argument("--base", default=DEFAULT_BASE, help=f"the Flan-T5 model to start from (default {DEFAULT_BASE}; the paper used flan-t5-large)")
    ap.add_argument("--epochs", type=int, default=5, help="passes over the training pairs (the paper used 40; default 5)")
    ap.add_argument("--lr", type=float, default=1e-4, help="learning rate (the paper: 3e-5 for 40 epochs; faster here because there are few epochs and few pairs ◻)")
    ap.add_argument("--optimizer", choices=["adamw", "adafactor"], default="adamw", help="adamw (the usual); adafactor needs far less GPU memory")
    ap.add_argument("--micro-batch", type=int, default=4, help="pairs per forward pass (lower it if the GPU runs out of memory)")
    ap.add_argument("--accumulate", type=int, default=4, help="micro-batches per update (batch size = micro-batch x accumulate; the paper: 16)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-examples", type=int, help="train on no more than this many pairs (a quick check that it runs; the result is not kept)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if min(a.epochs, a.micro_batch, a.accumulate) < 1 or (a.limit_examples is not None and a.limit_examples < 2):
        raise SystemExit("--epochs, --micro-batch and --accumulate must be at least 1, --limit-examples at least 2")
    log = get_logger("filter-train")
    folder = filter_folder(a.data, a.model)
    labels_path = os.path.join(folder, "labels.jsonl")
    if not os.path.isfile(labels_path):
        raise SystemExit(f"{labels_path} is not there: run python -m src.main filter-labels --model {a.model} first")
    labels = read_jsonl(labels_path)
    questions = load_questions(a.data, "medqa", "train")
    texts = load_passages(a.data, {r["chunk_id"] for r in labels if r["label"] != "discard"})
    train, held = training_examples(labels, questions, texts)
    if a.limit_examples:
        train, held = train[:a.limit_examples], held[:max(2, a.limit_examples // 5)]
    if not train or len({t for _, t, _ in train}) < 2:
        raise SystemExit(f"{len(train)} usable training pairs with {len({t for _, t, _ in train})} label kinds: the filter needs helpful and not helpful pairs")
    log.info(f"{len(train)} training pairs ({sum(t for _, t, _ in train)} helpful), {len(held)} held-out pairs ({sum(t for _, t, _ in held)} helpful); "
             f"{a.base}, {a.epochs} epochs, {a.optimizer} lr {a.lr}, batch {a.micro_batch} x {a.accumulate}")
    flt = Filter.new(a.base, seed=a.seed)
    model_dir = os.path.join(folder, "model" if not a.limit_examples else "model_check")
    best = {"score": None, "epoch": None, "probabilities": None}
    held_texts, held_targets = [h[0] for h in held], [h[1] for h in held]
    record_path = os.path.join(folder, "training.json" if not a.limit_examples else "training_check.json")
    seen = []

    def write_record(history, complete):
        """training.json, rewritten after every epoch (complete false) and at the end (true), so that a stopped run still leaves the kept epoch,
        its cut-off and the history so far, and `filter-apply` can use them."""
        threshold, at_threshold = choose_threshold(best["probabilities"], held_targets) if best["probabilities"] else (None, None)
        write_json(record_path, {
            "model": a.model, "base": a.base, "epochs": a.epochs, "epochs_done": len(history), "complete": complete, "lr": a.lr, "optimizer": a.optimizer,
            "batch": a.micro_batch * a.accumulate, "seed": a.seed, "train_pairs": len(train), "held_out_pairs": len(held),
            "helpful_in_train": sum(t for _, t, _ in train), "labels_sha256": file_sha256(labels_path), "history": history,
            "kept_epoch": best["epoch"], "kept_held_out_score": best["score"],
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

    history = flt.train(train, held, a.epochs, a.lr, a.micro_batch, a.accumulate, a.optimizer, a.seed, log, on_epoch=keep_best)
    threshold, at_threshold = write_record(history, True)
    log.info(f"kept epoch {best['epoch']} (held-out score {best['score']}), cut-off {threshold if threshold is not None else 0.5} "
             f"(held-out recall {at_threshold}) -> {model_dir}")
    return 0


# ---- applying ----
def filter_apply_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main filter-apply", description="Marks each passage of a saved search helpful or not with "
                                 "the trained filter; writes <method>+filter.")
    ap.add_argument("--filter", required=True, help="the name of the trained filter (the folder data/processed/filter/<name>)")
    ap.add_argument("--method", required=True, help="the saved search to judge, e.g. medcpt.baseline")
    ap.add_argument("--split", default="validation", choices=["train", "validation", "test"])
    ap.add_argument("--threshold", type=float, help="a passage is helpful when P(helpful) is above this (default: the cut-off chosen on the held-out train pairs and saved in training.json; 0.5 without it)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.batch_size < 1 or (a.threshold is not None and not 0 < a.threshold < 1):
        raise SystemExit("--batch-size must be at least 1 and --threshold between 0 and 1")
    log = get_logger("filter-apply")
    if a.method.endswith(FILTERED):
        raise SystemExit(f"{a.method} is already filtered")
    folder = filter_folder(a.data, a.filter)
    weights = os.path.join(folder, "model", WEIGHTS)
    if not os.path.isfile(weights):
        raise SystemExit(f"{weights} is not there: run python -m src.main filter-train --model {a.filter} first")
    training = read_json(os.path.join(folder, "training.json")) if os.path.isfile(os.path.join(folder, "training.json")) else None
    threshold = a.threshold if a.threshold is not None else (training or {}).get("threshold", 0.5)
    source = os.path.join(a.data, "processed", "retrieval", a.method)
    meta = read_json(os.path.join(source, f"{a.split}.json"))
    load_hits(a.data, a.method, a.split, meta["k"], meta["limit"])           # the search must be current, and complete for the questions it covers
    rows = read_jsonl(os.path.join(source, f"{a.split}.jsonl"))
    questions = {q["id"]: q for q in load_questions(a.data, "medqa", a.split)}
    texts = load_passages(a.data, {h["id"] for r in rows for h in r["hits"]})
    inputs = [filter_input(questions[r["id"]], texts[h["id"]]) for r in rows for h in r["hits"]]
    flt = Filter.load(os.path.join(folder, "model"))
    probabilities = flt.probabilities(inputs, a.batch_size)
    out_rows, position = [], 0
    for r in rows:
        hits = []
        for h in r["hits"]:
            hits.append({**h, "helpful": probabilities[position] > threshold, "p_helpful": round(probabilities[position], 4)})
            position += 1
        out_rows.append({"id": r["id"], "hits": hits})
    kept = sum(h["helpful"] for r in out_rows for h in r["hits"])
    out = os.path.join(a.data, "processed", "retrieval", a.method + FILTERED)
    write_jsonl(os.path.join(out, f"{a.split}.jsonl"), out_rows)
    write_json(os.path.join(out, f"{a.split}.json"), {
        **meta, "method": a.method + FILTERED, "source_search": {"method": a.method, "file": os.path.join(source, f"{a.split}.jsonl").replace("\\", "/"),
                                                                 "sha256": file_sha256(os.path.join(source, f"{a.split}.jsonl"))},
        "filter": {"name": a.filter, "threshold": threshold, "pairs": len(inputs), "helpful": kept,
                   "weights": {"file": weights.replace("\\", "/"), "sha256": file_sha256(weights)}, "training": training}})
    log.info(f"{a.method}: {kept} of {len(inputs)} passages judged helpful ({kept / max(1, len(inputs)):.1%}) for {len(rows)} {a.split} questions -> {out}")
    return 0
