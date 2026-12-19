"""The result tables for the supervisor: semantic similarity, context relevance and the other measures of one model's systems side by side, as mean, median, mode and
spread, with paired tests (free, no model call; the saved runs and, for the passages, the corpus files; cosine needs the BGE-small encoder, so run it on the laptop).

  python -m src.main metrics-report --model llama [--k 32] [--standard-k 1] [--lexical-only] [--skip-passages] [--out results/metrics] [--split validation] [--data data] [--results results]

The systems, in the columns: no retrieval, the standard RAG at --standard-k, RAG², hybrid and the merge at --k (the folders <short model>_rag2_k<k>, ...).
Every number is made per question and kept (results/metrics/<dataset>_<split>_<model>_per_question.csv); a value that does not exist for a system (no passages without
retrieval) is empty, never 0. The measures:
  answer (the supervisor's definition, Aziz et al. 2026, Tables 6 and 7): the text of the option the model chose against the text of the right option, by cosine, token Jaccard and
          Jaro-Winkler. The runs answer with a letter, so this is 1 for a right answer and the similarity of two different options for a wrong one: it measures how close the
          wrong options are, not how the model writes.
  explanation: the model's step-by-step explanation (its reply without the last "Answer:" line) against the text of the right option and of the chosen option (cosine, Jaccard), and
          the option whose text is closest to the explanation by cosine ("selection accuracy": does the explanation lean to the right option)
  context relevance: the question's text against each passage the answer was given, by cosine and Jaccard; the mean and the best of the passages of a question
  grounding: the explanation against each passage given (cosine, Jaccard; mean and best), a proxy of how much the explanation follows its passages (not a judge of facts)
  consistency: the explanation against the explanation of the no-retrieval run (cosine, Jaccard), whether the final letter is the same, and the answers retrieval fixed or broke
  cost: tokens and seconds of the answer call
Cosine uses BGE-small embeddings (the supervisor's paper used OpenAI's text-embedding-3-small, a paid service: the numbers are of the same kind, not the same); long texts are
cut at the encoder's 512 tokens. Jaccard is on the sets of lower-case words without a short list of function words. A cosine between texts of very different length is a weak
signal of agreement; the tables report the numbers, they do not turn them into facts.
Each measure: mean, median, mode (values grouped into bins; 0.05 wide for similarities), standard deviation, quartiles, minimum, maximum and the 95% interval of the mean
(percentile bootstrap over questions, seed 0). A system is tested against a reference (no retrieval for the measures of the answer and the explanation, RAG² for the measures
of the passages) with the Wilcoxon signed-rank test on the paired questions, the rank-biserial correlation as the effect size, and Holm's correction over each table."""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import re

from src.data.preprocessing import DATASETS, load_questions
from src.evaluation.evaluate import load_run, reread
from src.evaluation.metrics import cosine, holm, jaccard_tokens, jaro_winkler, mcnemar_exact, wilcoxon_signed_rank, wilson
from src.models.model import SHORT
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import rationale_query
from src.utils import get_logger

WORDS = re.compile(r"[a-z0-9]+")
STOP = frozenset("a an the of in on at to for from by with and or but not no is are was were be been being as that this these those it its into than then so if which who whom "
                 "what when where how can may might will would should could has have had do does did there their they them he she his her we our you your i".split())


def word_set(text):
    """The set of lower-case words of a text without the function words of STOP."""
    return {w for w in WORDS.findall((text or "").lower()) if w not in STOP}


def jaccard_words(a, b):
    """|A and B| / |A or B| of the word sets of two texts; 0.0 when both are empty (no words, no similarity)."""
    first, second = word_set(a), word_set(b)
    return len(first & second) / len(first | second) if first | second else 0.0


def explanation_of(prediction):
    """The model's explanation: its saved reply without the last answer line(s)."""
    return rationale_query((prediction or {}).get("raw_output") or "")


def quantile(sorted_values, q):
    """The q-quantile of a sorted list by linear interpolation between the closest ranks (the method of most spreadsheets)."""
    if not sorted_values:
        return None
    position = q * (len(sorted_values) - 1)
    low, high = math.floor(position), math.ceil(position)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def mode_of(values, width):
    """The middle of the most frequent bin of the values when they are grouped into bins `width` wide starting at 0 (the lowest bin on a tie); None for no values. For a width of 1 or more
    (the 0/1 flags, tokens) the most frequent value itself (the lowest on a tie)."""
    if not values:
        return None
    if width >= 1.0:                                                    # whole-number columns (0/1 flags): the most frequent value itself, the lowest on a tie
        counts = {}
        for v in values:
            counts[v] = counts.get(v, 0) + 1
        return float(min(v for v, c in counts.items() if c == max(counts.values())))
    bins = {}
    for v in values:
        bins[math.floor(v / width + 1e-9)] = bins.get(math.floor(v / width + 1e-9), 0) + 1
    best = max(bins.values())
    return (min(b for b, c in bins.items() if c == best) + 0.5) * width


def describe(values, width=0.05, seed=0, draws=1000):
    """The descriptive statistics of a list of numbers (None values are left out): n, mean, median, mode, standard deviation (n - 1), first and third quartile, interquartile
    range, minimum, maximum and the 95% percentile-bootstrap interval of the mean; every figure None when there is no value (and the deviation None for one value)."""
    xs = sorted(v for v in values if v is not None)
    n = len(xs)
    if n == 0:
        return {key: None for key in ("mean", "median", "mode", "sd", "q1", "q3", "iqr", "min", "max", "ci_low", "ci_high")} | {"n": 0}
    mean = sum(xs) / n
    rng = random.Random(seed)
    boots = sorted(sum(xs[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws)) if n > 1 else [mean]
    q1, q3 = quantile(xs, 0.25), quantile(xs, 0.75)
    return {"n": n, "mean": mean, "median": quantile(xs, 0.5), "mode": mode_of(xs, width), "sd": math.sqrt(sum((x - mean) ** 2 for x in xs) / (n - 1)) if n > 1 else None,
            "q1": q1, "q3": q3, "iqr": q3 - q1, "min": xs[0], "max": xs[-1], "ci_low": boots[int(0.025 * len(boots))], "ci_high": boots[min(len(boots) - 1, int(0.975 * len(boots)))]}


def paired_test(system, reference):
    """For two {question id: value} (None or missing = not available): (n, mean difference, p, rank-biserial correlation) of the Wilcoxon signed-rank test of system against
    reference on the questions with both values; p and the correlation are None for no pair that differs. The correlation is (W+ - W-) / (W+ + W-): +1 when the system is higher
    on every differing pair."""
    ids = [i for i in system if system[i] is not None and reference.get(i) is not None]
    if not ids:
        return 0, None, None, None
    first, second = [system[i] for i in ids], [reference[i] for i in ids]
    plus, minus, differing, p = wilcoxon_signed_rank(first, second)
    return len(ids), sum(a - b for a, b in zip(first, second, strict=True)) / len(ids), (p if differing else None), ((plus - minus) / (plus + minus) if plus + minus else None)


class Embedder:
    """Texts to unit vectors with BGE-small, remembered on disk by the SHA-256 of the text so that a stopped run starts again where it stopped; `lexical` leaves it out."""

    def __init__(self, folder, lexical=False, batch_size=64):
        self.folder, self.lexical, self.batch_size, self.cache, self.new = folder, lexical, batch_size, {}, 0
        self.keys_path, self.matrix_path = os.path.join(folder, "bge_small_keys.json"), os.path.join(folder, "bge_small_vectors.npy")
        if not lexical and os.path.isfile(self.keys_path) and os.path.isfile(self.matrix_path):
            import numpy as np
            with open(self.keys_path, encoding="utf-8") as f:
                keys = json.load(f)
            self.cache = dict(zip(keys, np.load(self.matrix_path).astype("float32"), strict=True))

    @staticmethod
    def key(text):
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def vectors(self, texts, log=None):
        """{text: unit vector (float32)} for the texts; the missing ones are encoded in batches and saved every 50 batches."""
        import numpy as np
        wanted = sorted(set(texts))
        missing = [t for t in wanted if self.key(t) not in self.cache]
        if missing:
            from src.evaluation.evaluate import load_text_encoder
            encode = load_text_encoder()
            for number, start in enumerate(range(0, len(missing), self.batch_size), 1):
                batch = missing[start:start + self.batch_size]
                for text, v in zip(batch, encode(batch), strict=True):
                    v = np.asarray(v, dtype="float32")
                    norm = np.linalg.norm(v)
                    self.cache[self.key(text)] = v / norm if norm else v
                if log and number % 50 == 0:
                    log.info(f"{min(start + self.batch_size, len(missing))}/{len(missing)} texts encoded")
                    self.save()
            self.save()
        return {t: self.cache[self.key(t)] for t in wanted}

    def save(self):
        import numpy as np
        os.makedirs(self.folder, exist_ok=True)
        keys = sorted(self.cache)
        np.save(self.matrix_path, np.stack([self.cache[k] for k in keys]).astype("float16"))
        with open(self.keys_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(keys, f)


def cos(u, v):
    """The cosine of two vectors (arrays)."""
    return float(cosine(list(map(float, u)), list(map(float, v))))


COLUMNS = ["system", "question_id", "correct", "valid", "tokens_in", "tokens_out", "seconds",
           "ans_cos", "ans_jac", "ans_jw", "expl_correct_cos", "expl_correct_jac", "expl_chosen_cos", "expl_chosen_jac", "expl_selects_correct",
           "passages", "ctx_q_cos_mean", "ctx_q_cos_max", "ctx_q_jac_mean", "ctx_q_jac_max", "ground_cos_mean", "ground_cos_max", "ground_jac_mean", "ground_jac_max",
           "closed_cos", "closed_jac", "same_letter", "fixed", "broken"]


def question_rows(questions, systems, closed_label, passages, vectors):
    """[{column: value}] for every system and question. `systems` is {label: {id: prediction}} (answer letters already read by the study's rule); `passages` {chunk id: text};
    `vectors` {text: unit vector} or None for the lexical-only report (every cosine empty). A value that does not exist is None."""
    rows = []
    closed = systems[closed_label]
    for label, predictions in systems.items():
        for q in questions:
            p = predictions.get(q["id"]) or {}
            letter = p.get("pred")
            right_text = q["options"][q["answer"]]
            chosen_text = q["options"].get(letter, "") if letter else ""
            expl = explanation_of(p)
            context = list(p.get("context_ids") or [])
            texts = [passages[i] for i in context if i in passages]
            row = dict.fromkeys(COLUMNS)
            row.update(system=label, question_id=q["id"], correct=int(letter == q["answer"]), valid=int(letter is not None), tokens_in=p.get("tokens_in"),
                       tokens_out=p.get("tokens_out"), seconds=p.get("seconds"))
            if chosen_text:
                row["ans_jac"], row["ans_jw"] = jaccard_tokens(chosen_text, right_text), jaro_winkler(chosen_text, right_text)
                row["expl_chosen_jac"] = jaccard_words(expl, chosen_text)
            else:
                row["ans_jac"], row["ans_jw"] = 0.0, 0.0                                          # an unreadable answer: no similarity (the supervisor's rule)
            row["expl_correct_jac"] = jaccard_words(expl, right_text)
            if vectors is not None:
                e = vectors[expl] if expl in vectors else None
                row["ans_cos"] = cos(vectors[chosen_text], vectors[right_text]) if chosen_text else 0.0
                if e is not None and expl:
                    row["expl_correct_cos"] = cos(e, vectors[right_text])
                    row["expl_chosen_cos"] = cos(e, vectors[chosen_text]) if chosen_text else None
                    scores = {o: cos(e, vectors[t]) for o, t in q["options"].items()}
                    best = max(scores.values())
                    row["expl_selects_correct"] = int(next(o for o, v in scores.items() if v == best) == q["answer"])
            if texts:
                row["passages"] = len(texts)
                jac = [jaccard_words(q["question"], t) for t in texts]
                row["ctx_q_jac_mean"], row["ctx_q_jac_max"] = sum(jac) / len(jac), max(jac)
                gj = [jaccard_words(expl, t) for t in texts]
                row["ground_jac_mean"], row["ground_jac_max"] = sum(gj) / len(gj), max(gj)
                if vectors is not None:
                    qv = vectors[q["question"]]
                    cq = [cos(qv, vectors[t]) for t in texts]
                    row["ctx_q_cos_mean"], row["ctx_q_cos_max"] = sum(cq) / len(cq), max(cq)
                    if expl in vectors:
                        gc = [cos(vectors[expl], vectors[t]) for t in texts]
                        row["ground_cos_mean"], row["ground_cos_max"] = sum(gc) / len(gc), max(gc)
            if label != closed_label:
                base = closed.get(q["id"]) or {}
                base_expl = explanation_of(base)
                row["closed_jac"] = jaccard_words(expl, base_expl)
                if vectors is not None and expl in vectors and base_expl in vectors:
                    row["closed_cos"] = cos(vectors[expl], vectors[base_expl])
                base_right = base.get("pred") == q["answer"]
                row["same_letter"] = int(letter is not None and letter == base.get("pred"))
                row["fixed"], row["broken"] = int(bool(letter == q["answer"]) and not base_right), int(base_right and letter != q["answer"])
            rows.append(row)
    return rows


# ---- the tables: (title, [(row label, column, bin width, reference group)])
TABLES = [
    ("Table A. Answer quality", [("Accuracy", "correct", 1.0, "answer"), ("Answer vs right option, cosine (the supervisor's definition)", "ans_cos", 0.05, "answer"),
                                 ("Answer vs right option, Jaccard", "ans_jac", 0.05, "answer"), ("Answer vs right option, Jaro-Winkler", "ans_jw", 0.05, "answer"),
                                 ("Explanation vs right option, cosine", "expl_correct_cos", 0.05, "answer"), ("Explanation vs right option, Jaccard", "expl_correct_jac", 0.05, "answer"),
                                 ("Explanation vs chosen option, cosine", "expl_chosen_cos", 0.05, "answer"), ("Explanation vs chosen option, Jaccard", "expl_chosen_jac", 0.05, "answer"),
                                 ("Explanation closest to the right option (selection accuracy)", "expl_selects_correct", 1.0, "answer")]),
    ("Table B. Context quality (passages given to the answer)", [("Passages per question", "passages", 1.0, "context"), ("Context relevance: question vs passage, cosine, mean", "ctx_q_cos_mean", 0.05, "context"),
                                                                 ("Context relevance: question vs passage, cosine, best", "ctx_q_cos_max", 0.05, "context"),
                                                                 ("Context relevance: question vs passage, Jaccard, mean", "ctx_q_jac_mean", 0.01, "context"),
                                                                 ("Context relevance: question vs passage, Jaccard, best", "ctx_q_jac_max", 0.01, "context"),
                                                                 ("Grounding: explanation vs passage, cosine, mean", "ground_cos_mean", 0.05, "context"),
                                                                 ("Grounding: explanation vs passage, cosine, best", "ground_cos_max", 0.05, "context"),
                                                                 ("Grounding: explanation vs passage, Jaccard, mean", "ground_jac_mean", 0.01, "context"),
                                                                 ("Grounding: explanation vs passage, Jaccard, best", "ground_jac_max", 0.01, "context")]),
    ("Table C. Consistency with the no-retrieval answer and cost", [("Explanation vs no-retrieval explanation, cosine", "closed_cos", 0.05, "answer"),
                                                                    ("Explanation vs no-retrieval explanation, Jaccard", "closed_jac", 0.05, "answer"),
                                                                    ("Same answer letter as no retrieval", "same_letter", 1.0, "answer"), ("Answers fixed by retrieval", "fixed", 1.0, "answer"),
                                                                    ("Answers broken by retrieval", "broken", 1.0, "answer"), ("Tokens in", "tokens_in", 100.0, "answer"),
                                                                    ("Tokens out", "tokens_out", 50.0, "answer"), ("Seconds (answer call)", "seconds", 1.0, "answer")]),
]


def column_values(rows, label, column):
    """{question id: value} of one column for one system (None where there is none)."""
    return {r["question_id"]: r[column] for r in rows if r["system"] == label}


def number(value):
    """A figure for a table cell: whole numbers with thousands separators from 100 up (tokens), one decimal from 10 up (seconds), three decimals below (the similarities)."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.1f}" if abs(value) >= 10 else f"{value:.3f}"


def cell(stats, binary=False):
    """'median / mean' of the statistics, or 'mean [low, high]' as a percentage for a 0/1 column; '-' when there is none."""
    if stats["n"] == 0:
        return "-"
    if binary:
        return f"{100 * stats['mean']:.1f}% [{100 * stats['ci_low']:.1f}, {100 * stats['ci_high']:.1f}]"
    return f"{number(stats['median'])} / {number(stats['mean'])}"


def build_tables(rows, labels, reference_answer, reference_context):
    """The markdown text of the tables and the list of long-format statistic rows [(table, measure, system, stats)]. A system's cell is `median / mean`, for 0/1 columns the share with its
    interval; below each table, the paired tests of every system against the reference of its measure (Wilcoxon, Holm over the table)."""
    text, long_rows = [], []
    for title, measures in TABLES:
        stats = {}
        for name, column, width, _ in measures:
            for label in labels:
                stats[name, label] = describe(list(column_values(rows, label, column).values()), width)
                long_rows.append((title, name, label, stats[name, label]))
        text += [f"### {title}", "", "| Measure (cell: median / mean) | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        for name, column, _, _ in measures:
            binary = column in ("correct", "expl_selects_correct", "same_letter", "fixed", "broken")
            text.append(f"| {name} | " + " | ".join(cell(stats[name, label], binary) for label in labels) + " |")
        tests = []
        for name, column, _, group in measures:
            reference = reference_answer if group == "answer" else reference_context
            for label in labels:
                if label == reference:
                    continue
                n, diff, p, r = paired_test(column_values(rows, label, column), column_values(rows, reference, column))
                if p is not None:
                    tests.append((name, label, reference, n, diff, p, r))
        adjusted = holm([t[5] for t in tests]) if tests else []
        if tests:
            text += ["", f"Paired Wilcoxon tests of {title.split('. ')[0]} (each system against its reference: {reference_answer} for the answer measures, {reference_context} for the passage measures); "
                         "difference = mean of system minus reference; r = rank-biserial correlation (+1: higher on every pair that differs); Holm p over this table.", "",
                     "| Measure | System | Reference | Pairs | Difference | r | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
            for (name, label, reference, n, diff, p, r), adj in zip(tests, adjusted, strict=True):
                fmt = lambda x: "< 0.0001" if x < 0.0001 else f"{x:.4f}"      # noqa: E731
                text.append(f"| {name} | {label} | {reference} | {n} | {diff:+.4f} | {r:+.2f} | {fmt(p)} | {fmt(adj)} |")
        text.append("")
    return "\n".join(text), long_rows


def write_outputs(out, base, rows, long_rows, tables):
    """Write the per-question rows (CSV), the statistics (CSV) and the tables (markdown) of one report; returns the three paths."""
    os.makedirs(out, exist_ok=True)
    paths = [os.path.join(out, f"{base}_per_question.csv"), os.path.join(out, f"{base}_statistics.csv"), os.path.join(out, f"{base}_tables.md")]
    fmt = lambda v: "" if v is None else (f"{v:.6f}" if isinstance(v, float) else v)      # noqa: E731
    with open(paths[0], "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows([fmt(r[c]) for c in COLUMNS] for r in rows)
    keys = ["n", "mean", "median", "mode", "sd", "q1", "q3", "iqr", "min", "max", "ci_low", "ci_high"]
    with open(paths[1], "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["table", "measure", "system", *keys])
        w.writerows([t, m, s, *[fmt(st[k]) for k in keys]] for t, m, s, st in long_rows)
    with open(paths[2], "w", encoding="utf-8", newline="\n") as f:
        f.write(tables)
    return paths


def accuracy_line(rows, labels, reference):
    """The accuracy of each system with its Wilson interval and McNemar's exact p against the reference system (a one-line check next to the tables)."""
    lines = []
    ref = column_values(rows, reference, "correct")
    for label in labels:
        values = column_values(rows, label, "correct")
        k, n = sum(values.values()), len(values)
        low, high = wilson(k, n)
        text = f"{label}: {100 * k / n:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"
        if label != reference:
            gain = sum(values[i] and not ref[i] for i in values)
            lose = sum(ref[i] and not values[i] for i in values)
            text += f", McNemar p {mcnemar_exact(gain, lose):.4f} against {reference} (gained {gain}, lost {lose})"
        lines.append(text)
    return "\n".join(lines)


def metrics_report_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main metrics-report", description="Semantic similarity, context relevance and the other measures of one model's systems side by "
                                 "side: mean, median, mode, spread, paired tests; per-question rows kept (free, no model call; cosine needs the laptop).")
    ap.add_argument("--model", required=True, choices=sorted(SHORT.values()), help="the model's short name in the run folders")
    ap.add_argument("--k", type=int, default=32, help="k of RAG², hybrid and the merge (default 32, the best k)")
    ap.add_argument("--standard-k", type=int, default=1, help="k of the standard RAG (default 1)")
    ap.add_argument("--lexical-only", action="store_true", help="no embeddings: only the Jaccard, Jaro-Winkler and counting measures (every cosine empty)")
    ap.add_argument("--skip-passages", action="store_true", help="do not read the corpus files: the measures of the passages (Table B) stay empty (a quick check of the others)")
    ap.add_argument("--batch-size", type=int, default=64, help="texts encoded together")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", choices=("validation", "train"), help="validation (default); test is never read here")
    ap.add_argument("--out", default="results/metrics", help="where the tables and the per-question rows are written (default results/metrics)")
    ap.add_argument("--cache", default="data/processed/semantic", help="where the embeddings are kept so that a stopped run resumes (git-ignored)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    if a.k < 1 or a.standard_k < 1 or a.batch_size < 1:
        raise SystemExit("--k, --standard-k and --batch-size must be at least 1")
    log = get_logger("metrics-report")
    short = a.model
    layout = [("No retrieval", "no_retrieval", short), (f"Standard RAG (k = {a.standard_k})", "standard", f"{short}_standard_k{a.standard_k}"),
              (f"RAG² (k = {a.k})", "baseline", f"{short}_rag2_k{a.k}"), (f"Hybrid (k = {a.k})", "proposed", f"{short}_hybrid_k{a.k}"), (f"Merge (k = {a.k})", "proposed", f"{short}_merge_k{a.k}")]
    questions = load_questions(a.data, a.dataset, a.split)
    systems = {}
    for label, system, name in layout:
        folder = os.path.join(a.results, system, a.dataset, a.split, name)
        if not os.path.isdir(folder):
            raise SystemExit(f"{folder} is not there")
        _, status, predictions = load_run(folder)
        if status != "complete":
            raise SystemExit(f"{folder}: the run is {status}; finish it first")
        systems[label] = reread(predictions, questions, "study")
    labels = [label for label, _, _ in layout]
    wanted = {i for predictions in systems.values() for p in predictions.values() for i in (p.get("context_ids") or [])}
    passages = load_passages(a.data, wanted) if wanted and not a.skip_passages else {}
    vectors = None
    if not a.lexical_only:
        texts = {q["question"] for q in questions} | {t for q in questions for t in q["options"].values()} | set(passages.values())
        texts |= {explanation_of(p) for predictions in systems.values() for p in predictions.values()}
        texts.discard("")
        log.info(f"{len(texts)} different texts to embed (the ones already saved in {a.cache} are not encoded again)")
        vectors = Embedder(a.cache, batch_size=a.batch_size).vectors(texts, log)
    rows = question_rows(questions, systems, labels[0], passages, vectors)
    tables, long_rows = build_tables(rows, labels, labels[0], labels[2])
    base = f"{a.dataset}_{a.split}_{a.model}" + ("_lexical" if a.lexical_only else "")
    header = f"# {a.model}: {a.dataset} {a.split}, {len(questions)} questions\n\n" + accuracy_line(rows, labels, labels[0]).replace("\n", "  \n") + "\n\n"
    paths = write_outputs(a.out, base, rows, long_rows, header + tables)
    print(header + tables)
    print("written: " + ", ".join(paths))
    return 0
