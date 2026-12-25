"""The evaluation protocol (multiple-choice QA, as in the base paper, RAG², Sohn et al., NAACL 2025, whose only metric for these
sets is accuracy):
  accuracy      correct answers / all questions; an invalid answer (no readable option letter) or a refusal counts as wrong
  95% interval  Wilson's score interval (Wilson 1927, JASA 22:209-212); the questions of a set are independent
  paired test   McNemar's exact test (McNemar 1947, Psychometrika 12:153-157) on the questions only one of two runs got right
  correction    Holm's step-down correction over the comparisons tested together (Holm 1979, Scand. J. Statistics 6:65-70)
  effect size   Cohen's h of the two accuracies (Cohen 1988)
Also reported, as checks of the run rather than results: readable answers, refusals, answers cut off at the token limit, tokens and time.

A run is named <model>/<system>/<passages>, for example llama/proposed/32, llama/random-passages/32 or llama/no-retrieval (src/names.py); its folder works too.

Commands: python -m src.main evaluate <run> ...      (writes report.json next to predictions.jsonl)
          python -m src.main compare --family <name> --pair <run A> <run B> [--pair ...]
          python -m src.main evidence-check --run <run> [--run ...]   (the passages as a ranked list: Hit@1/3/5, MRR, MAP, NDCG)
          python -m src.main answer-similarity --run <run> [--run ...]   (the supervisor's cosine similarity of the reply to the right option; median, mean, Wilcoxon)
          python -m src.main measures --model llama|mistral|gpt   (does retrieval help or hurt: Cohen's h, McNemar with Holm, answers fixed and broken, cost)
          python -m src.main show-answer ...   (one question with each run's answer and passages)
Retrieval measures and answer measures are kept apart: the first judge the passages, the second the answer. The metrics are in
src/evaluation/metrics.py, the tests and intervals in src/evaluation/statistics.py.
"""

import argparse
import os
import re
from statistics import median

from src.data.preprocessing import DATASETS, load_questions, question_file
from src.evaluation.metrics import correct_by_id, dollars, names_option, passage_ranking, reply_similarity, report, usable_for_mention
from src.evaluation.statistics import cohens_h, holm, mcnemar_exact, wilcoxon_signed_rank, wilson
from src.models.model import SHORT
from src.names import NO_RETRIEVAL, find_run, run_label, run_path
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import find_by_hash
from src.runs import STUDY_RULE, parse_answer
from src.utils import get_logger, read_json, read_jsonl, text_sha256, update_json, write_json, write_text

def split_folder(split, results="results"):
    """Where the tables of a split are kept: results/<split>. Each model's measures.json goes into its model folder; measures.md, evidence.json and
    similarity.json serve both models and stay here."""
    return os.path.join(results, split)


def put_section(path, model, text):
    """Writes one model's part of measures.md and keeps the other models' parts. A part starts with the heading "# <model>:"."""
    parts = {}
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for part in re.split(r"(?m)^(?=# )", f.read()):
                if part.strip():
                    parts[part[2:].split(":", 1)[0]] = part.strip()
    parts[model] = text.strip()
    write_text(path, "\n\n".join(parts[name] for name in sorted(parts)) + "\n")


def load_run(folder):
    """(settings, status, {id: prediction}) of a run folder; stops when an id is answered twice."""
    info = read_json(os.path.join(folder, "run.json"))
    predictions = {}
    for p in read_jsonl(os.path.join(folder, "predictions.jsonl")):
        if p["id"] in predictions:
            raise SystemExit(f"{folder}: {p['id']} is answered twice")
        predictions[p["id"]] = p
    return info["settings"], info["status"], predictions


def reread(predictions, questions):
    """The predictions with the answer letter read again from each saved reply by the study's one rule; the files on disk stay as they are. A record without its
    saved reply keeps the letter it has."""
    options = {q["id"]: list(q["options"]) for q in questions}
    out = {}
    for i, p in predictions.items():
        pred = parse_answer(p["raw_output"], options[i]) if i in options and "raw_output" in p else p.get("pred")
        out[i] = {**p, "pred": pred, "valid": pred is not None}
    return out


def load_runs_on_same_questions(folders, data):
    """(questions, [(folder, settings, predictions)]) of finished runs that all answered the same, unchanged question file; stops with a plain
    message when a run is not complete, a run is on other questions, or the question file changed after the runs."""
    runs = []
    for folder in folders:
        settings, status, predictions = load_run(folder)
        if status != "complete":
            raise SystemExit(f"{folder}: the run is {status}; finish it first")
        runs.append((folder, settings, predictions))
    first = runs[0][1]
    for folder, settings, _ in runs:
        if (settings["dataset"], settings["split"], settings["questions_sha256"]) != (first["dataset"], first["split"], first["questions_sha256"]):
            raise SystemExit(f"{folder} is not on the same questions as {runs[0][0]}")
    questions = load_questions(data, first["dataset"], first["split"])
    if text_sha256(question_file(data, first["dataset"], first["split"])) != first["questions_sha256"]:
        raise SystemExit("the question file changed after the runs")
    return questions, runs


def evaluate_folder(folder, data="data", allow_incomplete=False):
    settings, status, predictions = load_run(folder)
    if settings.get("system") == "subqueries":
        raise SystemExit(f"{folder} holds sub-queries, not answers: it is not scored (score the runs that used its searches)")
    if status != "complete" and not allow_incomplete:
        raise SystemExit(f"{folder}: the run is {status}; finish it first (or use --allow-incomplete for a format check)")
    questions = load_questions(data, settings["dataset"], settings["split"])
    qpath = question_file(data, settings["dataset"], settings["split"])
    if text_sha256(qpath) != settings["questions_sha256"]:
        raise SystemExit(f"{folder}: the question file changed after the run")
    unknown = set(predictions) - {q["id"] for q in questions}
    if unknown:
        raise SystemExit(f"{folder}: {len(unknown)} answers belong to no question of {settings['dataset']}")
    partial = status != "complete"                      # a stopped run (a --limit check) is scored on its own answers, never on all questions
    if partial:
        questions = [q for q in questions if q["id"] in predictions]
    result = {"run": settings, "status": status, "partial_run": partial, "answer_rule": STUDY_RULE,
              **report(questions, reread(predictions, questions))}
    write_json(os.path.join(folder, "report.json"), result)
    return result


def evaluate_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main evaluate", description="Accuracy with its 95% interval and the checks of "
                                 "each run; writes report.json into the run folder.")
    ap.add_argument("runs", nargs="+", type=find_run, help="runs, e.g. llama/standard/32 or llama/no-retrieval")
    ap.add_argument("--data", default="data")
    ap.add_argument("--allow-incomplete", action="store_true", help="also report a run that is not finished (a format check)")
    a = ap.parse_args(argv)
    log = get_logger("evaluate")
    for folder in a.runs:
        r = evaluate_folder(folder, a.data, a.allow_incomplete)
        lo, hi = r["accuracy_95ci_wilson"]
        note = " PARTIAL RUN: a check of the pipeline, not a result;" if r["partial_run"] else ""
        log.info(f"{run_label(folder)}:{note} accuracy {100 * r['accuracy']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] of {r['questions']}; "
                 f"readable {r['readable_answers']}/{r['answered']}; "
                 f"refusals {r['refusals']}, cut off {r['truncated']}; "
                 + (f"passages per question {r['passages_per_question']}, without any {r['questions_without_passages']}; " if r["passages_per_question"] is not None else "")
                 + f"tokens {r['tokens_in']} in, {r['tokens_out']} out")
    return 0


def compare_pairs(pairs, data="data", allow_incomplete=False):
    """Each pair (A, B) of complete runs on the same, unchanged questions: accuracy of each, the difference A minus B, the questions only one got
    right, McNemar's exact p and Holm's p over all the pairs given. With allow_incomplete (a check of the pipeline on a few questions) stopped
    runs are accepted and compared on the questions both answered; such rows say "partial": true."""
    rows, runs = [], {}
    for folder in {f for pair in pairs for f in pair}:                         # one run is usually in several pairs: read once
        runs[folder] = load_run(folder)
    for a_folder, b_folder in pairs:
        (sa, ta, pa), (sb, tb, pb) = runs[a_folder], runs[b_folder]
        if (sa["dataset"], sa["split"], sa["questions_sha256"]) != (sb["dataset"], sb["split"], sb["questions_sha256"]):
            raise SystemExit(f"{a_folder} and {b_folder} are not on the same questions")
        partial = ta != "complete" or tb != "complete"
        if partial and not allow_incomplete:
            raise SystemExit(f"{a_folder} or {b_folder} is not complete")
        questions = load_questions(data, sa["dataset"], sa["split"])
        if partial:
            questions = [q for q in questions if q["id"] in pa and q["id"] in pb]
        if text_sha256(question_file(data, sa["dataset"], sa["split"])) != sa["questions_sha256"]:
            raise SystemExit(f"{a_folder} and {b_folder}: the question file changed after the runs")
        ra, rb = (correct_by_id(questions, reread(p, questions)) for p in (pa, pb))
        only_a = sum(1 for i in ra if ra[i] and not rb[i])
        only_b = sum(1 for i in ra if rb[i] and not ra[i])
        n = len(questions)
        if not n:
            raise SystemExit(f"{a_folder} and {b_folder} have no answered question in common")
        rows.append({"a": os.path.normpath(a_folder).replace("\\", "/"), "b": os.path.normpath(b_folder).replace("\\", "/"), "dataset": sa["dataset"], "split": sa["split"],
                     "questions": n, "partial": partial,
                     "accuracy_a": round(sum(ra.values()) / n, 6), "accuracy_b": round(sum(rb.values()) / n, 6),
                     "difference": round((sum(ra.values()) - sum(rb.values())) / n, 6),
                     "cohens_h": round(cohens_h(sum(ra.values()) / n, sum(rb.values()) / n), 6), "only_a_right": only_a,
                     "only_b_right": only_b, "p_mcnemar": round(mcnemar_exact(only_a, only_b), 6)})
    for row, adjusted in zip(rows, holm([r["p_mcnemar"] for r in rows]), strict=True):
        row["p_holm"] = round(adjusted, 6)
    return rows


def comparisons_file(rows):
    """Where a family of pairs is saved: one file per split, so that the final test comparisons never replace a family of the validation split."""
    splits = {(r["dataset"], r["split"]) for r in rows}
    if len(splits) > 1:
        raise SystemExit("the pairs are on different question sets or splits: compare each split on its own")
    dataset, split = splits.pop()
    return os.path.join("results", split, "comparisons.json")


def compare_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main compare", description="Paired comparisons of runs on the same questions "
                                 "(McNemar's exact test, Holm over all pairs given together).")
    ap.add_argument("--pair", nargs=2, type=find_run, action="append", required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out", help="the JSON file to add to (default results/<split>/comparisons.json)")
    ap.add_argument("--family", required=True, help="the name of this set of pairs in the --out file; the file holds several families, each is Holm-corrected "
                    "on its own, and giving a name again replaces that family only")
    ap.add_argument("--data", default="data")
    ap.add_argument("--allow-incomplete", action="store_true", help="also compare stopped runs, on the questions both answered (a check of the pipeline: shown, and saved only with --out)")
    a = ap.parse_args(argv)
    log = get_logger("compare")
    rows = compare_pairs(a.pair, a.data, a.allow_incomplete)
    out = a.out or comparisons_file(rows)
    for r in rows:
        log.info(f"{run_label(r['a'])}  minus  {run_label(r['b'])}: {100 * r['difference']:+.1f} points, Cohen's h {r['cohens_h']:+.3f}; only the first right {r['only_a_right']}, "
                 f"only the second right {r['only_b_right']}; p {r['p_mcnemar']:.4f}, Holm {r['p_holm']:.4f}")
    if any(r["partial"] for r in rows) and not a.out:
        log.info("not saved: a run is not finished")
        return 0
    saved = read_json(out) if os.path.isfile(out) else {"families": {}}
    if "families" not in saved:
        raise SystemExit(f"{out} is not a file of families (the old format with one list of pairs): make a new file")
    saved["families"][a.family] = {"method": "McNemar's exact test over questions; Holm over the pairs of this family", "answer_rule": STUDY_RULE, "pairs": rows}
    write_json(out, saved)
    log.info(f"saved as {a.family} in {out}")
    return 0


# ---- retrieval check: does a saved search bring passages that name the correct option? (no model call; MedQA has no relevance labels)


def keep_figures(out, kind, settings, folder, figures):
    """Saves the figures of one run in <out>/<kind>.json (out: results/<split> unless given), under the run's folder; the other runs of the file stay."""
    update_json(os.path.join(out or split_folder(settings["split"]), f"{kind}.json"), os.path.normpath(folder).replace("\\", "/"), figures)


def evidence_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main evidence-check", description="How good are the passages a finished run was given? "
                                 "Hit@1/3/5, MRR, MAP and NDCG, where a passage is relevant when it names the right option (free, no model call; "
                                 "the corpus files are needed).")
    ap.add_argument("--run", type=find_run, action="append", required=True, help="a finished answer run with passages (standard or proposed); repeat for several")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", help="the folder of evidence.json, which keeps the figures of each run (default results/<split>)")
    a = ap.parse_args(argv)
    log = get_logger("evidence-check")
    questions, loaded = load_runs_on_same_questions(a.run, a.data)
    contexts = [(folder, {i: p["context_ids"] for i, p in predictions.items() if "context_ids" in p}) for folder, _, predictions in loaded]
    for folder, ctx in contexts:
        if not ctx:
            raise SystemExit(f"{folder} has no passages in its answers: it is a run without retrieval")
    passages = load_passages(a.data, {i for _, ctx in contexts for ids in ctx.values() for i in ids})
    usable = {q["id"] for q in questions if usable_for_mention(q)}
    log.info(f"{loaded[0][1]['dataset']} {loaded[0][1]['split']}: {len(usable)} of {len(questions)} questions have short options and can be checked")
    print(f"{'run':62} {'checked':>7} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6} {'MAP':>6} {'NDCG':>6}")
    for folder, ctx in contexts:
        checked = usable & set(ctx)
        f = passage_ranking(questions, ctx, passages, checked)
        cells = " ".join(f"{f[name]:>6.3f}" for name in ("hit@1", "hit@3", "hit@5", "reciprocal_rank", "average_precision", "ndcg")) if f else ""
        print(f"{run_label(folder):62} {len(checked):>7} {cells}")
        keep_figures(a.out, "evidence", loaded[0][1], folder, {"checked": len(checked), **{name: round(value, 6) for name, value in f.items()}})
    return 0


# ---- the supervisor's answer similarity with embeddings (cosine)
def load_text_encoder():
    """A function from texts to vectors: BGE-small (the general-purpose encoder of the supervisor's hybrid), local and free; it needs torch,
    so it runs on the laptop. The supervisor's paper uses OpenAI's text-embedding-3-small, a paid service: the cosine values are therefore
    close to theirs in kind but not the same numbers."""
    import struct

    from src.models.embeddings import BGESmall
    encoder = BGESmall("article")

    def encode(texts):
        raw = encoder.encode(list(texts))
        values = struct.unpack(f"<{len(raw) // 2}e", raw)                   # float16 vectors of BGESmall.dim numbers each
        return [values[i * BGESmall.dim:(i + 1) * BGESmall.dim] for i in range(len(texts))]
    return encode


def answer_similarity_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main answer-similarity", description="The supervisor's answer measure (Aziz et al. 2026, Table 6): the cosine "
                                 "similarity (BGE-small embeddings) of the model's whole reply to the text of the right option, as median and mean over the questions, and the "
                                 "Wilcoxon signed-rank test of the per-question values against the first run (free; needs torch, so the laptop). Only cosine: the paper itself "
                                 "leaves Jaccard and Jaro-Winkler out of its interpretation (Section 4.1).")
    ap.add_argument("--run", type=find_run, action="append", required=True, help="a finished answer run; repeat for several, the first is the reference of the tests")
    ap.add_argument("--batch-size", type=int, default=64, help="texts encoded together")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", help="the folder of similarity.json, which keeps the figures of each run (default results/<split>)")
    a = ap.parse_args(argv)
    questions, runs = load_runs_on_same_questions(a.run, a.data)
    answers = [(folder, reread(predictions, questions)) for folder, _, predictions in runs]
    texts = sorted({t for q in questions for t in q["options"].values()} | {(p.get("raw_output") or "").strip() for _, preds in answers for p in preds.values()} - {""})
    encode, vectors = load_text_encoder(), {}
    for start in range(0, len(texts), a.batch_size):
        batch = texts[start:start + a.batch_size]
        vectors.update(zip(batch, encode(batch), strict=True))
    print(f"{'run':62} {'median':>8} {'mean':>8}      (cosine of the whole reply to the right option's text; an empty reply counts 0)")
    first = None
    for (folder, preds), (_, settings, _) in zip(answers, runs, strict=True):
        values = reply_similarity(questions, preds, vectors)
        figures = {"questions": len(values), "median": round(median(values), 6), "mean": round(sum(values) / len(values), 6)}
        print(f"{run_label(folder):62} {100 * median(values):>7.2f}% {100 * sum(values) / len(values):>7.2f}%")
        if first is None:
            first = values
        else:
            plus, minus, n, p = wilcoxon_signed_rank(values, first)
            figures["wilcoxon"] = {"against": os.path.normpath(answers[0][0]).replace("\\", "/"), "questions_that_differ": n, "w_plus": plus, "w_minus": minus, "p": p}
            print(f"    Wilcoxon signed-rank against {run_label(answers[0][0])}: {n} questions differ, W+ {plus:.1f}, W- {minus:.1f}, p {p:.4f}")
        keep_figures(a.out, "similarity", settings, folder, figures)
    return 0


# ===== show-answer ==============================

# Show whole answers: a question, the options, the right answer, what each run answered and explained, and the passages it was given (free, no model call; the
# corpus files are needed for the passage texts, so it runs on the laptop).
#
#   python -m src.main show-answer --run <run folder> [--run ...] --id <question id> [--id ...] [--passages 16] [--words 60] [--tail 700] [--data data]
#
# For each question: the text, the options, the right letter; for each run the letter, whether it is right, the last `--tail` characters of its saved reply (the
# end of the model's step-by-step explanation) and the first `--passages` passages it was given, each cut to `--words` words and marked with the options whose
# text it contains (a string test, for options of at most four words; "n/a" when an option is longer, then it says nothing; and it never says whether the passage supports the option). The runs must be
# finished and on the same questions. Used for the examples of the write-up.

def option_marks(question, text):
    """The letters of the options whose text the passage contains ("-" when none; "n/a" for a question whose options are too long for the string test:
    then the mark says nothing about the passage)."""
    if not usable_for_mention(question):
        return "n/a"
    return "".join(letter for letter, option in question["options"].items() if names_option(text, option)) or "-"


def show_answer_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main show-answer", description="A question with the answer, the end of the explanation and the passages of each "
                                 "finished run (free, no model call; the corpus files are needed).")
    ap.add_argument("--run", type=find_run, action="append", required=True, help="a finished run folder; repeat for several (they must be on the same questions)")
    ap.add_argument("--id", action="append", required=True, help="a question id, for example medqa-validation-00162; repeat for several")
    ap.add_argument("--passages", type=int, default=16, help="passages shown for each run (default 16)")
    ap.add_argument("--words", type=int, default=60, help="words shown of each passage (default 60)")
    ap.add_argument("--tail", type=int, default=700, help="characters shown of the end of each reply (default 700)")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    if a.passages < 0 or a.words < 1 or a.tail < 1:
        raise SystemExit("--passages and --tail must not be negative and --words must be at least 1")
    questions, runs = load_runs_on_same_questions(a.run, a.data)
    by_id = {q["id"]: q for q in questions}
    unknown = [i for i in a.id if i not in by_id]
    if unknown:
        raise SystemExit(f"not a question of these runs: {', '.join(unknown)}")
    studied = [(folder, predictions, reread(predictions, questions)) for folder, _, predictions in runs]
    wanted = {c for i in a.id for _, predictions, _ in studied for c in (predictions.get(i) or {}).get("context_ids", [])[:a.passages]}
    passages = load_passages(a.data, wanted) if wanted else {}
    for qid in a.id:
        q = by_id[qid]
        print("=" * 100)
        print(f"{qid} | right answer: {q['answer']}")
        print(f"Question: {q['question']}")
        print("Options: " + " | ".join(f"{letter}. {text}" for letter, text in q["options"].items()))
        for folder, predictions, answers in studied:
            raw = predictions.get(qid) or {}
            letter = (answers.get(qid) or {}).get("pred")
            print(f"--- {run_label(folder)}: answered {letter or 'nothing readable'} ({'right' if letter == q['answer'] else 'wrong'})")
            print(f"    the end of its reply: ...{(raw.get('raw_output') or '').strip()[-a.tail:]}")
            for number, chunk in enumerate(raw.get("context_ids", [])[:a.passages], start=1):
                text = passages[chunk]
                words = text.split()
                print(f"    [{number}] {chunk} | names option(s): {option_marks(q, text)} | {' '.join(words[:a.words])}{' ...' if len(words) > a.words else ''}")
    return 0


# ===== measures: does retrieval help or hurt? (the researcher, 2026-12-19; fixed rules on the saved answers, no judge model) ============================================
# Per pair of systems, on the same questions: the accuracies and their difference in points, Cohen's h (the standard effect size of two proportions: 0.2 small, 0.5 medium,
# 0.8 large), the exact McNemar p with Holm's correction over the pairs, and the two cells of the McNemar table that say how: "fixed" (wrong without retrieval, right with it)
# and "broken" (right without it, wrong with it), as shares: the help rate (of the answers wrong without retrieval, the share fixed) and the harm rate (of the answers right
# without it, the share broken; "negative flips" in the literature on retrieval that hurts). Cost: dollars per 1,000 questions and per 1,000 correct answers.
def prerequisite_dollars(settings, model, results):
    """The dollars of the model calls that a retrieval run needed before its answer call: the closed-book reasoning (a no_retrieval run) and the Step-Down sub-queries (a subqueries
    run). The retrieval record of the run names them by SHA-256; a run without retrieval (no retrieval, the standard RAG, the control) needs none."""
    record, total = settings.get("retrieval") or {}, 0.0
    for key in ("rationales_sha256", "subqueries_sha256"):
        path = find_by_hash(record.get(key), results)
        if path:
            total += dollars({p["id"]: p for p in read_jsonl(path)}, model)
    return total


def paired_measures(questions, reference, system):
    """The measures of `system` against `reference` (two {id: prediction} dicts read with the study's rule) on the same questions."""
    right = lambda preds, q: (preds.get(q["id"]) or {}).get("pred") == q["answer"]      # noqa: E731
    both = only_a = only_b = neither = 0
    for q in questions:
        a, b = right(system, q), right(reference, q)
        both, only_a, only_b, neither = both + (a and b), only_a + (a and not b), only_b + (b and not a), neither + (not a and not b)
    n = len(questions)
    p1, p2 = (both + only_a) / n, (both + only_b) / n
    wrong_ref, right_ref = only_a + neither, both + only_b
    return {"n": n, "accuracy": p1, "reference_accuracy": p2, "difference": p1 - p2, "cohens_h": cohens_h(p1, p2), "mcnemar_p": mcnemar_exact(only_a, only_b),
            "fixed": only_a, "broken": only_b,
            "help_rate": [only_a / wrong_ref if wrong_ref else None, wilson(only_a, wrong_ref) if wrong_ref else [None, None]],
            "harm_rate": [only_b / right_ref if right_ref else None, wilson(only_b, right_ref) if right_ref else [None, None]]}


def percent(value, signed=False):
    return "-" if value is None else f"{100 * value:+.1f}" if signed else f"{100 * value:.1f}"


def measures_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main measures", description="Does retrieval help or hurt, and what does it cost? Effect size, McNemar with Holm, "
                                 "answers fixed and broken, cost per correct answer, by fixed rules on the saved answers. Free.")
    ap.add_argument("--model", required=True, choices=sorted(SHORT.values()))
    ap.add_argument("--k", type=int, default=32, help="k of the proposed RAG (default 32)")
    ap.add_argument("--standard-k", type=int, help="k of the standard RAG (default: the same as --k: both systems are read at the same k)")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS))
    ap.add_argument("--split", default="validation", choices=("validation", "test"))
    ap.add_argument("--out", help="the folder of measures.md and <model>/measures.json (default results/<split>)")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    log = get_logger("measures")
    full = next(m for m, s in SHORT.items() if s == a.model)
    a.standard_k = a.standard_k or a.k
    layout = [("No retrieval", run_path(a.model, NO_RETRIEVAL)), (f"Standard RAG (k = {a.standard_k})", run_path(a.model, "standard", a.standard_k)),
              (f"Proposed RAG (k = {a.k})", run_path(a.model, "proposed", a.k)), (f"Proposed RAG with sub-queries (k = {a.k})", run_path(a.model, "proposed-with-subqueries", a.k))]
    questions = load_questions(a.data, a.dataset, a.split)
    systems, extra = {}, {}
    for label, name in layout:
        folder = os.path.join(a.results, a.split, name)
        if os.path.isdir(folder):
            settings, status, predictions = load_run(folder)
            if status != "complete":
                raise SystemExit(f"{folder}: the run is {status}; finish it first")
            systems[label] = reread(predictions, questions)
            extra[label] = prerequisite_dollars(settings, full, a.results)
    if len(systems) < 2:
        raise SystemExit("fewer than two runs found under " + os.path.join(a.results, a.split) + ": looked for " + ", ".join(n.replace("\\", "/") for _, n in layout))
    labels = list(systems)
    reference = labels[0]
    pairs = [(label, reference) for label in labels[1:]] + [(labels[i], labels[1]) for i in range(2, len(labels))] + ([(labels[3], labels[2])] if len(labels) > 3 else [])
    rows = {f"{x} vs {y}": paired_measures(questions, systems[y], systems[x]) for x, y in pairs}
    adjusted = holm([m["mcnemar_p"] for m in rows.values()])
    for m, p in zip(rows.values(), adjusted, strict=True):
        m["holm_p"] = p
    lines = [f"# {a.model}: measures on {a.dataset} {a.split} ({len(questions)} questions)", "",
             "## Does retrieval help or hurt? (A minus B, in points unless stated)", "",
             "| A vs B | accuracy A / B | difference | Cohen's h | McNemar p | Holm p | fixed / broken | help rate | harm rate |", "|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows.items():
        lines.append(f"| {name} | {percent(m['accuracy'])} / {percent(m['reference_accuracy'])} | {percent(m['difference'], True)} | {m['cohens_h']:+.2f} | "
                     f"{m['mcnemar_p']:.4f} | {m['holm_p']:.4f} | {m['fixed']} / {m['broken']} | "
                     f"{percent(m['help_rate'][0])}% [{percent(m['help_rate'][1][0])}, {percent(m['help_rate'][1][1])}] | {percent(m['harm_rate'][0])}% [{percent(m['harm_rate'][1][0])}, {percent(m['harm_rate'][1][1])}] |")
    lines += ["", "## Is it worth the cost? (every model call is counted: the answer, the closed-book reasoning and the sub-queries)", "",
              "| System | accuracy | dollars per 1,000 questions | of it, reasoning and sub-query calls | dollars per 1,000 correct answers |", "|---|---|---|---|---|"]
    for label in labels:
        right_n = sum((systems[label].get(q["id"]) or {}).get("pred") == q["answer"] for q in questions)
        cost = dollars(systems[label], full) + extra[label]
        lines.append(f"| {label} | {percent(right_n / len(questions))}% | {1000 * cost / len(questions):.3f} | {1000 * extra[label] / len(questions):.3f} | "
                     + (f"{1000 * cost / right_n:.2f}" if right_n else "-") + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    out = a.out or split_folder(a.split, a.results)
    os.makedirs(os.path.join(out, a.model), exist_ok=True)
    put_section(os.path.join(out, "measures.md"), a.model, text)
    write_json(os.path.join(out, a.model, "measures.json"), {"systems": labels, "pairs": rows,
                                "cost": {label: {"dollars": dollars(systems[label], full) + extra[label], "extra_calls_dollars": extra[label]} for label in labels}})
    log.info(f"written: {os.path.join(out, a.model, 'measures.json')} and {os.path.join(out, 'measures.md')}")
    return 0
