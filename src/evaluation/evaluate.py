"""The evaluation protocol (multiple-choice QA, as in the base paper, RAG², Sohn et al., NAACL 2025, whose only metric for these
sets is accuracy):
  accuracy      correct answers / all questions; an invalid answer (no readable option letter) or a refusal counts as wrong
  95% interval  Wilson's score interval (Wilson 1927, JASA 22:209-212); the questions of a set are independent
  paired test   McNemar's exact test (McNemar 1947, Psychometrika 12:153-157) on the questions only one of two runs got right
  correction    Holm's step-down correction over the comparisons tested together (Holm 1979, Scand. J. Statistics 6:65-70)
Also reported, as checks of the run rather than results: readable answers, refusals, answers cut off at the token limit, the
letters chosen against the true letters (a model that prefers one letter shows here) and the accuracy of always giving the most
frequent letter (the level to beat), tokens and time.

Commands: python -m src.main evaluate <run folder> ...      (writes report.json next to predictions.jsonl)
          python -m src.main compare --pair <run A> <run B> [--pair ...] --out results/comparisons/<name>.json
"""
import argparse
import os
from collections import Counter

from src import runner
from src.data.preprocessing import load_questions, question_file
from src.evaluation.metrics import holm, mcnemar_exact, wilson
from src.utils import get_logger, read_json, read_jsonl, text_sha256, write_json


def load_run(folder):
    """(settings, status, {id: prediction}) of a run folder; stops when an id is answered twice."""
    info = read_json(os.path.join(folder, "run.json"))
    predictions = {}
    for p in read_jsonl(os.path.join(folder, "predictions.jsonl")):
        if p["id"] in predictions:
            raise SystemExit(f"{folder}: {p['id']} is answered twice")
        predictions[p["id"]] = p
    return info["settings"], info["status"], predictions


def resolve_rule(rule):
    """The answer rule to read with: "study" is the one rule of the whole study (runner.STUDY_RULE), another name is a rule of
    runner.ANSWER_RULES, "recorded" the letters each run saved when it was made."""
    return runner.STUDY_RULE if rule == "study" else rule


def reread(predictions, questions, rule):
    """The predictions with the answer letter read again from each saved reply by `rule` (see resolve_rule); the files on disk stay as they
    are. "recorded" keeps the letters saved by the run."""
    rule = resolve_rule(rule)
    if rule == "recorded":
        return predictions
    options = {q["id"]: list(q["options"]) for q in questions}
    out = {}
    for i, p in predictions.items():
        reread_it = i in options and "raw_output" in p          # a record without its saved reply keeps the letter it has
        pred = runner.ANSWER_RULES[rule](p["raw_output"] or "", options[i]) if reread_it else p.get("pred")
        out[i] = {**p, "pred": pred, "valid": pred is not None}
    return out


def correct_by_id(questions, predictions):
    """{id: True/False} for every question; a question without an answer counts as wrong."""
    return {q["id"]: (predictions.get(q["id"]) or {}).get("pred") == q["answer"] for q in questions}


def report(questions, predictions):
    """The numbers of one run on one set."""
    right = correct_by_id(questions, predictions)
    n, k = len(questions), sum(right.values())
    answered = [predictions[q["id"]] for q in questions if q["id"] in predictions]
    refused = sum(1 for p in answered if str(p.get("finish_reason") or "").startswith(("refused", "refusal")))
    contexts = [p["context_ids"] for p in answered if "context_ids" in p]            # RAG runs: the passages each answer was given
    tokens_in = [p["tokens_in"] for p in answered if p.get("tokens_in") is not None]
    tokens_out = [p["tokens_out"] for p in answered if p.get("tokens_out") is not None]
    return {"questions": n, "answered": len(answered), "correct": k, "accuracy": round(k / n, 4) if n else None,
            "accuracy_95ci_wilson": wilson(k, n),
            "readable_answers": sum(1 for p in answered if p.get("pred") is not None),
            "invalid_answers": sum(1 for p in answered if p.get("pred") is None) + (n - len(answered)),
            "refusals": refused,
            "truncated": sum(1 for p in answered if p.get("finish_reason") == "length"),
            "letters_chosen": dict(sorted(Counter(p["pred"] for p in answered if p.get("pred")).items())),
            "letters_true": dict(sorted(Counter(q["answer"] for q in questions).items())),
            "majority_letter_accuracy": round(max(Counter(q["answer"] for q in questions).values()) / n, 4) if n else None,
            "passages_per_question": round(sum(len(c) for c in contexts) / len(contexts), 3) if contexts else None,
            "questions_without_passages": sum(1 for c in contexts if not c) if contexts else None,
            "tokens_in": sum(tokens_in), "tokens_out": sum(tokens_out),
            "mean_seconds": round(sum(p.get("seconds") or 0 for p in answered) / len(answered), 2) if answered else None}


def evaluate_folder(folder, data="data", allow_incomplete=False, answer_rule="study"):
    settings, status, predictions = load_run(folder)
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
    result = {"run": settings, "status": status, "partial_run": partial, "answer_rule": resolve_rule(answer_rule),
              **report(questions, reread(predictions, questions, answer_rule))}
    if answer_rule == "study":                          # only the reading by the study's rule is the report of the run; others are only shown
        write_json(os.path.join(folder, "report.json"), result)
    return result


def evaluate_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main evaluate", description="Accuracy with its 95% interval and the checks of "
                                 "each run; writes report.json into the run folder.")
    ap.add_argument("runs", nargs="+", help="run folders, e.g. results/standard/medqa/validation/llama-3.1-8b-instruct__medcpt-k1")
    ap.add_argument("--data", default="data")
    ap.add_argument("--allow-incomplete", action="store_true", help="also report a run that is not finished (a format check)")
    ap.add_argument("--answer-rule", default="study", choices=["study", "recorded", *sorted(runner.ANSWER_RULES)],
                    help="study (default): the study's one rule, applied to every run (written to report.json); recorded: the letters the "
                         "run saved; another name: read every saved reply with that rule (shown only, nothing is written)")
    a = ap.parse_args(argv)
    log = get_logger("evaluate")
    for folder in a.runs:
        r = evaluate_folder(folder, a.data, a.allow_incomplete, a.answer_rule)
        lo, hi = r["accuracy_95ci_wilson"]
        rule = r["answer_rule"]
        note = " PARTIAL RUN: a check of the pipeline, not a result;" if r["partial_run"] else ""
        log.info(f"{folder} (answer rule {rule}):{note} accuracy {100 * r['accuracy']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}] of {r['questions']}; "
                 f"readable {r['readable_answers']}/{r['answered']}; "
                 f"refusals {r['refusals']}, cut off {r['truncated']}; always the most frequent letter {100 * r['majority_letter_accuracy']:.1f}%; "
                 f"letters {r['letters_chosen']} (true {r['letters_true']}); "
                 + (f"passages per question {r['passages_per_question']}, without any {r['questions_without_passages']}; " if r["passages_per_question"] is not None else "")
                 + f"tokens {r['tokens_in']} in, {r['tokens_out']} out")
    return 0


def compare_pairs(pairs, data="data", answer_rule="study", allow_incomplete=False):
    """Each pair (A, B) of complete runs on the same, unchanged questions: accuracy of each, the difference A minus B, the questions only one got
    right, McNemar's exact p and Holm's p over all the pairs given. With allow_incomplete (a check of the pipeline on a few questions) stopped
    runs are accepted and compared on the questions both answered; such rows say "partial": true."""
    rows = []
    for a_folder, b_folder in pairs:
        (sa, ta, pa), (sb, tb, pb) = load_run(a_folder), load_run(b_folder)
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
        ra = correct_by_id(questions, reread(pa, questions, answer_rule))
        rb = correct_by_id(questions, reread(pb, questions, answer_rule))
        only_a = sum(1 for i in ra if ra[i] and not rb[i])
        only_b = sum(1 for i in ra if rb[i] and not ra[i])
        n = len(questions)
        if not n:
            raise SystemExit(f"{a_folder} and {b_folder} have no answered question in common")
        rows.append({"a": a_folder.replace("\\", "/"), "b": b_folder.replace("\\", "/"), "dataset": sa["dataset"], "split": sa["split"],
                     "questions": n, "partial": partial,
                     "accuracy_a": round(sum(ra.values()) / n, 4), "accuracy_b": round(sum(rb.values()) / n, 4),
                     "difference": round((sum(ra.values()) - sum(rb.values())) / n, 4), "only_a_right": only_a,
                     "only_b_right": only_b, "p_mcnemar": round(mcnemar_exact(only_a, only_b), 6)})
    for row, adjusted in zip(rows, holm([r["p_mcnemar"] for r in rows]), strict=True):
        row["p_holm"] = round(adjusted, 6)
    return rows


def compare_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main compare", description="Paired comparisons of runs on the same questions "
                                 "(McNemar's exact test, Holm over all pairs given together).")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out", required=True, help="the JSON file to write, e.g. results/comparisons/standard_vs_no_retrieval.json")
    ap.add_argument("--data", default="data")
    ap.add_argument("--allow-incomplete", action="store_true", help="also compare stopped runs, on the questions both answered (a check of the pipeline)")
    ap.add_argument("--answer-rule", default="study", choices=["study", "recorded", *sorted(runner.ANSWER_RULES)],
                    help="study (default): the study's one rule for both runs; recorded: the letters the runs saved; another name: that rule")
    a = ap.parse_args(argv)
    log = get_logger("compare")
    rows = compare_pairs(a.pair, a.data, a.answer_rule, a.allow_incomplete)
    write_json(a.out, {"method": "McNemar's exact test over questions; Holm over the pairs of this file", "answer_rule": resolve_rule(a.answer_rule),
                       "pairs": rows})
    for r in rows:
        log.info(f"{r['a']} minus {r['b']} ({r['dataset']}): {100 * r['difference']:+.1f} points; only A right {r['only_a_right']}, "
                 f"only B right {r['only_b_right']}; p {r['p_mcnemar']:.4f}, Holm {r['p_holm']:.4f}")
    return 0
