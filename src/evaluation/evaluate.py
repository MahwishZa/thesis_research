"""The evaluation protocol (multiple-choice QA, as in the base paper, RAG², Sohn et al., NAACL 2025, whose only metric for these
sets is accuracy):
  accuracy      correct answers / all questions; an invalid answer (no readable option letter) or a refusal counts as wrong
  95% interval  Wilson's score interval (Wilson 1927, JASA 22:209-212); the questions of a set are independent
  paired test   McNemar's exact test (McNemar 1947, Psychometrika 12:153-157) on the questions only one of two runs got right
  difference    its 95% interval by Newcombe's method for paired proportions (Newcombe 1998, Statistics in Medicine 17:2635-2650, method 10)
  correction    Holm's step-down correction over the comparisons tested together (Holm 1979, Scand. J. Statistics 6:65-70)
Also reported, as checks of the run rather than results: readable answers, refusals, answers cut off at the token limit, the
letters chosen against the true letters (a model that prefers one letter shows here) and the accuracy of always giving the most
frequent letter (the level to beat), tokens and time.

Commands: python -m src.main evaluate <run folder> ...      (writes report.json next to predictions.jsonl)
          python -m src.main compare --family <name> --pair <run A> <run B> [--pair ...] --out results/comparisons/<file>.json
          python -m src.main retrieval-check --search <method>[:<model>] [--search ...]   (how often the retrieved passages name the right option)
          python -m src.main evidence-check --run <run folder> [--run ...] --against <no_retrieval run>   (what the passages said about the option the model chose;
                                    Hit@1/3/5, MRR, MAP and NDCG of the passages, redundancy, Wilcoxon on NDCG)
          python -m src.main answer-similarity --run <run folder> [--run ...]   (the supervisor's cosine, Jaccard and Jaro-Winkler answer similarity; Wilcoxon)
Also in every report.json: accuracy by exam step (Step 1 against Steps 2 and 3), mean tokens, and the supervisor's Jaccard and Jaro-Winkler
similarity of the answer to the right option (Aziz et al. 2026, Table 6). Retrieval measures and answer measures are kept apart: the first
judge the passages, the second the answer.
"""
import argparse
import os
import random
import re
from collections import Counter
from statistics import median

from src import runner
from src.data.preprocessing import DATASETS, load_questions, question_file
from src.evaluation.metrics import (
    cosine,
    holm,
    jaccard_tokens,
    jaro_winkler,
    mcnemar_exact,
    newcombe_paired,
    ranking_figures,
    wilcoxon_signed_rank,
    wilson,
)
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import load_hits, shingles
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


def load_run_with_contexts(folder, data):
    """(questions, folder, settings, predictions, contexts) of one finished run that was given passages (`contexts`: {question id: chunk ids}); stops with a plain
    message for a run without retrieval. The preamble of the checks that read one run and its saved search."""
    questions, runs = load_runs_on_same_questions([folder], data)
    folder, settings, predictions = runs[0]
    contexts = {i: p["context_ids"] for i, p in predictions.items() if p.get("context_ids")}
    if not contexts:
        raise SystemExit(f"{folder} has no passages in its answers: it is a run without retrieval")
    return questions, folder, settings, predictions, contexts


# ---- answer similarity: the supervisor's evaluation (Aziz et al. 2026, Section 3.6 and Table 6)
GENERATED_ANSWER = ("the text of the option the model chose: the supervisor's model writes its answer as free text after 'Final Answer:', these runs end "
                    "with a letter, so the generated answer is that option's text; an unreadable answer is an empty text (similarity 0, wrong)")


def similarity_rows(questions, predictions, sim):
    """[(similarity of the generated answer to the right option, whether the option most similar to the generated answer is the right
    one)] for each question, in order. The most similar option is chosen as in the supervisor's Equation 3; a tie goes to the first option.
    The generated answer here is the chosen option's text (GENERATED_ANSWER), so the chosen option is the most similar one."""
    rows = []
    for q in questions:
        letter = (predictions.get(q["id"]) or {}).get("pred")
        text = q["options"].get(letter, "") if letter else ""
        if not text:
            rows.append((0.0, False))
            continue
        scores = {option: sim(text, option_text) for option, option_text in q["options"].items()}
        best = max(scores.values())
        rows.append((scores[q["answer"]], next(o for o, v in scores.items() if v == best) == q["answer"]))
    return rows


def similarity_summary(rows):
    """{median, mean, accuracy by selection} of similarity_rows, as the supervisor's Table 7 reports them; None for no question."""
    if not rows:
        return None
    values = [v for v, _ in rows]
    return {"median": round(median(values), 6), "mean": round(sum(values) / len(values), 6),
            "accuracy_by_selection": round(sum(1 for _, right in rows if right) / len(rows), 6)}


def report(questions, predictions):
    """The numbers of one run on one set."""
    right = correct_by_id(questions, predictions)
    n, k = len(questions), sum(right.values())
    answered = [predictions[q["id"]] for q in questions if q["id"] in predictions]
    refused = sum(1 for p in answered if str(p.get("finish_reason") or "").startswith(("refused", "refusal")))
    contexts = [p["context_ids"] for p in answered if "context_ids" in p]            # RAG runs: the passages each answer was given
    tokens_in = [p["tokens_in"] for p in answered if p.get("tokens_in") is not None]
    tokens_out = [p["tokens_out"] for p in answered if p.get("tokens_out") is not None]
    per_question = [p["tokens_in"] + p["tokens_out"] for p in answered if p.get("tokens_in") is not None and p.get("tokens_out") is not None]
    seconds = [p["seconds"] for p in answered if p.get("seconds") is not None]
    return {"questions": n, "answered": len(answered), "correct": k, "accuracy": round(k / n, 6) if n else None,
            "accuracy_95ci_wilson": wilson(k, n),
            "readable_answers": sum(1 for p in answered if p.get("pred") is not None),
            "invalid_answers": sum(1 for p in answered if p.get("pred") is None) + (n - len(answered)),
            "refusals": refused,
            "truncated": sum(1 for p in answered if p.get("finish_reason") == "length"),
            "letters_chosen": dict(sorted(Counter(p["pred"] for p in answered if p.get("pred")).items())),
            "letters_true": dict(sorted(Counter(q["answer"] for q in questions).items())),
            "majority_letter_accuracy": round(max(Counter(q["answer"] for q in questions).values()) / n, 6) if n else None,
            "passages_per_question": round(sum(len(c) for c in contexts) / len(contexts), 3) if contexts else None,
            "questions_without_passages": sum(1 for c in contexts if not c) if contexts else None,
            "tokens_in": sum(tokens_in), "tokens_out": sum(tokens_out),
            "mean_seconds": round(sum(p.get("seconds") or 0 for p in answered) / len(answered), 2) if answered else None,
            "median_tokens": median(per_question) if per_question else None,
            "mean_tokens": round(sum(per_question) / len(per_question), 1) if per_question else None,         # input + output of one question (a RAG² answer call; its reasoning call is the no_retrieval run)
            "median_seconds": round(median(seconds), 2) if seconds else None,        # of the answer call only: no search, no filter
            "by_exam_step": {step: {"questions": len(group), "correct": sum(right[q["id"]] for q in group),
                                    "accuracy": round(sum(right[q["id"]] for q in group) / len(group), 6),
                                    "accuracy_95ci_wilson": wilson(sum(right[q["id"]] for q in group), len(group))}
                             for step in sorted({q.get("meta_info") for q in questions if q.get("meta_info")})
                             for group in [[q for q in questions if q.get("meta_info") == step]]},
            "answer_similarity": {"generated_answer": GENERATED_ANSWER,
                                  "jaccard_tokens": similarity_summary(similarity_rows(questions, predictions, jaccard_tokens)),
                                  "jaro_winkler": similarity_summary(similarity_rows(questions, predictions, jaro_winkler))}}


def evaluate_folder(folder, data="data", allow_incomplete=False, answer_rule="study"):
    settings, status, predictions = load_run(folder)
    if settings.get("system") == "subqueries":
        raise SystemExit(f"{folder} holds sub-queries, not answers: it is not scored (the searches made from it are checked by retrieval-check)")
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
    ap.add_argument("runs", nargs="+", help="run folders, e.g. results/standard/medqa/validation/llama_standard_k1")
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
        both = sum(1 for i in ra if ra[i] and rb[i])
        rows.append({"a": os.path.normpath(a_folder).replace("\\", "/"), "b": os.path.normpath(b_folder).replace("\\", "/"), "dataset": sa["dataset"], "split": sa["split"],
                     "questions": n, "partial": partial,
                     "accuracy_a": round(sum(ra.values()) / n, 6), "accuracy_b": round(sum(rb.values()) / n, 6),
                     "difference": round((sum(ra.values()) - sum(rb.values())) / n, 6),
                     "difference_ci95": newcombe_paired(both, only_a, only_b, n - both - only_a - only_b), "only_a_right": only_a,
                     "only_b_right": only_b, "p_mcnemar": round(mcnemar_exact(only_a, only_b), 6)})
    for row, adjusted in zip(rows, holm([r["p_mcnemar"] for r in rows]), strict=True):
        row["p_holm"] = round(adjusted, 6)
    return rows


def compare_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main compare", description="Paired comparisons of runs on the same questions "
                                 "(McNemar's exact test, Holm over all pairs given together).")
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("RUN_A", "RUN_B"))
    ap.add_argument("--out", required=True, help="the JSON file to write or add to, e.g. results/comparisons/medqa.json")
    ap.add_argument("--family", required=True, help="the name of this set of pairs in the --out file; the file holds several families, each is Holm-corrected "
                    "on its own, and giving a name again replaces that family only")
    ap.add_argument("--data", default="data")
    ap.add_argument("--allow-incomplete", action="store_true", help="also compare stopped runs, on the questions both answered (a check of the pipeline)")
    ap.add_argument("--answer-rule", default="study", choices=["study", "recorded", *sorted(runner.ANSWER_RULES)],
                    help="study (default): the study's one rule for both runs; recorded: the letters the runs saved; another name: that rule")
    a = ap.parse_args(argv)
    log = get_logger("compare")
    rows = compare_pairs(a.pair, a.data, a.answer_rule, a.allow_incomplete)
    saved = read_json(a.out) if os.path.isfile(a.out) else {"families": {}}
    if "families" not in saved:
        raise SystemExit(f"{a.out} is not a file of families (the old format with one list of pairs): make a new file")
    saved["families"][a.family] = {"method": "McNemar's exact test over questions; Holm over the pairs of this family", "answer_rule": resolve_rule(a.answer_rule),
                                   "pairs": rows}
    write_json(a.out, saved)
    for r in rows:
        low, high = r["difference_ci95"]
        log.info(f"{r['a']} minus {r['b']} ({r['dataset']}): {100 * r['difference']:+.1f} points (95% interval {100 * low:+.1f} to {100 * high:+.1f}); only A right {r['only_a_right']}, "
                 f"only B right {r['only_b_right']}; p {r['p_mcnemar']:.4f}, Holm {r['p_holm']:.4f}")
    return 0


# ---- retrieval check: does a saved search bring passages that name the correct option? (no model call; MedQA has no relevance labels)
OPTION_WORDS = 4         # a question counts only when all its options are this short: "Nitrofurantoin" is found by a string test, a sentence is not


def usable_for_mention(question):
    """True when every option has at most OPTION_WORDS words and no option is part of another (so naming one is not naming another)."""
    texts = [t.lower() for t in question["options"].values()]
    return all(len(t.split()) <= OPTION_WORDS for t in texts) and not any(
        i != j and a in b for i, a in enumerate(texts) for j, b in enumerate(texts))


def names_option(passage, option):
    """True when the option's text occurs in the passage as whole words, upper or lower case."""
    return re.search(r"(?<!\w)" + re.escape(option) + r"(?!\w)", passage, re.IGNORECASE) is not None


def mean_interval(values, seed=0, draws=1000):
    """[low, high]: the 95% percentile interval of the mean of `values` when the items are drawn again with replacement (seed fixed); None for no values."""
    n = len(values)
    rng, means = random.Random(seed), []
    for _ in range(draws if n else 0):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return [means[int(0.025 * len(means))], means[min(len(means) - 1, int(0.975 * len(means)))]] if means else None


def answer_mention(questions, hits, passages, ks, seed=0, draws=1000):
    """{k: figures} over the usable questions. For each question and k, the top k passages are checked for the correct option and for each
    wrong option (the control). precision = mean share of passages naming the correct option; control = the same for the wrong options
    (their mean); margin = precision - control, with a 95% percentile interval over questions drawn again (seed fixed); any_hit = share of
    questions with at least one passage naming the correct option."""
    usable = [q for q in questions if usable_for_mention(q) and q["id"] in hits]
    out = {}
    for k in ks:
        gold, control, anyhit, held = [], [], [], []
        for q in usable:
            top = [passages[i] for i in hits[q["id"]][:k]]
            share = lambda option, top=top: sum(names_option(t, option) for t in top) / max(1, len(top))      # noqa: E731
            wrong = [share(t) for letter, t in q["options"].items() if letter != q["answer"]]
            gold.append(share(q["options"][q["answer"]]))
            control.append(sum(wrong) / len(wrong))
            anyhit.append(any(names_option(t, q["options"][q["answer"]]) for t in top))
            held.append(len(top))
        n = len(usable)
        margins = [g - c for g, c in zip(gold, control, strict=True)]
        out[k] = {"questions": n, "passages_per_question": sum(held) / n if n else None,
                  "precision": sum(gold) / n if n else None, "control": sum(control) / n if n else None,
                  "margin": sum(margins) / n if n else None,
                  "margin_ci": mean_interval(margins, seed, draws),
                  "any_hit": sum(anyhit) / n if n else None}
    return out


def split_by_correct(questions, predictions):
    """(questions the run answered right, questions it answered wrong or not at all), read with the study's answer rule."""
    right = correct_by_id(questions, reread(predictions, questions, "study"))
    return [q for q in questions if right[q["id"]]], [q for q in questions if not right[q["id"]]]


def add_search_options(ap, ks_default, ks_help):
    """The options of the free diagnostic of saved searches (retrieval-check)."""
    ap.add_argument("--search", action="append", required=True, help="a saved search: <method> or <method>:<model> (a search made from a model's own reasoning "
                    "needs the model), e.g. medcpt, medcpt.rat:llama-3.1-8b-instruct, medcpt.baseline:llama-3.1-8b-instruct; repeat for several")
    ap.add_argument("--dataset", default="medqa", choices=sorted(DATASETS), help="the question set of the searches (default medqa)")
    ap.add_argument("--split", default="validation", choices=("validation", "train"), help="validation (default); test is never checked here")
    ap.add_argument("--ks", default=ks_default, help=ks_help)
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")


def parse_ks(text):
    ks = sorted({int(x) for x in text.split(",")})
    if not ks or ks[0] < 1:
        raise SystemExit("--ks: whole numbers from 1")
    return ks


def load_searches(a, ks, clean=lambda method: method):
    """[(spec, {k: {question id: chunk ids}})] for the saved searches of --search; each k is loaded on its own (in a pooled search the hits at k are not
    the first k of a larger k)."""
    searches = []
    for spec in a.search:
        method, _, model = spec.partition(":")
        searches.append((spec, {k: load_hits(a.data, a.dataset, clean(method), a.split, k, results=a.results, model=model or None)[0] for k in ks}))
    return searches


def retrieval_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main retrieval-check", description="How often do the passages of a saved search name the correct "
                                 "option? For questions whose options are short, so a string test is fair; the wrong options are the control (free, no model call).")
    add_search_options(ap, "1,3,5,10", "the numbers of passages to check (the hits at k of each search: the first k, or for a pooled search k per source, pooled, "
                       "re-ranked, k kept)")
    ap.add_argument("--by-answer", help="a finished no_retrieval run folder: the table is also shown for the questions that run answered right and for "
                    "those it answered wrong (does the search find the answer, or only repeat the model's own belief?)")
    a = ap.parse_args(argv)
    ks = parse_ks(a.ks)
    log = get_logger("retrieval-check")
    searches = load_searches(a, ks)
    questions = load_questions(a.data, a.dataset, a.split)
    wanted = {i for _, by_k in searches for h in by_k.values() for ids in h.values() for i in ids}
    passages = load_passages(a.data, wanted)
    log.info(f"{a.split}: {sum(usable_for_mention(q) for q in questions)} of {len(questions)} questions have short options and can be checked")
    groups = [("all", questions)]
    if a.by_answer:
        right, wrong = split_by_correct(questions, load_run(a.by_answer)[2])
        groups += [("closed-book answer RIGHT", right), ("closed-book answer WRONG", wrong)]
    print(f"{'search':45} {'k':>3} {'passages':>8} {'right option':>12} {'wrong (control)':>15} {'margin [95%]':>24} {'any hit':>8}")
    for label, group in groups:
        if label != "all":
            print(f"--- {label}: {sum(usable_for_mention(q) for q in group)} checkable questions of {len(group)}")
        for spec, by_k in searches:
            for k in ks:
                f = answer_mention(group, by_k[k], passages, [k])[k]
                if f["questions"] == 0:
                    continue
                print(f"{spec:45} {k:>3} {f['passages_per_question']:>8.2f} {f['precision']:>12.1%} {f['control']:>15.1%} "
                      f"{f['margin']:>+9.1%} [{f['margin_ci'][0]:+.1%}, {f['margin_ci'][1]:+.1%}] {f['any_hit']:>8.1%}")
    return 0


# ---- evidence check: what did the passages a run was given say about the option it chose? (no model call; needs the corpus files)
def evidence_type(right, gold_named, chosen_named):
    """The kind of one answer: right with or without the right option named in its passages, or wrong with the right option named (the evidence was
    there), with only the chosen option named (the passages may have misled), with both named, or with neither named."""
    if right:
        return "right, option named" if gold_named else "right, not named"
    if gold_named and chosen_named:
        return "wrong, both named"
    if gold_named:
        return "wrong, right option named"
    return "wrong, chosen option named" if chosen_named else "wrong, neither named"


EVIDENCE_TYPES = ("right, option named", "right, not named", "wrong, right option named", "wrong, chosen option named", "wrong, both named",
                  "wrong, neither named")


def evidence_rows(questions, predictions, contexts, passages):
    """{question id: (right, gold_named, chosen_named)} for the questions with short options (usable_for_mention) that the run answered with passages
    (`contexts`: {id: chunk ids}); `predictions` are read with the study's rule. An unreadable answer is wrong and names no option."""
    rows = {}
    for q in questions:
        if q["id"] not in contexts or not usable_for_mention(q):
            continue
        texts = [passages[i] for i in contexts[q["id"]]]
        letter = (predictions.get(q["id"]) or {}).get("pred")
        gold = any(names_option(t, q["options"][q["answer"]]) for t in texts)
        chosen = letter in q["options"] and any(names_option(t, q["options"][letter]) for t in texts)
        rows[q["id"]] = (letter == q["answer"], gold, chosen)
    return rows


def passage_overlap(contexts_a, contexts_b):
    """(mean Jaccard overlap, mean number of shared passages) of the passages two runs gave to the same questions; None when no question has passages in both."""
    shared = [(len(set(contexts_a[i]) & set(contexts_b[i])), len(set(contexts_a[i]) | set(contexts_b[i])))
              for i in contexts_a if i in contexts_b and (contexts_a[i] or contexts_b[i])]
    return (sum(n / u for n, u in shared) / len(shared), sum(n for n, _ in shared) / len(shared)) if shared else None


def passage_ranking(questions, contexts, passages, checked):
    """The ranking measures of the passages each answer was given, averaged over the questions in `checked`: "gold" with a passage relevant
    when it names the right option, "control" when it names any wrong option (a search that only matches words scores both alike), the
    per-question NDCG of "gold" (for a paired test), and the redundancy: the mean Jaccard similarity of the word 4-grams of every two
    passages of a question (questions with two passages or more; None when there are none)."""
    gold, control, ndcg, redundancy = [], [], {}, []
    for q in questions:
        if q["id"] not in checked:
            continue
        texts = [passages[i] for i in contexts[q["id"]]]
        wrong = [t for letter, t in q["options"].items() if letter != q["answer"]]
        g = ranking_figures([names_option(t, q["options"][q["answer"]]) for t in texts])
        gold.append(g)
        control.append(ranking_figures([any(names_option(t, w) for w in wrong) for t in texts]))
        ndcg[q["id"]] = g["ndcg"]
        grams = [shingles(t) for t in texts]
        pairs = [len(a & b) / len(a | b) for i, a in enumerate(grams) for b in grams[i + 1:] if a | b]
        if pairs:
            redundancy.append(sum(pairs) / len(pairs))
    mean = lambda rows: {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]} if rows else {}      # noqa: E731
    return {"gold": mean(gold), "control": mean(control), "ndcg_by_question": ndcg,
            "redundancy": sum(redundancy) / len(redundancy) if redundancy else None}


def short_name(folder):
    """A run folder as system/dataset/split/run, whatever the folder separator."""
    return "/".join(os.path.normpath(folder).replace("\\", "/").split("/")[-4:])


def evidence_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main evidence-check", description="What did the passages a finished run was given say about the option "
                                 "it chose? Each answer is right or wrong, and the right option and the chosen option are each named in the passages or not "
                                 "(a string test, so only for questions with short options). With --against, the answers that retrieval fixed or broke are "
                                 "counted too (free, no model call; the corpus files are needed).")
    ap.add_argument("--run", action="append", required=True, help="a finished answer run with passages (standard, baseline or proposed); repeat for several, "
                    "the first one is the reference of the overlap of passages")
    ap.add_argument("--against", help="the finished no_retrieval run of the same model and questions: the answers retrieval fixed (wrong without, right with "
                    "passages) and broke (right without, wrong with) are counted")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    log = get_logger("evidence-check")
    questions, runs = load_runs_on_same_questions([*a.run, *([a.against] if a.against else [])], a.data)
    first = runs[0][1]
    studied = [(folder, reread(predictions, questions, "study"), {i: p["context_ids"] for i, p in predictions.items() if "context_ids" in p})
               for folder, _, predictions in runs]
    with_passages = studied[:len(a.run)]
    for folder, _, contexts in with_passages:
        if not contexts:
            raise SystemExit(f"{folder} has no passages in its answers: it is a run without retrieval (give it as --against)")
    passages = load_passages(a.data, {i for _, _, contexts in with_passages for ids in contexts.values() for i in ids})
    base = {q["id"]: (q["id"] in studied[-1][1] and studied[-1][1][q["id"]].get("pred") == q["answer"]) for q in questions} if a.against else None
    log.info(f"{first['dataset']} {first['split']}: {sum(usable_for_mention(q) for q in questions)} of {len(questions)} questions have short options and can be checked")
    names = [f"{short}" for short in ("right, option named", "right, not named", "wrong, right opt. named", "wrong, chosen opt. named", "wrong, both named", "wrong, neither")]
    print(f"{'run':50} {'checked':>7} " + " ".join(f"{n:>24}" for n in names))
    tables = []
    for folder, answers, contexts in with_passages:
        rows = evidence_rows(questions, answers, contexts, passages)
        kinds = Counter(evidence_type(*row) for row in rows.values())
        tables.append(rows)
        print(f"{short_name(folder):50} {len(rows):>7} " + " ".join(f"{kinds[t]:>5} ({kinds[t] / max(1, len(rows)):>6.1%})".rjust(24) for t in EVIDENCE_TYPES))
    if a.against:
        print(f"--- against {a.against}: fixed = wrong without passages, right with them; broken = right without, wrong with")
        print(f"{'run':50} {'fixed':>6} {'(right option named)':>21} {'broken':>7} {'(chosen option named)':>22} {'(neither named)':>16}")
        for (folder, _, _), rows in zip(with_passages, tables, strict=True):
            fixed = [r for i, r in rows.items() if r[0] and not base[i]]
            broken = [r for i, r in rows.items() if not r[0] and base[i]]
            print(f"{short_name(folder):50} {len(fixed):>6} {sum(r[1] for r in fixed):>21} {len(broken):>7} "
                  f"{sum(r[2] for r in broken):>22} {sum(not r[2] and not r[1] for r in broken):>16}")
    print("--- the passages as a ranked list (best first): a passage is relevant when it names the right option; the control counts a passage "
          "naming any wrong option; redundancy = mean Jaccard of the word 4-grams of every two passages of a question")
    print(f"{'run':50} {'relevance':>16} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'MRR':>6} {'MAP':>6} {'NDCG':>6} {'redundancy':>10}")
    per_question_ndcg = []
    for (folder, _, contexts), rows in zip(with_passages, tables, strict=True):
        ranking = passage_ranking(questions, contexts, passages, set(rows))
        per_question_ndcg.append(ranking["ndcg_by_question"])
        for label, key in (("right option", "gold"), ("wrong (control)", "control")):
            f = ranking[key]
            cells = " ".join(f"{f[name]:>6.3f}" for name in ("hit@1", "hit@3", "hit@5", "reciprocal_rank", "average_precision", "ndcg"))
            red = ranking["redundancy"]
            print(f"{short_name(folder):50} {label:>16} {cells} " + (f"{red:>10.3f}" if key == "gold" and red is not None else f"{'':>10}"))
    for (folder, _, _), scores in list(zip(with_passages, per_question_ndcg, strict=True))[1:]:
        common = sorted(set(scores) & set(per_question_ndcg[0]))
        plus, minus, n, p = wilcoxon_signed_rank([scores[i] for i in common], [per_question_ndcg[0][i] for i in common])
        print(f"--- Wilcoxon signed-rank on the per-question NDCG, {short_name(folder)} against {short_name(with_passages[0][0])}: "
              f"{n} questions differ, W+ {plus:.1f}, W- {minus:.1f}, p {p:.4f}")
    if len(with_passages) > 1:
        print(f"--- passages shared with {with_passages[0][0]} (mean over the questions both gave passages: Jaccard overlap, shared passages)")
        for folder, _, contexts in with_passages[1:]:
            figures = passage_overlap(with_passages[0][2], contexts)
            print(f"{short_name(folder):50} " + (f"{figures[0]:.1%}, {figures[1]:.1f} passages" if figures else "no question in common"))
    return 0


# ---- the supervisor's answer similarity with embeddings (cosine), next to Jaccard and Jaro-Winkler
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
    ap = argparse.ArgumentParser(prog="python -m src.main answer-similarity", description="The supervisor's answer measures (Aziz et al. 2026, Table 6 "
                                 "and 7): the similarity of the generated answer to the right option by cosine (BGE-small embeddings), token Jaccard and "
                                 "character Jaro-Winkler, each as median, mean and the accuracy of choosing the most similar option; the Wilcoxon "
                                 "signed-rank test of the per-question cosine against the first run (free; needs torch, so the laptop).")
    ap.add_argument("--run", action="append", required=True, help="a finished answer run; repeat for several, the first is the reference of the tests")
    ap.add_argument("--batch-size", type=int, default=64, help="texts encoded together")
    ap.add_argument("--data", default="data")
    a = ap.parse_args(argv)
    questions, runs = load_runs_on_same_questions(a.run, a.data)
    texts = sorted({t for q in questions for t in q["options"].values()})
    encode, vectors = load_text_encoder(), {}
    for start in range(0, len(texts), a.batch_size):
        batch = texts[start:start + a.batch_size]
        vectors.update(zip(batch, encode(batch), strict=True))
    by_cosine = lambda x, y: cosine(vectors[x], vectors[y])          # noqa: E731
    print(f"generated answer: {GENERATED_ANSWER}")
    print(f"{'run':50} " + " ".join(f"{h:>9}" for h in ("Med cos", "Acc cos", "Mean cos", "Med Jac", "Acc Jac", "Mean Jac", "Med JW", "Acc JW", "Mean JW")))
    per_question = []
    for folder, _, predictions in runs:
        answers = reread(predictions, questions, "study")
        cells, cos_rows = [], similarity_rows(questions, answers, by_cosine)
        for rows in (cos_rows, similarity_rows(questions, answers, jaccard_tokens), similarity_rows(questions, answers, jaro_winkler)):
            f = similarity_summary(rows)
            cells += [f["median"], f["accuracy_by_selection"], f["mean"]]
        per_question.append([v for v, _ in cos_rows])
        print(f"{short_name(folder):50} " + " ".join(f"{100 * c:>8.2f}%" for c in cells))
    for (folder, _, _), values in list(zip(runs, per_question, strict=True))[1:]:
        plus, minus, n, p = wilcoxon_signed_rank(values, per_question[0])
        print(f"--- Wilcoxon signed-rank on the per-question cosine, {short_name(folder)} against {short_name(runs[0][0])}: "
              f"{n} questions differ, W+ {plus:.1f}, W- {minus:.1f}, p {p:.4f}")
    return 0

