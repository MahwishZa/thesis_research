"""The metrics of the study, computed from the saved answers (no file is read or written here):
  accuracy       correct answers / all questions, with the checks of a run: readable answers, refusals, answers cut off, tokens, seconds (`report`)
  ranking        Hit@1/3/5, MRR, MAP and NDCG of the passages an answer was given (`passage_ranking`)
  similarity     the cosine similarity of the reply to the right option's text (Aziz et al. 2026; `reply_similarity`)
  cost           dollars, from the tokens and the listed prices (`dollars`)
The intervals and tests are in src/evaluation/statistics.py, the commands in src/evaluation/evaluate.py."""

import math
import re
from statistics import median

from src.evaluation.statistics import wilson
from src.models.model import PRICES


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
    per_question = [p["tokens_in"] + p["tokens_out"] for p in answered if p.get("tokens_in") is not None and p.get("tokens_out") is not None]
    seconds = [p["seconds"] for p in answered if p.get("seconds") is not None]
    return {"questions": n, "answered": len(answered), "correct": k, "accuracy": round(k / n, 6) if n else None,
            "accuracy_95ci_wilson": wilson(k, n),
            "readable_answers": sum(1 for p in answered if p.get("pred") is not None),
            "invalid_answers": sum(1 for p in answered if p.get("pred") is None) + (n - len(answered)),
            "refusals": refused,
            "truncated": sum(1 for p in answered if p.get("finish_reason") == "length"),
            "passages_per_question": round(sum(len(c) for c in contexts) / len(contexts), 3) if contexts else None,
            "questions_without_passages": sum(1 for c in contexts if not c) if contexts else None,
            "tokens_in": sum(tokens_in), "tokens_out": sum(tokens_out),
            "mean_seconds": round(sum(p.get("seconds") or 0 for p in answered) / len(answered), 2) if answered else None,
            "median_tokens": median(per_question) if per_question else None,
            "mean_tokens": round(sum(per_question) / len(per_question), 1) if per_question else None,         # input + output of one question (a RAG² answer call; its reasoning call is the no_retrieval run)
            "median_seconds": round(median(seconds), 2) if seconds else None}        # of the answer call only: no search, no filter


# ---- the ranking of the passages: MedQA has no relevance labels, so a passage counts as relevant when it names the right option
OPTION_WORDS = 4         # a question counts only when all its options are this short: "Nitrofurantoin" is found by a string test, a sentence is not


def usable_for_mention(question):
    """True when every option has at most OPTION_WORDS words and no option is part of another (so naming one is not naming another)."""
    texts = [t.lower() for t in question["options"].values()]
    return all(len(t.split()) <= OPTION_WORDS for t in texts) and not any(
        i != j and a in b for i, a in enumerate(texts) for j, b in enumerate(texts))


def names_option(passage, option):
    """True when the option's text occurs in the passage as whole words, upper or lower case."""
    return re.search(r"(?<!\w)" + re.escape(option) + r"(?!\w)", passage, re.IGNORECASE) is not None


def ranking_figures(relevant, ks=(1, 3, 5)):
    """The ranking measures of one list of 0/1 relevance, best first: hit@k (any relevant item in the first k), the reciprocal rank of
    the first relevant item (0 when none), the average precision over the relevant items of the list (0 when none) and the NDCG of the
    whole list with gains 0/1 (its DCG over the DCG of the same items sorted relevant first; 0 when none)."""
    found = [i for i, r in enumerate(relevant) if r]
    dcg = sum(1 / math.log2(i + 2) for i in found)
    ideal = sum(1 / math.log2(i + 2) for i in range(len(found)))
    return {**{f"hit@{k}": float(any(relevant[:k])) for k in ks},
            "reciprocal_rank": 1 / (found[0] + 1) if found else 0.0,
            "average_precision": sum((n + 1) / (i + 1) for n, i in enumerate(found)) / len(found) if found else 0.0,
            "ndcg": dcg / ideal if found else 0.0}


def passage_ranking(questions, contexts, passages, checked):
    """The ranking measures of the passages each answer was given, averaged over the questions in `checked`: a passage is relevant when it
    names the right option (a string test, as in open-domain QA, so only for questions with short options)."""
    rows = [ranking_figures([names_option(passages[i], q["options"][q["answer"]]) for i in contexts[q["id"]]])
            for q in questions if q["id"] in checked]
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]} if rows else {}


# ---- the answer similarity of Aziz et al. (2026, Section 3.6 and Table 6)
def cosine(u, v):
    """The cosine of the angle between two vectors (1 = same direction); 0.0 when one of them is all zeros."""
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    norms = math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v))
    return dot / norms if norms else 0.0


def reply_similarity(questions, predictions, vectors):
    """[cosine of the model's whole reply to the text of the right option] for each question, in order; `vectors` maps a text to its vector. A question without a saved
    reply (or an empty one) gets 0.0: it counts, as in the median of Aziz et al. over all the questions."""
    out = []
    for q in questions:
        reply = ((predictions.get(q["id"]) or {}).get("raw_output") or "").strip()
        out.append(cosine(vectors[reply], vectors[q["options"][q["answer"]]]) if reply else 0.0)
    return out


def dollars(predictions, model):
    """The cost of a run in dollars from the tokens of its answers and the listed prices of the model."""
    price_in, price_out = PRICES[model]
    return sum((p.get("tokens_in") or 0) * price_in + (p.get("tokens_out") or 0) * price_out for p in predictions.values()) / 1e6
