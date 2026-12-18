"""Show whole answers: a question, the options, the right answer, what each run answered and explained, and the passages it was given (free, no model call; the
corpus files are needed for the passage texts, so it runs on the laptop).

  python -m src.main show-answer --run <run folder> [--run ...] --id <question id> [--id ...] [--passages 16] [--words 60] [--tail 700] [--data data]

For each question: the text, the options, the right letter; for each run the letter, whether it is right, the last `--tail` characters of its saved reply (the
end of the model's step-by-step explanation) and the first `--passages` passages it was given, each cut to `--words` words and marked with the options whose
text it contains (a string test, for options of at most four words; "n/a" when an option is longer, then it says nothing; and it never says whether the passage supports the option). The runs must be
finished and on the same questions. Used for the examples of the write-up."""
import argparse

from src.evaluation.evaluate import (
    load_runs_on_same_questions,
    names_option,
    reread,
    short_name,
    usable_for_mention,
)
from src.retrieval.corpus import load_passages


def option_marks(question, text):
    """The letters of the options whose text the passage contains ("-" when none; "n/a" for a question whose options are too long for the string test:
    then the mark says nothing about the passage)."""
    if not usable_for_mention(question):
        return "n/a"
    return "".join(letter for letter, option in question["options"].items() if names_option(text, option)) or "-"


def show_answer_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main show-answer", description="A question with the answer, the end of the explanation and the passages of each "
                                 "finished run (free, no model call; the corpus files are needed).")
    ap.add_argument("--run", action="append", required=True, help="a finished run folder; repeat for several (they must be on the same questions)")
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
    studied = [(folder, predictions, reread(predictions, questions, "study")) for folder, _, predictions in runs]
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
            print(f"--- {short_name(folder)}: answered {letter or 'nothing readable'} ({'right' if letter == q['answer'] else 'wrong'})")
            print(f"    the end of its reply: ...{(raw.get('raw_output') or '').strip()[-a.tail:]}")
            for number, chunk in enumerate(raw.get("context_ids", [])[:a.passages], start=1):
                text = passages[chunk]
                words = text.split()
                print(f"    [{number}] {chunk} | names option(s): {option_marks(q, text)} | {' '.join(words[:a.words])}{' ...' if len(words) > a.words else ''}")
    return 0
