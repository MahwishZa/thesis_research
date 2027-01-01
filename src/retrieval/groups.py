"""Topic groups of the passages found for one question (Paper 2): group-check, a free look at whether the candidates of the proposed search form clear and useful groups."""

import argparse
import json
import os
import time
import warnings

from src.data.preprocessing import load_questions, question_file
from src.evaluation.metrics import names_option, usable_for_mention
from src.names import full_model, run_path
from src.retrieval.corpus import load_passages
from src.retrieval.retriever import committed_index, load_hits, search_folder, select
from src.utils import file_sha256, get_logger, locked, read_jsonl, repair_jsonl, time_left, update_json, write_text


# python -m src.main group-check --model llama [--questions 300] [--seed 0] [--restart] [--data data] [--results results]
#
#   data/processed/groups/report.json            one section per model: the numbers below and the settings
#   data/processed/groups/examples_<model>.txt   some questions with their groups, to read (git-ignored: it holds text of the sources)
#
# The proposed search saves 128 candidates for each validation question (32 from each source); an answer is given at most 32 of them. Here the candidates of a question are
# grouped by topic as in RAPTOR (Sarthi et al., ICLR 2024): UMAP to 10 dimensions, a Gaussian mixture, the number of groups with the lowest BIC. RAPTOR groups twice (broad
# topics, then topics inside them); with 128 passages the second pass cuts real topics into pieces (made-up data, 2027-01-01), so there is one pass. Free: no model is called.
#
# A passage joins a second group when it lies between two topics: it is at least NEARLY times as close to the other group as to its own, and closer to both than they are to
# each other (the two halves of one topic are closer to each other). It is left out of its own group's centre first. RAPTOR's rule (probability above 0.1) is counted next to it.
#
# What is reported:
#   room          of Paper 1's wrong answers, how often the right option is named only by candidates the model was not given: the most that more passages could add
#   groups        how many, how large, and how alike two starts are (adjusted Rand index: 0 is chance, 1 is the same groups)
#   cohesion      the mean cosine of two passages of one group with the vectors of the OTHER encoder (BGE-small), next to groups by source and random groups of the same sizes
#   two groups    how many passages join a second group; control: made-up passages that have exactly one topic each
#   coverage      how many of the groups have a passage among those Paper 1 gives the model, next to as many passages picked by chance
#   explanations  how often two passages that name the same answer option share a group, next to two passages that name different options

CHOSEN_K = {"llama": 32, "mistral": 16}              # the number of passages of the Paper 1 system for each model
NEARLY = 0.75
MOST_GROUPS = 50                                     # RAPTOR's limit
SEARCH = "hybrid.baseline"                           # the proposed search, by its recorded name


def unit(x):
    """The rows of x with length 1."""
    import numpy as np
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def topic_groups(x, seed):
    """Probabilities (passages, groups) as in RAPTOR's first pass: UMAP to 10 dimensions with the cosine, then the Gaussian mixture with the lowest BIC among 1 to 49 groups."""
    try:
        import umap
        from sklearn.mixture import GaussianMixture
    except ImportError:
        raise SystemExit("umap-learn or scikit-learn is not installed: run  .venv\\Scripts\\python.exe -m pip install -r requirements.txt") from None
    import numpy as np
    from threadpoolctl import threadpool_limits
    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("ignore")              # UMAP notes that a fixed seed uses one processor; a mixture with many groups may stop before it has settled
        flat = umap.UMAP(n_neighbors=int((len(x) - 1) ** 0.5), n_components=min(10, len(x) - 2), metric="cosine", random_state=seed, n_jobs=1).fit_transform(x)
        fits = [GaussianMixture(k, random_state=seed).fit(flat) for k in range(1, min(MOST_GROUPS, len(x)))]
        return fits[int(np.argmin([fit.bic(flat) for fit in fits]))].predict_proba(flat)


def main_groups(probabilities):
    """The most likely group of every passage, numbered 0, 1, 2, ... without gaps."""
    import numpy as np
    return np.unique(probabilities.argmax(axis=1), return_inverse=True)[1].reshape(-1)


def second_groups(x, labels):
    """The second group of every passage, or -1 (the rule at the top of this file). The vectors are compared after the mean of the question's passages is taken off: what all
    of them share says nothing about their topics."""
    import numpy as np
    y, n, rows = unit(x - x.mean(axis=0)), np.bincount(labels), np.arange(len(x))
    if len(n) < 2:
        return np.full(len(x), -1)
    sums = np.stack([y[labels == g].sum(axis=0) for g in range(len(n))])
    rest = unit(sums[labels] - y)
    own = (y * rest).sum(axis=1)
    near, apart = y @ unit(sums).T, rest @ unit(sums).T
    near[rows, labels] = -2
    near[apart >= np.minimum(near, own[:, None])] = -2
    best = near.argmax(axis=1)
    joins = (near[rows, best] >= NEARLY * own) & (own > 0) & (n[labels] > 1)
    return np.where(joins, best, -1)


def one_topic_each(x, labels, rng):
    """Made-up passages with exactly one topic each: the centre of the passage's group plus random noise as large as the passage's own distance from it."""
    import numpy as np
    n = np.bincount(labels)
    centres = np.stack([x[labels == g].mean(axis=0) for g in range(len(n))])
    size = np.linalg.norm(x - centres[labels], axis=1) * np.sqrt(n[labels] / np.maximum(n[labels] - 1, 1))       # the centre is a little closer to its own members
    return unit(centres[labels] + unit(rng.standard_normal(x.shape)) * size[:, None]).astype(np.float32)


def cohesion(x, labels):
    """(sum, number) of the cosines of all pairs of different passages that share a group."""
    import numpy as np
    same = np.triu(labels[:, None] == labels[None, :], 1)
    return float((x @ x.T)[same].sum()), int(same.sum())


def agreement(first, second):
    """The adjusted Rand index of two groupings: 1 for the same groups, about 0 for groups that agree no more than chance."""
    import numpy as np
    table = np.zeros((first.max() + 1, second.max() + 1))
    np.add.at(table, (first, second), 1)
    pairs = lambda counts: (counts * (counts - 1) / 2).sum()                                      # noqa: E731
    both, a, b, every = pairs(table), pairs(table.sum(axis=1)), pairs(table.sum(axis=0)), len(first) * (len(first) - 1) / 2
    return 1.0 if a + b == 2 * both else float((both - a * b / every) / ((a + b) / 2 - a * b / every))


def same_option_pairs(named, labels):
    """[pairs of passages naming the same option, of these in one group, pairs naming different options, of these in one group]. `named` has the option of a passage that names
    exactly one of them, else None."""
    counts = [0, 0, 0, 0]
    told = [i for i, option in enumerate(named) if option]
    for n, i in enumerate(told):
        for j in told[:n]:
            start = 0 if named[i] == named[j] else 2
            counts[start] += 1
            counts[start + 1] += int(labels[i] == labels[j])
    return counts


def check_question(question, hits, chosen, x, judge, texts, seed):
    """The figures of one question; `hits` are its candidates (ids, best first), `chosen` those Paper 1 gives the model, x and judge their MedCPT and BGE-small vectors."""
    import numpy as np
    rng = np.random.default_rng(seed)
    probabilities = topic_groups(x, seed)
    labels = main_groups(probabilities)
    source = np.unique([i.split("-")[0] for i in hits], return_inverse=True)[1].reshape(-1)
    made_up = one_topic_each(x, labels, rng)
    members = [np.flatnonzero(labels == g) for g in range(labels.max() + 1)]
    documents = [i.rsplit("-", 1)[0] for i in hits]
    given, by_chance = set(np.flatnonzero(np.isin(hits, chosen)).tolist()), rng.permutation(len(hits))[:len(chosen)]
    row = {"id": question["id"], "labels": labels.tolist(), "second": second_groups(x, labels).tolist(), "sizes": [len(m) for m in members],
           "starts": agreement(labels, main_groups(topic_groups(x, seed + 1))),
           "raptor_two": int(((probabilities > 0.1).sum(axis=1) > 1).sum()),
           "control_two": int((second_groups(made_up, main_groups(topic_groups(made_up, seed))) >= 0).sum()),
           "cohesion": {"topic": cohesion(judge, labels), "source": cohesion(judge, source), "random": cohesion(judge, rng.permutation(labels))},
           "several_documents": sum(len({documents[i] for i in m}) > 1 for m in members), "several_sources": sum(len(set(source[m].tolist())) > 1 for m in members),
           "covered": len({int(labels[i]) for i in given}), "covered_by_chance": len(set(labels[by_chance].tolist()))}
    if usable_for_mention(question):
        named = []
        for i in hits:
            options = [letter for letter, text in question["options"].items() if names_option(texts[i], text)]
            named.append(options[0] if len(options) == 1 else None)
        row["same_option"] = same_option_pairs(named, labels)
    return row


def room(questions, hits, chosen, texts, predictions):
    """What candidates beyond the chosen ones could add, for the questions with short options: how often the right option, and a wrong one on average, is named by the chosen
    passages and by all candidates; and of the wrong answers, where the right option is named."""
    checked = [q for q in questions if usable_for_mention(q)]
    out = {"questions_with_short_options": len(checked), "right_named": {"chosen": 0, "all": 0}, "a_wrong_one_named": {"chosen": 0.0, "all": 0.0},
           "wrong_answers": 0, "right_option_of_wrong_answers": {"named_by_the_chosen": 0, "only_by_other_candidates": 0, "by_none": 0}}
    for q in checked:
        inside = {letter: any(names_option(texts[i], text) for i in chosen[q["id"]]) for letter, text in q["options"].items()}
        anywhere = {letter: inside[letter] or any(names_option(texts[i], text) for i in hits[q["id"]]) for letter, text in q["options"].items()}
        others = [letter for letter in q["options"] if letter != q["answer"]]
        for where, found in (("chosen", inside), ("all", anywhere)):
            out["right_named"][where] += found[q["answer"]]
            out["a_wrong_one_named"][where] += sum(found[letter] for letter in others) / len(others)
        if predictions[q["id"]]["pred"] != q["answer"]:
            out["wrong_answers"] += 1
            out["right_option_of_wrong_answers"]["named_by_the_chosen" if inside[q["answer"]] else "only_by_other_candidates" if anywhere[q["answer"]] else "by_none"] += 1
    for key in ("right_named", "a_wrong_one_named"):
        out[key] = {where: value / len(checked) if checked else None for where, value in out[key].items()}
    return out


def summary(rows):
    """The figures of all questions together."""
    from statistics import mean, median
    passages, groups = sum(len(r["labels"]) for r in rows), sum(len(r["sizes"]) for r in rows)
    share = lambda a, b: a / b if b else None                                                     # noqa: E731
    pairs = [sum(r["same_option"][n] for r in rows if "same_option" in r) for n in range(4)]
    return {"questions": len(rows), "groups": {"median": median(len(r["sizes"]) for r in rows), "smallest": min(len(r["sizes"]) for r in rows), "most": max(len(r["sizes"]) for r in rows),
                                               "median_size": median(s for r in rows for s in r["sizes"]), "two_starts": mean(r["starts"] for r in rows),
                                               "from_several_documents": share(sum(r["several_documents"] for r in rows), groups),
                                               "from_several_sources": share(sum(r["several_sources"] for r in rows), groups)},
            "cohesion": {kind: share(sum(r["cohesion"][kind][0] for r in rows), sum(r["cohesion"][kind][1] for r in rows)) for kind in ("topic", "source", "random")},
            "in_two_groups": {"our_rule": sum(s >= 0 for r in rows for s in r["second"]) / passages, "control": sum(r["control_two"] for r in rows) / passages,
                              "raptor_rule": sum(r["raptor_two"] for r in rows) / passages},
            "coverage": {"paper_1": share(sum(r["covered"] for r in rows), groups), "by_chance": share(sum(r["covered_by_chance"] for r in rows), groups)},
            "explanations": {"questions": sum("same_option" in r for r in rows), "same_option": share(pairs[1], pairs[0]), "different_options": share(pairs[3], pairs[2])}}


def show(model, report):
    """The report as the lines the command prints."""
    percent = lambda value: "–" if value is None else f"{100 * value:.1f}%"                       # noqa: E731
    number = lambda value: "–" if value is None else f"{value:.3f}"                               # noqa: E731
    r, g, c = report["room"], report["groups"], report["cohesion"]
    wrong = r["right_option_of_wrong_answers"]
    print(f"\n{model}: {report['questions']} questions grouped\n")
    print(f"1. Is there room? ({r['questions_with_short_options']} questions with short options, {r['wrong_answers']} answered wrong)")
    print(f"   right option named: by the chosen passages {percent(r['right_named']['chosen'])}, by all candidates {percent(r['right_named']['all'])}; "
          f"a wrong option: {percent(r['a_wrong_one_named']['chosen'])} and {percent(r['a_wrong_one_named']['all'])}")
    print(f"   of the wrong answers, the right option is named by the chosen passages {wrong['named_by_the_chosen']}, only by the others {wrong['only_by_other_candidates']}, by none {wrong['by_none']}")
    print(f"2. Are the groups real?\n   groups per question: {g['median']:.0f} (from {g['smallest']} to {g['most']}), {g['median_size']:.0f} passages each; two starts agree {number(g['two_starts'])}")
    print(f"   similarity inside a group: by topic {number(c['topic'])}, by source {number(c['source'])}, random {number(c['random'])}")
    print(f"   groups that join several documents {percent(g['from_several_documents'])}, several sources {percent(g['from_several_sources'])}")
    print(f"3. Do passages belong to two groups?\n   our rule {percent(report['in_two_groups']['our_rule'])}, control {percent(report['in_two_groups']['control'])}, "
          f"RAPTOR's rule {percent(report['in_two_groups']['raptor_rule'])}")
    print(f"4. Do the passages of Paper 1 cover the topics?\n   groups with a chosen passage {percent(report['coverage']['paper_1'])}, with as many passages picked by chance {percent(report['coverage']['by_chance'])}")
    print(f"5. Do the groups separate the explanations? ({report['explanations']['questions']} questions)\n   two passages share a group: when they name the same option "
          f"{percent(report['explanations']['same_option'])}, when they name different options {percent(report['explanations']['different_options'])}")


def examples(questions, rows, hits, chosen, texts, count=6):
    """The text of the examples file: the first questions with their groups, at most three passages of each ([*] = given to the model in Paper 1)."""
    out = ["Is each group about one thing? Do the groups stand for different explanations of the case?", "[*] = this passage was given to the model in Paper 1.", ""]
    for row in rows[:count]:
        q = questions[row["id"]]
        out += [f"QUESTION {q['id']}", q["question"], *(f"  {letter}. {text}" + ("   <- right" if letter == q["answer"] else "") for letter, text in q["options"].items()), ""]
        for g, size in enumerate(row["sizes"]):
            members = [i for i, label in enumerate(row["labels"]) if label == g]
            out.append(f"  Group {g + 1} ({size} passages, {sum(s == g for s in row['second'])} more from other groups)")
            out += [f"    [{'*' if hits[q['id']][i] in chosen[q['id']] else ' '}] {hits[q['id']][i]}: " + " ".join(texts[hits[q["id"]][i]].split()[:30]) for i in members[:3]]
        out.append("")
    return "\n".join(out) + "\n"


def rows_of(ids_path, wanted):
    """{chunk id: row of the index} for the ids wanted."""
    with open(ids_path, encoding="utf-8") as f:
        found = {name: n for n, name in enumerate(line.rstrip("\n") for line in f) if name in wanted}
    if len(found) != len(wanted):
        raise SystemExit(f"{ids_path} does not hold every candidate of the search; run retrieve again")
    return found


def vectors(data, encoder, wanted):
    """({chunk id: its place}, the unit vectors in that order) for the ids wanted, from the index of an encoder; and the SHA-256 of its embeddings."""
    import numpy as np
    folder, section = committed_index(data, encoder)
    rows = rows_of(os.path.join(folder, "ids.txt"), wanted)
    order = sorted(rows, key=rows.get)
    matrix = np.load(os.path.join(folder, "embeddings.npy"), mmap_mode="r")
    return {name: n for n, name in enumerate(order)}, unit(np.asarray(matrix[[rows[name] for name in order]], np.float32)), section["files"]["embeddings.npy"]["sha256"]


def group_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main group-check", description="Do the 128 candidates of each validation question form clear and useful topic groups? Free: no model is called. "
                                 "It needs the saved proposed search, the two indexes and the corpus files.")
    ap.add_argument("--model", required=True, choices=sorted(CHOSEN_K), help="whose proposed search is grouped")
    ap.add_argument("--questions", type=int, default=300, help="validation questions that are grouped, picked by chance (default 300)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restart", action="store_true", help="discard the saved part of an earlier check")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    if a.questions < 1 or a.seed < 0:
        raise SystemExit("--questions must be at least 1 and --seed at least 0")
    folder = os.path.join(a.data, "processed", "groups")
    os.makedirs(folder, exist_ok=True)
    with locked(folder):
        return group_check(a, folder)


def group_check(a, folder):
    """Groups, measures and saves (the work of `group-check` once its folder is locked)."""
    import numpy as np
    log, model, k = get_logger("group-check"), full_model(a.model), CHOSEN_K[a.model]
    questions = {q["id"]: q for q in load_questions(a.data, "medqa", "validation")}
    _, search = load_hits(a.data, "medqa", SEARCH, "validation", k, results=a.results, model=model)                     # refuses a search that is not current
    saved = {r["id"]: r["hits"] for r in read_jsonl(os.path.join(search_folder(a.data, "medqa", SEARCH, model), "validation.jsonl"))}
    hits = {i: [h["id"] for h in found] for i, found in saved.items()}
    chosen = {i: [h["id"] for h in select(found, k, True)] for i, found in saved.items()}
    predictions = {r["id"]: r for r in read_jsonl(os.path.join(a.results, "validation", run_path(a.model, "proposed", k), "predictions.jsonl"))}
    log.info("reading the passages of all candidates")
    texts = load_passages(a.data, {i for found in hits.values() for i in found})
    order = np.random.default_rng(a.seed).permutation(sorted(questions)).tolist()[:a.questions]
    wanted = {i for name in order for i in hits[name]}
    log.info("checking the index files (about 10 GB are read)")
    place, x, medical = vectors(a.data, "medcpt", wanted)
    place_of_judge, judge, general = vectors(a.data, "bge", wanted)
    settings = {"model": model, "seed": a.seed, "chosen": k, "nearly": NEARLY, "search": search["hits_sha256"], "index": {"medcpt": medical, "bge": general},
                "questions_sha256": file_sha256(question_file(a.data, "medqa", "validation")), "method": "RAPTOR's first pass: UMAP 10 dimensions, Gaussian mixture, lowest BIC"}
    partial, rows = os.path.join(folder, f"{a.model}.partial.jsonl"), {}
    if a.restart and os.path.isfile(partial):
        os.remove(partial)
    repair_jsonl(partial)
    if os.path.isfile(partial) and os.path.getsize(partial):
        first, *done = read_jsonl(partial)
        if first != {"settings": settings}:
            raise SystemExit(f"{partial} was made with other settings or another search: run with --restart to discard it")
        rows = {r["id"]: r for r in done}
        log.info(f"{len(rows)} questions are already done")
    else:
        write_text(partial, json.dumps({"settings": settings}) + "\n")
    left, started = [name for name in order if name not in rows], time.time()
    with open(partial, "a", encoding="utf-8", newline="\n") as f:
        for n, name in enumerate(left, 1):
            at, at_judge = ([where[i] for i in hits[name]] for where in (place, place_of_judge))
            rows[name] = check_question(questions[name], hits[name], chosen[name], x[at], judge[at_judge], texts, a.seed)
            f.write(json.dumps(rows[name]) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(left):
                log.info(f"{len(rows)} of {len(order)} questions{time_left(n, len(left), time.time() - started)}")
    rows = [rows[name] for name in order]
    report = {"settings": {**settings, "questions": len(rows)}, **summary(rows), "room": room(list(questions.values()), hits, chosen, texts, predictions)}
    update_json(os.path.join(folder, "report.json"), a.model, report)
    write_text(os.path.join(folder, f"examples_{a.model}.txt"), examples(questions, rows, hits, chosen, texts))
    os.remove(partial)
    show(a.model, report)
    print(f"\nreport: {os.path.join(folder, 'report.json')}\nexamples to read: {os.path.join(folder, f'examples_{a.model}.txt')}")
    return 0
