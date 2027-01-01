"""Topics of the textbooks (Paper 2): textbook-check, a free look at whether the textbook passages form clear, stable topics that join several books, and whether look-alike conditions land
next to each other. Both are needed for a summary tree whose top layer compares look-alike conditions."""

import argparse
import os
import re
import time
import warnings

from src.data.preprocessing import load_questions
from src.evaluation.metrics import names_option, usable_for_mention
from src.names import run_path
from src.retrieval.corpus import corpus_inputs, read_chunks
from src.retrieval.groups import CHOSEN_K, agreement, main_groups, second_groups, unit
from src.retrieval.indexer import faiss_module
from src.retrieval.retriever import committed_index
from src.utils import get_logger, locked, read_json, read_jsonl, time_left, write_json, write_text


# python -m src.main textbook-check [--seed 0] [--restart] [--data data] [--results results]
#
#   data/processed/topics/report.json     the numbers below and the settings
#   data/processed/topics/examples.txt    some topics and comparison groups, to read (git-ignored: it holds text of the books)
#   data/processed/topics/*.npy           the group of every passage, one file per grouping (git-ignored); a finished grouping is not made again
#
# The passages of the 18 textbooks are grouped as in RAPTOR (Sarthi et al., ICLR 2024): UMAP to 10 dimensions, a Gaussian mixture, the number of groups by BIC, first broad groups, then topics
# inside each of them. Two things differ because a library is much larger than one story: UMAP looks at 15 neighbours (RAPTOR: the square root of the number of texts), and BIC tries a list of
# group sizes instead of every number. Before the grouping, what the passages of one book have in common is taken off (`without_style`), so that passages are not put together because they come
# from the same book. No language model is called. The groups are made without reading a question; questions are only used afterwards, to see where their answer options are.
#
# What is reported for each grouping ("as in RAPTOR" without the change, "book style removed", "k-means" with as many groups, "book order": 10 passages that follow each other):
#   similarity     the mean cosine of two passages of one topic, with the vectors of the other encoder (BGE-small)
#   two starts     the adjusted Rand index of two groupings from different starts: 0 is chance, 1 the same groups
#   same book      of the pairs of passages in one topic, the share from one book (by chance: of any two passages)
#   several books  the topics (of at least 3 passages) that join two books or more
#   same term      of the pairs of passages that name the same term (a short answer option of a validation question), the share that is in one topic
# And for the topics without book style, grouped once more into comparison groups of about 5 topics (a topic may join a second one, by the rule of src/retrieval/groups.py):
#   look-alikes    how often the right option and a wrong one of the same question are in one comparison group, next to options of different questions; and the same for the wrong option that
#                  Paper 1 chose: only there can a comparison help
#   already there  how often a single textbook passage names both options: then the book already compares them

BROAD = (10, 20, 30, 40, 49)                         # RAPTOR tries up to 50
SIZES = (60, 40, 30, 20, 14, 10, 7)                  # passages in a topic that BIC chooses from
COMPARED = (12, 8, 6, 5, 4)                          # topics in a comparison group that BIC chooses from
SAMPLE = 15_000                                      # passages a mixture of broad groups is fitted to
TERM_PASSAGES = (3, 200)                             # a term counts when at least 3 and at most 200 passages name it: a rarer one says nothing, a more frequent one is not about one topic
GROUPINGS = ("as in RAPTOR", "book style removed", "k-means", "book order")


def without_style(x, book):
    """The vectors without what the passages of one book have in common: the mean of their book is taken off and the mean of all passages is put back."""
    import numpy as np
    means = np.stack([x[book == b].mean(axis=0) for b in range(book.max() + 1)])
    return unit(x - means[book] + x.mean(axis=0)).astype(np.float32)


def flatten(x, neighbours, seed):
    """UMAP to 10 dimensions with the cosine, as in RAPTOR."""
    import umap
    return umap.UMAP(n_neighbors=min(neighbours, len(x) - 1), n_components=min(10, len(x) - 2), metric="cosine", random_state=seed, n_jobs=1, init="pca" if len(x) > SAMPLE else "spectral",
                     n_epochs=150 if len(x) > SAMPLE else None).fit_transform(x)


def best_mixture(flat, numbers, seed):
    """The probabilities (rows, groups) of the Gaussian mixture with the lowest BIC. `numbers` goes from few groups to many: from the middle, the search goes on in the direction that lowers the
    BIC, and stops when it rises."""
    import numpy as np
    from sklearn.mixture import GaussianMixture
    part = flat if len(flat) <= SAMPLE else flat[np.random.default_rng(seed).permutation(len(flat))[:SAMPLE]]
    numbers, tried = sorted({max(1, min(n, len(part) // 2)) for n in numbers}), {}

    def bic(at):
        if at not in tried:
            fit = GaussianMixture(numbers[at], random_state=seed, reg_covar=1e-4, max_iter=50).fit(part)
            tried[at] = (fit.bic(part), fit)
        return tried[at][0]

    at = len(numbers) // 2
    for step in (1, -1):
        while 0 <= at + step < len(numbers) and bic(at + step) < bic(at):
            at += step
    bic(at)
    return tried[at][1].predict_proba(flat)


def raptor_topics(x, seed, log=None, sizes=SIZES):
    """The topic of every row: broad groups, then topics inside each broad group."""
    import numpy as np
    try:
        import umap  # noqa: F401
        from threadpoolctl import threadpool_limits
    except ImportError:
        raise SystemExit("umap-learn or scikit-learn is not installed: run  .venv\\Scripts\\python.exe -m pip install -r requirements.txt") from None
    with warnings.catch_warnings(), threadpool_limits(1):
        warnings.simplefilter("ignore")
        broad = main_groups(best_mixture(flatten(x, 15, seed), BROAD, seed)) if len(x) > 1000 else np.zeros(len(x), int)
        topics, used, done, started = np.empty(len(x), np.int64), 0, 0, time.time()
        for b in range(broad.max() + 1):
            rows = np.flatnonzero(broad == b)
            inside = np.zeros(len(rows), int) if len(rows) < 12 else main_groups(best_mixture(flatten(x[rows], 10, seed), [round(len(rows) / size) for size in sizes], seed))
            topics[rows] = inside + used
            used += inside.max() + 1
            done += len(rows)
            if log:
                log.info(f"  broad group {b + 1} of {broad.max() + 1}{time_left(done, len(x), time.time() - started)}")
    return topics


def kmeans_topics(x, number, seed):
    """As many topics by spherical k-means, the simpler method: 50 broad groups, then topics inside each."""
    import numpy as np
    faiss = faiss_module()

    def group(rows, k):
        means = faiss.Kmeans(x.shape[1], k, niter=20, seed=seed, spherical=True, min_points_per_centroid=1, max_points_per_centroid=256)
        means.train(x[rows])
        return np.unique(means.index.search(x[rows], 1)[1][:, 0], return_inverse=True)[1].reshape(-1)

    everything = np.arange(len(x))
    broad = group(everything, 50) if len(x) > 1000 else np.zeros(len(x), int)
    topics, used = np.empty(len(x), np.int64), 0
    for b in range(broad.max() + 1):
        rows = everything[broad == b]
        inside = group(rows, max(1, min(len(rows), round(number * len(rows) / len(x)))))
        topics[rows] = inside + used
        used += inside.max() + 1
    return topics


def book_order(book, size=10):
    """Groups of `size` passages that follow each other in one book."""
    import numpy as np
    first = np.maximum.accumulate(np.where(np.r_[True, book[1:] != book[:-1]], np.arange(len(book)), 0))
    return np.cumsum((np.arange(len(book)) - first) % size == 0) - 1


def pairs(labels):
    """The number of pairs of rows that share a group."""
    import numpy as np
    n = np.unique(labels, return_counts=True)[1].astype(np.int64)
    return int((n * (n - 1) // 2).sum())


def similarity(x, labels):
    """The mean cosine of two different rows of one group, over all such pairs."""
    import numpy as np
    order = np.argsort(labels, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(labels[order]) > 0])
    sums = np.stack([x[order[a:b]].sum(axis=0, dtype=np.float64) for a, b in zip(starts, np.r_[starts[1:], len(order)], strict=True)])
    return float(((sums ** 2).sum() - (x.astype(np.float64) ** 2).sum()) / 2 / pairs(labels))


def named_by(texts, terms):
    """{term: the rows of the texts that name it}, as names_option decides; only texts that hold every word of a term are looked at."""
    words = {term: set(re.findall(r"\w+", term.lower())) for term in terms}
    wanted, where = set().union(*words.values()) if words else set(), {}
    for row, text in enumerate(texts):
        for word in wanted.intersection(re.findall(r"\w+", text.lower())):
            where.setdefault(word, set()).add(row)
    return {term: [row for row in sorted(set.intersection(*(where.get(word, set()) for word in parts))) if names_option(texts[row], term)] if parts else [] for term, parts in words.items()}


def same_term(labels, named):
    """Of the pairs of passages that name the same term, the share in one topic; every term counts once."""
    usable = [rows for rows in named.values() if TERM_PASSAGES[0] <= len(rows) <= TERM_PASSAGES[1]]
    return sum(pairs(labels[rows]) / (len(rows) * (len(rows) - 1) / 2) for rows in usable) / len(usable) if usable else None


def describe(labels, other, judge, book, named):
    """The figures of one grouping; `other` is the grouping from another start, or None."""
    import numpy as np
    sizes, books = np.bincount(labels), np.zeros((labels.max() + 1, book.max() + 1), bool)
    books[labels, book] = True
    large = sizes >= 3
    return {"topics": len(sizes), "median_size": float(np.median(sizes)), "largest": int(sizes.max()), "passages_in_topics_of_3_to_25": float(sizes[large & (sizes <= 25)].sum() / len(labels)),
            "similarity": similarity(judge, labels), "two_starts": None if other is None else agreement(labels, other),
            "same_book": pairs(labels * (int(book.max()) + 1) + book) / pairs(labels), "several_books": float((books[large].sum(axis=1) > 1).mean()) if large.any() else None,
            "same_term": same_term(labels, named)}


def compare_groups(x, topics, seed):
    """(the topics with at least 3 passages, {topic: its comparison groups}): the centres of the topics are grouped as the passages were; a topic may join a second group."""
    import numpy as np
    sizes = np.bincount(topics)
    kept = np.flatnonzero(sizes >= 3)
    centres = unit(np.stack([x[topics == t].mean(axis=0) for t in kept])).astype(np.float32)
    first = raptor_topics(centres, seed, sizes=COMPARED)
    second = second_groups(centres, first)
    return kept, {int(t): {int(a), *([int(b)] if b >= 0 else [])} for t, a, b in zip(kept, first, second, strict=True)}


def place_of(rows, topics, groups):
    """The topic that names a term in the most passages (at least 2), or None; only topics that are in a comparison group."""
    from collections import Counter
    counts = Counter(t for t in topics[rows].tolist() if t in groups)
    best = max(counts, key=lambda t: (counts[t], -t), default=None)
    return best if best is not None and counts[best] >= 2 else None


def look_alikes(couples, topics, groups, named):
    """For couples of terms: how many have a topic each, and of these the share in the same topic, in one comparison group but different topics, and named together by one passage."""
    found = [(place_of(named[a], topics, groups), place_of(named[b], topics, groups), bool(set(named[a]) & set(named[b]))) for a, b in couples]
    found = [f for f in found if f[0] is not None and f[1] is not None]
    share = lambda kept: sum(kept) / len(found) if found else None                                # noqa: E731
    return {"couples": len(couples), "with_topics": len(found), "same_topic": share([a == b for a, b, _ in found]),
            "same_comparison_group": share([a != b and bool(groups[a] & groups[b]) for a, b, _ in found]), "named_by_one_passage": share([both for *_, both in found])}


def couples_of(questions, predictions, rng):
    """The couples of answer options that are looked up: right and wrong options of one question, as many of different questions, and (per model) the right option and the wrong one it chose."""
    own = [(q["options"][q["answer"]], text) for q in questions for letter, text in q["options"].items() if letter != q["answer"]]
    order = rng.permutation(len(own)).tolist()
    out = {"right_and_wrong_option": own, "options_of_different_questions": [(own[i][0], own[j][1]) for i, j in enumerate(order) if i // 3 != j // 3]}
    for model, answers in predictions.items():
        wrong = [(q, answers[q["id"]]["pred"]) for q in questions if answers[q["id"]]["pred"] not in (None, q["answer"])]
        out[f"right_and_chosen_by_{model}"] = [(q["options"][q["answer"]], q["options"][letter]) for q, letter in wrong if letter in q["options"]]
    return out


def examples(texts, ids, topics, kept, groups, rng):
    """The text of examples.txt: 15 topics by chance and 8 comparison groups with their topics."""
    import numpy as np
    sizes = np.bincount(topics)

    def topic(t, count, indent):
        rows = np.flatnonzero(topics == t)
        books = {ids[r].rsplit("-", 1)[0] for r in rows}
        chosen = rows[np.linspace(0, len(rows) - 1, min(count, len(rows))).astype(int)]
        return [f"{indent}Topic {t} ({len(rows)} passages, {len(books)} books)", *(f"{indent}  {ids[r]}: " + " ".join(texts[r].split()[:28]) for r in chosen)]

    out = ["PART 1. Topics picked by chance. Is each one about one thing? Do several books speak in it?", ""]
    for t in rng.permutation(np.flatnonzero((sizes >= 4) & (sizes <= 25)))[:15].tolist():
        out += [*topic(t, 5, ""), ""]
    members = {}
    for t in kept.tolist():
        for g in groups[t]:
            members.setdefault(g, []).append(t)
    out += ["PART 2. Comparison groups picked by chance. Would a doctor want to tell these topics apart?", ""]
    usual = [g for g in sorted(members) if 3 <= len(members[g]) <= 9]
    for number, g in enumerate(rng.permutation(usual)[:8].tolist(), 1):
        out.append(f"Comparison group {number} ({len(members[g])} topics)")
        for t in members[g]:
            out += topic(t, 2, "  ")
        out.append("")
    return "\n".join(out) + "\n"


def show(report):
    """The report as the lines the command prints."""
    percent = lambda value: "–" if value is None else f"{100 * value:.1f}%"                       # noqa: E731
    number = lambda value: "–" if value is None else f"{value:.3f}"                               # noqa: E731
    print(f"\n{report['passages']:,} passages of {report['books']} textbooks\n\n1. Are the topics clear and stable, and do they join several books?")
    print(f"   {'grouping':20} {'topics':>7} {'size':>5} {'similarity':>11} {'two starts':>11} {'same book':>10} {'several books':>14} {'same term':>10}")
    for name, g in report["groupings"].items():
        print(f"   {name:20} {g['topics']:>7,} {g['median_size']:>5.0f} {number(g['similarity']):>11} {number(g['two_starts']):>11} {percent(g['same_book']):>10} {percent(g['several_books']):>14} "
              f"{percent(g['same_term']):>10}")
    print(f"   {'by chance':20} {'':>7} {'':>5} {number(report['chance']['similarity']):>11} {number(0.0):>11} {percent(report['chance']['same_book']):>10} {'':>14} {percent(report['chance']['same_term']):>10}")
    c = report["comparison_groups"]
    print(f"\n2. Do look-alike conditions land next to each other? ({c['groups']:,} comparison groups of {c['topics']:,} topics; {percent(c['topics_in_two_groups'])} of the topics in two)")
    print(f"   {'couples of answer options':34} {'found':>6} {'same topic':>11} {'same group':>11} {'one passage names both':>23}")
    for name, k in report["look_alikes"].items():
        print(f"   {name.replace('_', ' '):34} {k['with_topics']:>6} {percent(k['same_topic']):>11} {percent(k['same_comparison_group']):>11} {percent(k['named_by_one_passage']):>23}")


def textbook_check_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main textbook-check", description="Do the textbook passages form clear, stable topics that join several books, and do look-alike conditions land "
                                 "next to each other? Free: no model is called. It needs the two indexes and the textbook passages.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restart", action="store_true", help="make every grouping again")
    ap.add_argument("--data", default="data")
    ap.add_argument("--results", default="results")
    a = ap.parse_args(argv)
    if a.seed < 0:
        raise SystemExit("--seed must be at least 0")
    folder = os.path.join(a.data, "processed", "topics")
    os.makedirs(folder, exist_ok=True)
    with locked(folder):
        return textbook_check(a, folder)


def saved_grouping(folder, name, make, log):
    """The labels in <name>.npy, or made now and saved."""
    import numpy as np
    path = os.path.join(folder, f"{name.replace(' ', '-')}.npy")
    if os.path.isfile(path):
        log.info(f"{name}: already made")
        return np.load(path)
    log.info(f"{name}: grouping")
    labels = make()
    with open(path + ".partial", "wb") as f:                # the name is given when the file is whole
        np.save(f, labels)
    os.replace(path + ".partial", path)
    return labels


def textbook_check(a, folder):
    """Groups, measures and saves (the work of `textbook-check` once its folder is locked)."""
    import numpy as np
    log, started = get_logger("textbook-check"), time.time()
    source = corpus_inputs(a.data, ["textbooks"])["textbooks"]
    log.info("checking the index files (about 10 GB are read)")
    vectors, ids = {}, None
    for encoder in ("medcpt", "bge"):
        where, section = committed_index(a.data, encoder)
        low, high = section["row_ranges"]["textbooks"]
        with open(os.path.join(where, "ids.txt"), encoding="utf-8") as f:
            names = [line.rstrip("\n") for n, line in enumerate(f) if low <= n < high]
        if ids not in (None, names):
            raise SystemExit("the MedCPT and the BGE index hold different passages; rebuild the older one with build-index")
        ids = names
        vectors[encoder] = unit(np.asarray(np.load(os.path.join(where, "embeddings.npy"), mmap_mode="r")[low:high], np.float32))
    chunks = {c["id"]: c["text"] for _, c in read_chunks(a.data, ["textbooks"])}
    texts = [chunks[i] for i in ids]
    book = np.unique([i.rsplit("-", 1)[0] for i in ids], return_inverse=True)[1].reshape(-1)
    settings = {"seed": a.seed, "textbooks": source["sha256"], "method": "UMAP 10 dimensions, Gaussian mixture, BIC, two passes", "broad": list(BROAD), "sizes": list(SIZES), "compared": list(COMPARED)}
    record = os.path.join(folder, "settings.json")
    if a.restart or not os.path.isfile(record):
        for name in os.listdir(folder):
            if name.endswith((".npy", ".npy.partial")):
                os.remove(os.path.join(folder, name))
        write_json(record, settings)
    elif read_json(record) != settings:
        raise SystemExit(f"{folder} holds groupings made with other settings: run with --restart to make them again")
    log.info(f"{len(ids):,} passages of {book.max() + 1} books")
    plain, clean = vectors["medcpt"], without_style(vectors["medcpt"], book)
    made = {"book order": [book_order(book)]}
    for name, x in (("as in RAPTOR", plain), ("book style removed", clean)):
        made[name] = [saved_grouping(folder, f"{name} {start + 1}", lambda x=x, start=start: raptor_topics(x, a.seed + start, log), log) for start in (0, 1)]
    number = int(made["book style removed"][0].max()) + 1
    made["k-means"] = [saved_grouping(folder, f"k-means {start + 1}", lambda start=start: kmeans_topics(clean, number, a.seed + start), log) for start in (0, 1)]
    log.info("looking up the answer options in the books")
    questions = [q for q in load_questions(a.data, "medqa", "validation") if usable_for_mention(q)]
    predictions = {m: {r["id"]: r for r in read_jsonl(os.path.join(a.results, "validation", run_path(m, "proposed", k), "predictions.jsonl"))} for m, k in CHOSEN_K.items()}
    named = named_by(texts, sorted({text for q in questions for text in q["options"].values()}))
    rng = np.random.default_rng(a.seed)
    topics, mixed = made["book style removed"][0], rng.permutation(made["book style removed"][0])
    kept, groups = compare_groups(clean, topics, a.seed)
    report = {"settings": settings, "passages": len(ids), "books": int(book.max()) + 1, "terms": sum(TERM_PASSAGES[0] <= len(rows) <= TERM_PASSAGES[1] for rows in named.values()),
              "groupings": {name: describe(made[name][0], made[name][1] if len(made[name]) > 1 else None, vectors["bge"], book, named) for name in GROUPINGS},
              "chance": {"similarity": similarity(vectors["bge"], mixed), "same_book": pairs(book) / (len(book) * (len(book) - 1) / 2), "same_term": same_term(mixed, named)},
              "comparison_groups": {"topics": len(kept), "groups": len(set().union(*groups.values())), "topics_in_two_groups": sum(len(g) > 1 for g in groups.values()) / len(groups)},
              "look_alikes": {name: look_alikes(couples, topics, groups, named) for name, couples in couples_of(questions, predictions, rng).items()}}
    write_json(os.path.join(folder, "report.json"), report)
    write_text(os.path.join(folder, "examples.txt"), examples(texts, ids, topics, kept, groups, rng))
    show(report)
    print(f"\nreport: {os.path.join(folder, 'report.json')}\nexamples to read: {os.path.join(folder, 'examples.txt')}\ntime: {(time.time() - started) / 60:.0f} minutes")
    return 0
