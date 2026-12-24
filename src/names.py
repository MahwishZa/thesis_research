"""The names of the study: what to type in a command, what a command prints, and where a run is saved.

A run folder is results/<split>/<model>/<system>/<k>-passages (without retrieval: results/<split>/<model>/no-retrieval), with the same plain names as the commands.
Inside its settings a run records its search under an older code (for example hybrid.baseline). Those codes are part of the run's fingerprint, so they are never changed:
changing them would make the finished runs unreadable. This file is the only place that joins the two."""

import os
import re

from src.models.model import SHORT

# plain name (typed, and the folder)   recorded code        what a command prints
SEARCHES = (("standard",                      "medcpt.opt",       "Standard RAG"),
            ("reasoning-query",               "medcpt.rat",       "Reasoning query, simple search"),
            ("proposed",                      "hybrid.baseline",  "Proposed RAG"),
            ("proposed-without-reasoning",    "hybrid.ordinary",  "Proposed RAG without the reasoning query"),
            ("proposed-without-fusion",       "medcpt.baseline",  "Proposed RAG without fusion"),
            ("proposed-with-subqueries",      "hybrid.stepdown",  "Proposed RAG with sub-queries"),
            ("subqueries-without-fusion",     "medcpt.stepdown",  "Sub-queries without fusion"))
RANDOM = ("random-passages", "Random passages")                                   # the standard RAG with the passages of another question
NO_RETRIEVAL, SUBQUERIES = "no-retrieval", "subqueries"                           # the two folders that hold no passages
RECORDED = {name: recorded for name, recorded, _ in SEARCHES}
PLAIN = {recorded: name for name, recorded, _ in SEARCHES}
LABEL = {**{name: label for name, _, label in SEARCHES}, RANDOM[0]: RANDOM[1]}
READER = {"llama": "Llama", "mistral": "Mistral", "gpt": "GPT-4o-mini"}
SPLITS = ("validation", "test", "train")


def recorded_search(name):
    """The code a run records for the plain name typed by the researcher; a code is still accepted as it is."""
    return RECORDED.get(name, name)


def plain_search(recorded):
    return PLAIN.get(recorded, recorded)


def full_model(name):
    """llama -> llama-3.1-8b-instruct; a full model name stays as it is."""
    return {short: full for full, short in SHORT.items()}.get(name, name)


def run_path(model, system, k=None, min_score=None):
    """The folder of a run inside results/<split>: <model>/<system>[-cutoff-<score>]/<k>-passages; <model>/no-retrieval when k is None."""
    cut_off = "" if min_score is None else f"-cutoff-{min_score:g}"
    return os.path.join(model, system) if k is None else os.path.join(model, system + cut_off, f"{k}-passages")


def parse_run(folder):
    """What a run folder holds, read from its path: {split, model, system, cut, k}, or None when it is not a run folder of the study."""
    parts = os.path.normpath(folder).replace("\\", "/").split("/")
    passages = re.fullmatch(r"(\d+)-passages", parts[-1])
    k, parts = (passages[1], parts[:-1]) if passages else (None, parts)
    if len(parts) < 2 or parts[-2] not in READER:
        return None
    system, _, cut = parts[-1].partition("-cutoff-")
    if (system in LABEL) != bool(k) or (not k and system != NO_RETRIEVAL):
        return None
    return {"split": parts[-3] if len(parts) > 2 else "", "model": parts[-2], "system": system, "cut": cut or None, "k": k}


def run_label(folder):
    """A run folder in words: results/validation/llama/proposed/32-passages -> Llama, Proposed RAG, 32 passages."""
    found = parse_run(folder)
    if not found:                                                     # not a run of the study: its path, shortened
        return "/".join(os.path.normpath(folder).replace("\\", "/").split("/")[-4:])
    if not found["k"]:
        return f"{READER[found['model']]}, no retrieval"
    k, cut = found["k"], found["cut"]
    return f"{READER[found['model']]}, {LABEL[found['system']]}, {k} passage{'' if k == '1' else 's'}" + (f", score of at least {cut}" if cut else "")


def find_run(name, results="results"):
    """The folder of a run named in plain words, <model>/<system>/<passages>[/<split>]: llama/proposed/32, mistral/random-passages/32, llama/no-retrieval. The split is
    validation when it is not given. A folder is taken as it is."""
    if os.path.isdir(name):
        return name
    parts = name.replace("\\", "/").strip("/").split("/")
    split = parts.pop() if parts[-1] in SPLITS else "validation"
    if len(parts) == 2 and parts[0] in READER and parts[1] == NO_RETRIEVAL:
        folder = os.path.join(results, split, run_path(parts[0], NO_RETRIEVAL))
    elif len(parts) == 3 and parts[0] in READER and parts[1].partition("-cutoff-")[0] in LABEL and parts[2].isdigit():
        folder = os.path.join(results, split, run_path(parts[0], parts[1], parts[2]))
    else:
        raise SystemExit(f"{name!r} is neither a run folder nor a run name such as llama/proposed/32 or llama/no-retrieval. The systems are: {NO_RETRIEVAL}, "
                         + ", ".join(LABEL))
    if not os.path.isdir(folder):
        raise SystemExit(f"{name}: this run does not exist yet ({folder})")
    return folder
