"""The question sets of this study, prepared by one set of rules (build_splits): each is raw files under data/raw/evaluation/<set>/ and, processed,
data/processed/evaluation/<set>/{train,validation,test}.jsonl (one question per line: id, dataset, split, question, options, answer letter, meta_info,
source_index; committed) with report.json (the source, every rule and check, the counts per split; committed). The test split is never filtered: a problem
there stops the command. Raw files are untouched, checked by SHA-256 and git-ignored.

MedQA (from the base paper, RAG², Sohn et al., NAACL 2025, Section 4.1, Table 1 and Appendix A.2): MedQA-US (Jin et al. 2021), USMLE questions in English,
the four-option version; the paper's splits are train 10,178 / validation 1,272 / test 1,273, and the test split is the one evaluated. No oracle documents
come with it. Checked on 2026-12-03 (her laptop): the processed test split is identical, question by question, to MIRAGE's copy of MedQA (Xiong et al.,
Findings of ACL 2024), 1,273 of 1,273.
  python -m src.main prepare-medqa     raw: the Hugging Face dataset awinml/medqa (config "questions") at one pinned dataset commit, with manifest.json

The cardiovascular subset of MedQA (the supervisor's) was used on validation from 2026-12-16 and removed with its code and results on 2026-12-19.
"""

import argparse
import os
from collections import Counter, defaultdict

from src import utils
from src.utils import clean_text, file_sha256, get_logger, read_jsonl, write_json, write_jsonl


PAPER = "RAG², Sohn et al., NAACL 2025, Table 1 and Section 4.1"
EVALUATION = "evaluation"      # data/raw/evaluation/<set>/ and data/processed/evaluation/<set>/: every question set, in its raw and its processed form
DATASETS = {"medqa": {"split": "test", "size": 1273}}      # the sets evaluated: the test split and its size (MedQA: in the paper)
PAPER_SPLITS = {"train": 10178, "validation": 1272, "test": 1273}

MEDQA_REPO = "awinml/medqa"
MEDQA_REVISION = "afdb980b627374a7f10a0a11ed68455596c52742"     # the dataset commit downloaded on 2026-12-03 (her laptop)
MEDQA_SHA256 = {"test": "c3b905ccfa66152dc25afbcb2c10e86c0bdb208824f0658fcdb2c040f60a2beb",      # the raw files of that commit;
                "validation": "774bbd90103af43badbe8d5294e336443573fc37b918763920b8fc3b3df581d9",  # other bytes are refused
                "train": "3a65baf760f17c395058d6699315a7ce8aa767c50cb193fea87ceb94dd790324"}
MEDQA_SPLITS = ("test", "validation", "train")          # the test split first: the other two are checked against it
LETTERS = ["A", "B", "C", "D"]
UNUSABLE = ("options_not_A_to_D", "empty_question", "empty_option", "answer_not_an_option")
TRANSFORMATIONS = [
    "text: Unicode NFC (canonical composition only: no character changes its meaning; NFKC is not used because it would turn m² into m2)",
    "text: zero-width characters and soft hyphens removed; other control characters replaced by a space",
    "text: every run of whitespace (spaces, tabs, line breaks) replaced by one space; leading and trailing spaces removed",
    "fields kept: question, options A-D, the answer letter (answer_idx), meta_info (step1 or step2&3), the row number in the raw file; "
    "dropped: the answer text (checked against the option it names, then redundant) and metamap_phrases (derived keywords)",
    "unusable question (options not exactly A-D, an empty question or option, an answer letter that is not an option): removed "
    "from train and validation; in test it stops the command",
    "exact duplicate (same question and options after cleaning, ignoring case): later copies removed from train and validation, "
    "flagged in test",
    "train or validation question that duplicates a test question exactly: removed (it would leak the test question); same question "
    "with other options: flagged",
]


def raw_folder(data, name):
    """data/raw/evaluation/<dataset>/: the untouched source files of a question set."""
    return os.path.join(data, "raw", EVALUATION, name)


def question_file(data, name, split=None):
    """data/processed/evaluation/<dataset>/<split>.jsonl (the evaluated split unless `split` is given)."""
    return os.path.join(data, "processed", EVALUATION, name, f"{split or DATASETS[name]['split']}.jsonl")


def load_questions(data, name, split=None):
    path = question_file(data, name, split)
    if not os.path.isfile(path):
        raise SystemExit(f"{path} is not there: run python -m src.main prepare-medqa first")
    return read_jsonl(path)


def medqa_record(split, index, row, dataset="medqa", letters=LETTERS):
    """(record or None, problems) for one raw row. Problems in UNUSABLE make the question unusable; the others are flags."""
    qid = f"{dataset}-{split}-{index:05d}"
    raw_options = row.get("options")
    if not isinstance(raw_options, dict):
        return None, ["options_not_A_to_D"]
    options = {str(k).strip(): clean_text(v) for k, v in raw_options.items()}
    question, answer = clean_text(row.get("question") or ""), str(row.get("answer_idx") or "").strip()
    problems = []
    if list(options) != letters:
        problems.append("options_not_A_to_D")
    if not question:
        problems.append("empty_question")
    if not all(options.values()):
        problems.append("empty_option")
    if answer not in options:
        problems.append("answer_not_an_option")
    elif clean_text(row.get("answer") or "") != options[answer]:
        problems.append("answer_text_differs")
    if len({v.casefold() for v in options.values()}) < len(options):
        problems.append("duplicate_options")
    record = {"id": qid, "dataset": dataset, "split": split, "question": question, "options": options, "answer": answer,
              "meta_info": row.get("meta_info"), "source_index": index}
    return record, problems


def listing(ids):
    """A count and the first 20 ids (the whole list follows from the raw file and these rules)."""
    return {"count": len(ids), "first_ids": ids[:20]}


def build_medqa(raw):
    """MedQA's sets and facts: build_splits with its name, four options and the paper's sizes."""
    return build_splits(raw, "medqa", LETTERS, PAPER_SPLITS)


def build_splits(raw, dataset, letters, sizes):
    """({split: [record, ...]}, {split: facts}) from {split: [raw row, ...]}. The test split is processed first and never filtered:
    an unusable test question stops everything. The same rules for every dataset of the study."""
    sets, facts, test_keys, test_questions, validation_keys = {}, {}, set(), set(), set()
    for split in MEDQA_SPLITS:
        kept, removed, flags, seen, changed = [], defaultdict(list), defaultdict(list), set(), Counter()
        for index, row in enumerate(raw[split]):
            record, problems = medqa_record(split, index, row, dataset, letters)
            qid = f"{dataset}-{split}-{index:05d}"
            unusable = [p for p in problems if p in UNUSABLE]
            if unusable:
                if split == "test":
                    raise SystemExit(f"{qid} is unusable ({', '.join(unusable)}); the test split is never filtered, so nothing was written")
                removed["unusable"].append(qid)
                continue
            for p in problems:
                flags[p].append(qid)
            changed["question"] += record["question"] != row["question"]
            changed["options"] += list(record["options"].values()) != list(row["options"].values())
            key = (record["question"].casefold(), tuple(v.casefold() for v in record["options"].values()))
            if key in seen:
                (flags if split == "test" else removed)["duplicate_in_split"].append(qid)
                if split != "test":
                    continue
            if split != "test":
                if key in test_keys:
                    removed["duplicate_of_test"].append(qid)
                    continue
                if key[0] in test_questions:
                    flags["same_question_as_test_other_options"].append(qid)
                if split == "train" and key in validation_keys:
                    flags["duplicate_of_validation"].append(qid)
            seen.add(key)
            kept.append(record)
        if split == "test":
            test_keys, test_questions = set(seen), {k[0] for k in seen}
        if split == "validation":
            validation_keys = set(seen)
        sets[split] = kept
        facts[split] = {"raw_rows": len(raw[split]), "paper_size": sizes[split], "written": len(kept),
                        "removed": {k: listing(v) for k, v in sorted(removed.items())},
                        "flagged": {k: listing(v) for k, v in sorted(flags.items())},
                        "changed_by_cleaning": dict(changed),
                        "answer_letters": dict(sorted(Counter(r["answer"] for r in kept).items())),
                        "meta_info": dict(sorted(Counter(str(r["meta_info"]) for r in kept).items()))}
    return sets, facts


def pick_medqa(names, revision):
    """{split: path} of the three question files in the dataset's file list."""
    files = {}
    for split in MEDQA_SPLITS:
        found = [n for n in names if n.startswith("questions/") and n.rsplit("/", 1)[-1] == f"{split}.jsonl"]
        if len(found) != 1:
            raise SystemExit(f"{MEDQA_REPO}@{revision[:12]}: no single questions/{split}.jsonl ({found})")
        files[split] = found[0]
    return files


def prepare_medqa_main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m src.main prepare-medqa", description="MedQA's train, validation and test splits: "
                                 "raw download into data/raw/evaluation/medqa/, processed files and report.json into data/processed/evaluation/medqa/.")
    ap.add_argument("--data", default="data")
    ap.add_argument("--revision", default=MEDQA_REVISION, help="the dataset commit to download (default: the pinned one)")
    ap.add_argument("--refresh", action="store_true", help="download again even when the raw files are there")
    a = ap.parse_args(argv)
    log = get_logger("prepare-medqa")
    paths, manifest = utils.hf_download(raw_folder(a.data, "medqa"), MEDQA_REPO, "questions", a.revision, pick_medqa,
                                        MEDQA_SPLITS, MEDQA_SHA256, a.refresh, log)
    sets, facts = build_medqa({split: read_jsonl(path) for split, path in paths.items()})
    if len(sets["test"]) != DATASETS["medqa"]["size"]:
        raise SystemExit(f"the test split has {len(sets['test'])} questions, the paper {DATASETS['medqa']['size']}: nothing was written")
    for split in ("train", "validation", "test"):
        path = question_file(a.data, "medqa", split)
        write_jsonl(path, sets[split])
        facts[split].update({"file": os.path.relpath(path, a.data).replace("\\", "/"), "sha256": file_sha256(path)})
        log.info(f"medqa {split}: {facts[split]['raw_rows']} raw rows -> {len(sets[split])} questions -> {path}")
    source = {"repo": MEDQA_REPO, "config": manifest["config"], "revision": manifest["revision"], "raw_files": manifest["files"]}
    write_json(os.path.join(os.path.dirname(question_file(a.data, "medqa")), "report.json"),
               {"source": source, "paper": PAPER, "transformations": TRANSFORMATIONS, "splits": facts})
    return 0
