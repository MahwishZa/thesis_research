"""Acceptance tests: the research requirement that the data are the base paper's MedQA (RAG², Sohn et al., NAACL 2025, Table 1).
The processed train, validation and test splits have the paper's sizes and the fingerprints their report records; the report names
the pinned dataset commit and raw files; every question is well formed with four options; ids are unique; no test question is
copied into train or validation. The textbook corpus report (once committed) names the pinned raw file and the sliding window's limits.
The index report (once committed) was made by MedCPT's article encoder from exactly the committed corpus: one row per chunk."""
import glob
import json
import logging
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipelines import no_retrieval  # noqa: E402
from src.data.preprocessing import MEDQA_REVISION, MEDQA_SHA256, MEDQA_SPLITS, PAPER_SPLITS, question_file  # noqa: E402
from src.retrieval.corpus import CPG_SHA256, CPG_URL, MAX_WORDS, OVERLAP_WORDS, PUBMED_BASELINE, SOURCES, TEXTBOOKS_SHA256  # noqa: E402
from src.retrieval.retriever import search_problem  # noqa: E402
from src.utils import file_sha256, read_jsonl  # noqa: E402

DATA = ROOT / "data"


# ---- The state of the whole pipeline on the researcher's machine: every built file checked against the fingerprint its report holds, every saved
# search, and every run. check_pipeline returns [(level, stage, detail)] with level "ok", "TODO" (not built yet, stopped or partial: not a fault)
# or "PROBLEM" (a file that is missing, changed, made from other files, or torn). The test below fails on a PROBLEM; `python -m tests.acceptance
# --status [--quick]` prints the whole table. ----
INDEXES = ("medcpt",)


def load(path):
    """The JSON file, or None when it is not there."""
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def file_state(path, expected, hash_it=True):
    """"ok", or why not: "missing", "changed" (other bytes than the report records)."""
    if not os.path.isfile(path):
        return "missing"
    return "ok" if not hash_it or file_sha256(path) == expected else "changed"


def ends_with_newline(path):
    with open(path, "rb") as f:
        f.seek(-1, os.SEEK_END)
        return f.read(1) == b"\n"


def check_pipeline(data="data", results="results", quick=False):
    """[(level, stage, detail)] with level "ok", "TODO" or "PROBLEM"."""
    rows = []

    def add(level, stage, detail):
        rows.append((level, stage, detail))

    medqa = load(os.path.join(data, "processed", "medqa", "report.json"))
    questions = {}
    for split in MEDQA_SPLITS:
        path = question_file(data, "medqa", split)
        if medqa is None:
            questions[split] = None
            add("PROBLEM", f"medqa {split}", "no report; run prepare-medqa")
            continue
        state = file_state(path, medqa["splits"][split]["sha256"])
        questions[split] = file_sha256(path) if state == "ok" else None
        add("ok" if state == "ok" else "PROBLEM", f"medqa {split}",
            f"{medqa['splits'][split]['written']} questions" if state == "ok" else f"{state}; run prepare-medqa")
    corpus = load(os.path.join(data, "processed", "corpus", "report.json")) or {}
    for source in SOURCES:
        if source not in corpus:
            add("TODO", f"corpus {source}", f"not built; run build-corpus --source {source}")
            continue
        state = file_state(os.path.join(data, "processed", "corpus", f"{source}.jsonl"), corpus[source]["sha256"])
        add("ok" if state == "ok" else "PROBLEM", f"corpus {source}", f"{corpus[source]['chunks']:,} chunks" if state == "ok"
            else f"{state}; run build-corpus --source {source}")
    corpus_sha = {s: corpus[s]["sha256"] for s in SOURCES if s in corpus}
    leak = load(os.path.join(data, "processed", "corpus", "leakage.json"))
    if leak is None:
        add("TODO", "leakage check", "not run; run check-leakage")
    else:
        current = leak["corpus"] == corpus_sha and all(leak["question_files"].get(s) == questions[s] for s in MEDQA_SPLITS)
        add("ok" if current else "PROBLEM", "leakage check", "current" if current else "made from other files; run check-leakage")
    index = load(os.path.join(data, "processed", "index", "report.json")) or {}
    for name in INDEXES:
        if name not in index:
            add("TODO", f"index {name}", f"not built; run build-index --encoder {name}")
            continue
        states = [file_state(os.path.join(data, f["file"]), f["sha256"],
                             hash_it=not (quick and f["file"].endswith((".npy", ".bin")))) for f in index[name]["files"].values()]
        bad = [s for s in states if s != "ok"]
        older = {s: i["sha256"] for s, i in index[name]["corpus"].items()} != {s: corpus_sha.get(s) for s in index[name]["corpus"]}
        add("PROBLEM" if bad or older else "ok", f"index {name}",
            f"{index[name]['rows']:,} rows" if not (bad or older) else f"{bad[0] if bad else 'made from an older corpus'}; run build-index --encoder {name} --restart")
    retrieval = os.path.join(data, "processed", "retrieval")
    for meta_path in sorted(glob.glob(os.path.join(retrieval, "*", "*.json")) + glob.glob(os.path.join(retrieval, "*", "*", "*.json"))):
        relative = os.path.relpath(os.path.dirname(meta_path), retrieval).split(os.sep)         # [method] or [method, model] (a search from a model's reasoning)
        method, split = relative[0], os.path.basename(meta_path)[:-5]
        meta = load(meta_path)
        try:
            problem = search_problem(method, meta, index, questions.get(split), results)
        except SystemExit:
            problem = "not a method of this code"
        level = "PROBLEM" if problem else "TODO" if meta["limit"] else "ok"
        add(level, f"search {method} {split}" + (f" ({relative[1]})" if len(relative) > 1 else ""),
            f"{problem}; run retrieve --method {method} --split {split}" if problem
            else f"only the first {meta['limit']} questions (--limit); run retrieve without --limit" if meta["limit"]
            else f"top {meta['k']} for {meta['questions']} questions")
    for info_path in sorted(glob.glob(os.path.join(results, "*", "*", "*", "*", "run.json"))):
        info, folder = load(info_path), os.path.dirname(info_path)
        label = "/".join(folder.replace("\\", "/").split("/")[-4:])
        predictions = os.path.join(folder, "predictions.jsonl")
        torn = os.path.isfile(predictions) and os.path.getsize(predictions) > 0 and not ends_with_newline(predictions)
        level = "PROBLEM" if torn else "ok" if info["status"] == "complete" else "TODO"
        add(level, f"run {label}", f"{info['status']}, {info['answered']}/{info['of']} answered"
            + ("; half-written last line: the same command repairs it and resumes" if torn else "; run the same command to resume" if level == "TODO" else ""))
    return rows


def print_status(data="data", results="results", quick=False, out=print):
    """Prints the table of check_pipeline and returns 1 when there is a PROBLEM, else 0."""
    rows = check_pipeline(data, results, quick)
    for level, stage, detail in rows:
        out(f"{level:8s} {stage:34s} {detail}")
    problems = sum(1 for level, _, _ in rows if level == "PROBLEM")
    out(f"{len(rows)} checks: {problems} problems, {sum(1 for level, _, _ in rows if level == 'TODO')} to do")
    return 1 if problems else 0


class MedqaDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((DATA / "processed" / "medqa" / "report.json").read_text(encoding="utf-8"))
        cls.splits = {split: read_jsonl(question_file(str(DATA), "medqa", split)) for split in PAPER_SPLITS}

    def test_the_splits_have_the_papers_sizes_and_the_fingerprints_of_their_report(self):
        for split, size in PAPER_SPLITS.items():
            with self.subTest(split=split):
                facts = self.report["splits"][split]
                self.assertEqual((len(self.splits[split]), facts["written"], facts["paper_size"]), (size, size, size))
                self.assertEqual(DATA / facts["file"], Path(question_file(str(DATA), "medqa", split)))
                self.assertEqual(file_sha256(DATA / facts["file"]), facts["sha256"])
        self.assertEqual(self.report["splits"]["test"]["removed"], {})

    def test_the_report_names_the_pinned_dataset_commit_and_raw_files(self):
        source = self.report["source"]
        self.assertEqual((source["repo"], source["config"], source["revision"]), ("awinml/medqa", "questions", MEDQA_REVISION))
        self.assertEqual({split: f["sha256"] for split, f in source["raw_files"].items()}, MEDQA_SHA256)

    def test_every_question_is_well_formed_and_every_id_is_used_once(self):
        ids = [q["id"] for questions in self.splits.values() for q in questions]
        self.assertEqual(len(ids), len(set(ids)))
        for split, questions in self.splits.items():
            for q in questions:
                self.assertEqual((q["dataset"], q["split"], list(q["options"])), ("medqa", split, ["A", "B", "C", "D"]), q["id"])
                self.assertIn(q["answer"], q["options"], q["id"])
                self.assertTrue(q["question"] and all(q["options"].values()), q["id"])

    def test_no_test_question_is_copied_into_train_or_validation(self):
        key = lambda q: (q["question"].casefold(), tuple(v.casefold() for v in q["options"].values()))      # noqa: E731
        test = {key(q) for q in self.splits["test"]}
        for split in ("train", "validation"):
            self.assertFalse(test & {key(q) for q in self.splits[split]}, split)


class CorpusReportTests(unittest.TestCase):
    def test_the_textbook_corpus_comes_from_the_pinned_raw_file_with_the_chunking_limits(self):
        path = DATA / "processed" / "corpus" / "report.json"
        if not path.exists():
            self.skipTest("data/processed/corpus/report.json is not committed yet")
        report = json.loads(path.read_text(encoding="utf-8"))["textbooks"]
        self.assertEqual({k: f["sha256"] for k, f in report["source"]["raw_files"].items()}, TEXTBOOKS_SHA256)
        self.assertEqual((report["source"]["revision"], report["max_words"], report["overlap_words"]), (MEDQA_REVISION, MAX_WORDS, OVERLAP_WORDS))
        self.assertTrue(report["chunk_words_summary"]["max"] <= MAX_WORDS)
        self.assertEqual((report["books"], report["empty_books"], report["ids_unique"]), (18, [], True))

    def test_the_other_sources_name_their_raw_files_and_have_unique_chunks(self):
        path = DATA / "processed" / "corpus" / "report.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if "cpg" in report:
            self.assertEqual((report["cpg"]["source"]["url"], report["cpg"]["ids_unique"]), (CPG_URL, True))
            self.assertTrue(report["cpg"]["chunks"] > 0)
            if CPG_SHA256:
                self.assertEqual(report["cpg"]["source"]["raw_file"]["sha256"], CPG_SHA256)
        if "pubmed" in report:
            files = report["pubmed"]["source"]["files"]
            self.assertTrue(files and all(f["url"].startswith(PUBMED_BASELINE) and len(f["md5"]) == 32 for f in files.values()))
            self.assertEqual((report["pubmed"]["ids_unique"], report["pubmed"]["max_words"]), (True, MAX_WORDS))


class IndexReportTests(unittest.TestCase):
    def test_the_index_has_one_medcpt_row_per_chunk_of_the_committed_corpus(self):
        path = DATA / "processed" / "index" / "report.json"
        if not path.exists():
            self.skipTest("data/processed/index/report.json is not committed yet")
        index = json.loads(path.read_text(encoding="utf-8"))["medcpt"]
        corpus = json.loads((DATA / "processed" / "corpus" / "report.json").read_text(encoding="utf-8"))
        self.assertEqual((index["encoder"]["model"], index["dim"]), ("ncbi/MedCPT-Article-Encoder", 768))
        self.assertEqual({s: c["sha256"] for s, c in index["corpus"].items()}, {s: corpus[s]["sha256"] for s in index["sources"]})
        ends = [0] + [index["row_ranges"][s][1] for s in index["sources"]]
        self.assertEqual([index["row_ranges"][s] for s in index["sources"]], [[a, b] for a, b in zip(ends, ends[1:], strict=False)])
        self.assertEqual([b - a for a, b in zip(ends, ends[1:], strict=False)], [corpus[s]["chunks"] for s in index["sources"]])
        self.assertEqual(index["rows"], ends[-1])


class FrozenConfigurationTests(unittest.TestCase):
    def test_every_frozen_no_retrieval_configuration_is_still_the_one_the_code_and_files_make(self):
        path = ROOT / "results" / "final_protocol.json"
        if not path.exists():
            self.skipTest("results/final_protocol.json is not there: nothing is frozen")
        frozen = [r for r in json.loads(path.read_text(encoding="utf-8"))["runs"] if r["system"] == "no_retrieval"]
        if not frozen:
            self.skipTest("nothing is frozen yet (the restart of 2026-12-07 reset results/final_protocol.json)")
        for run in frozen:
            with self.subTest(model=run["model"], split=run["split"]):
                logging.disable(logging.NOTSET)                     # the test package silences INFO lines; this test reads them
                here = os.getcwd()
                os.chdir(ROOT)                                      # the fingerprint holds the data folder as typed: the default, "data"
                try:
                    with self.assertLogs("no_retrieval", "INFO") as logs:
                        no_retrieval.no_retrieval_main(["--model", run["model"], "--split", run["split"], "--dry-run"])
                finally:
                    os.chdir(here)
                    logging.disable(logging.INFO)
                self.assertEqual(logs.output[0].split("config_sha256 ")[1].split()[0], run["config_sha256"])


@unittest.skipUnless((DATA / "processed" / "index" / "medcpt" / "embeddings.npy").is_file(),
                     "the corpus and the index are built on the researcher's machine only (they are git-ignored)")
class PipelineStateTests(unittest.TestCase):
    def test_every_built_file_saved_search_and_run_matches_the_report_it_was_made_with(self):
        """The big index files are hashed only with FULL=1 (python -m unittest takes seconds without it)."""
        rows = check_pipeline(str(DATA), str(ROOT / "results"), quick=not os.environ.get("FULL"))
        self.assertEqual([f"{stage}: {detail}" for level, stage, detail in rows if level == "PROBLEM"], [])


if __name__ == "__main__":
    if "--status" in sys.argv:
        sys.exit(print_status(str(DATA), str(ROOT / "results"), quick="--quick" in sys.argv))
    unittest.main()
