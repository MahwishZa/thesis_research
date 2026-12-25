"""The status of the real data on the researcher's laptop, and the tests of that check.

  python -m tests.status --status [--quick]    every built file checked against the fingerprint its report holds, every saved search, every run
  python -m unittest tests.status              the research requirement that the data are the base paper's MedQA (RAG², Sohn et al., NAACL 2025, Table 1):
                                               the splits have the paper's sizes and the fingerprints their report records; the report names the pinned dataset
                                               commit and raw files; every question is well formed; ids are unique; no test question is copied into train or
                                               validation; the corpus and index reports name the pinned files; plus the tests of `check_pipeline` itself."""
import glob
import json
import logging
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils import file_sha256, read_jsonl, write_json  # noqa: E402
from tests.offline import FakeClient, QUESTIONS, SEARCH_CORPUS, SEARCH_QUERIES, build_fake_index, search, write_corpus, write_questions  # noqa: E402
from src.data.preprocessing import DATASETS, MEDQA_REVISION, MEDQA_SHA256, MEDQA_SPLITS, PAPER_SPLITS, question_file  # noqa: E402
from src.retrieval.corpus import GUIDELINES_REPO, MAX_WORDS, PUBMED_BASELINE, SOURCES, TEXTBOOKS_SHA256  # noqa: E402
from src.retrieval.retriever import METHOD_OF_FOLDER, search_problem  # noqa: E402
from src.models import model  # noqa: E402
from src.models.model import SHORT  # noqa: E402
from src.names import plain_search  # noqa: E402
from src.pipelines import no_retrieval  # noqa: E402
from src.pipelines import standard  # noqa: E402
from src.retrieval import corpus  # noqa: E402

DATA = ROOT / "data"


# ---- The state of the whole pipeline on the researcher's machine: every built file checked against the fingerprint its report holds, every saved
# search, and every run. check_pipeline returns [(level, stage, detail)] with level "ok", "TODO" (not built yet, stopped or partial: not a fault)
# or "PROBLEM" (a file that is missing, changed, made from other files, or torn). The test below fails on a PROBLEM; `python -m tests.status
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

    medqa = load(os.path.join(data, "processed", "evaluation", "medqa", "report.json"))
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
    audit = load(os.path.join(data, "processed", "corpus", "audit.json"))
    if audit is not None:                      # optional: when there is one, it must describe the corpus there is now (a stale one shows facts of an older corpus)
        current = audit["corpus"] == corpus_sha
        add("ok" if current else "TODO", "corpus audit", "current" if current else "made from another corpus; run audit-corpus")
    index = load(os.path.join(data, "processed", "index", "report.json")) or {}
    for name in INDEXES + tuple(n for n in index if n not in INDEXES):      # medcpt always; any other index (bge) when it was built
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
    for meta_path in sorted(glob.glob(os.path.join(retrieval, "*", "*", "*.json")) + glob.glob(os.path.join(retrieval, "*", "*", "*", "*.json"))):
        relative = os.path.relpath(os.path.dirname(meta_path), retrieval).split(os.sep)         # [dataset, method] or [dataset, method, model] (a search from a model's reasoning)
        dataset, method, split = relative[0], METHOD_OF_FOLDER.get(relative[1], relative[1]), os.path.basename(meta_path)[:-5]
        meta = load(meta_path)
        qfile = question_file(data, dataset, split) if dataset in DATASETS else ""
        try:
            problem = search_problem(method, meta, index, file_sha256(qfile) if os.path.isfile(qfile) else None, results)
        except SystemExit:
            add("TODO", f"search {'/'.join(relative)} {split}", "a search the study no longer uses: its folder in data/processed/retrieval can be deleted")
            continue
        level = "PROBLEM" if problem else "TODO" if meta["limit"] else "ok"
        again = f"retrieve --search {plain_search(method)}" + (f" --model {SHORT.get(relative[2], relative[2])}" if len(relative) > 2 else "") + f" --split {split}"
        add(level, f"search {dataset} {plain_search(method)} {split}" + (f" ({relative[2]})" if len(relative) > 2 else ""),
            f"{problem}; run {again}" if problem
            else f"only the first {meta['limit']} questions (--limit); run {again}" if meta["limit"]
            else f"top {meta['k']} for {meta['questions']} questions")
    for info_path in sorted(glob.glob(os.path.join(results, "**", "run.json"), recursive=True)):
        info, folder = load(info_path), os.path.dirname(info_path)
        label = os.path.relpath(folder, results).replace("\\", "/")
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
        cls.report = json.loads((DATA / "processed" / "evaluation" / "medqa" / "report.json").read_text(encoding="utf-8"))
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
        self.assertEqual((report["source"]["revision"], report["max_words"]), (MEDQA_REVISION, MAX_WORDS))
        self.assertEqual((report["chunking"], report["overlap_words"]), ("recursive", 0))
        self.assertTrue(report["chunk_words_summary"]["max"] <= MAX_WORDS)
        self.assertEqual((report["books"], report["empty_books"], report["ids_unique"]), (18, [], True))

    def test_the_other_sources_name_their_raw_files_and_have_unique_chunks(self):
        path = DATA / "processed" / "corpus" / "report.json"
        report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if "cpg" in report:
            self.assertEqual((report["cpg"]["source"]["repo"], report["cpg"]["ids_unique"]), (GUIDELINES_REPO, True))
            self.assertTrue(report["cpg"]["chunks"] > 0)
        if "pubmed" in report:
            files = report["pubmed"]["source"]["files"]
            self.assertTrue(files and all(f["url"].startswith(PUBMED_BASELINE) and len(f["md5"]) == 32 for f in files.values()))
            self.assertEqual((report["pubmed"]["ids_unique"], report["pubmed"]["max_words"]), (True, MAX_WORDS))
        if "pmc" in report:
            self.assertEqual((report["pmc"]["ids_unique"], report["pmc"]["max_words"]), (True, MAX_WORDS))
            self.assertTrue(report["pmc"]["chunks"] > 0 and report["pmc"]["articles_chunked"] > 0)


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
        path = ROOT / "results" / "protocol.json"
        if not path.exists():
            self.skipTest("results/protocol.json is not there: nothing is frozen")
        frozen = [r for r in json.loads(path.read_text(encoding="utf-8"))["test"]["runs"] if r["system"] == "no_retrieval"]
        if not frozen:
            self.skipTest("nothing is frozen yet (the restart of 2026-12-07 reset results/protocol.json)")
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


class PipelineCheckTests(unittest.TestCase):
    def build(self, d):
        """A small but complete pipeline in d: questions with their report, corpus, MedCPT index, search, leakage report, one finished run."""
        self.results = os.path.join(d, "results")
        questions = [{**q, "question": text} for q, text in zip(QUESTIONS, SEARCH_QUERIES, strict=True)]
        report = {"splits": {}}
        for split in ("train", "validation", "test"):
            path = write_questions(d, "medqa", questions, split)
            report["splits"][split] = {"sha256": file_sha256(path), "written": len(questions)}
        write_json(os.path.join(d, "processed", "evaluation", "medqa", "report.json"), report)
        write_corpus(d, SEARCH_CORPUS)
        build_fake_index(d)
        search(d, "--method", "medcpt.opt", "--k", "3")
        corpus.check_leakage_main(["--data", d])
        with mock.patch.object(model, "Client", FakeClient), mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": "x"}):
            standard.standard_main(["--model", "llama-3.1-8b-instruct", "--method", "medcpt.opt", "--k", "2", "--allow-paid", "--data", d,
                                            "--results", self.results, "--env-file", "no-such-file"])
        self.run_folder = os.path.join(self.results, "validation", "llama", "standard", "2-passages")

    def levels(self, d, **kwargs):
        return {stage: level for level, stage, _ in check_pipeline(d, self.results, **kwargs)}

    def test_a_complete_pipeline_has_nothing_to_do_and_no_problem(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            self.assertEqual({s: level for s, level in self.levels(d).items() if level != "ok"}, {})
            self.assertEqual(print_status(d, self.results, out=lambda line: None), 0)

    def test_a_corpus_audit_is_current_only_while_the_corpus_is_the_one_it_was_made_from(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            self.assertNotIn("corpus audit", self.levels(d))                                       # the audit is optional: no file, no row
            corpus.audit_corpus_main(["--data", d])
            self.assertEqual(self.levels(d)["corpus audit"], "ok")
            path = os.path.join(d, "processed", "corpus", "report.json")
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
            report["cpg"]["sha256"] = "0" * 64                                                     # the corpus was rebuilt after the audit
            write_json(path, report)
            self.assertEqual(self.levels(d)["corpus audit"], "TODO")

    def test_each_kind_of_damage_is_reported_as_a_problem_or_a_job_to_do(self):
        def append(path, data=b"\n"):
            with open(path, "ab") as f:
                f.write(data)
        corpus_file = lambda d: os.path.join(d, "processed", "corpus", "cpg.jsonl")                  # noqa: E731
        damage = {
            "a changed question file": (lambda d: append(os.path.join(d, "processed", "evaluation", "medqa", "test.jsonl"), b" "),
                                        {"medqa test": "PROBLEM", "leakage check": "PROBLEM", "search medqa standard validation": "ok"}),
            "a changed corpus file": (lambda d: append(corpus_file(d), b" "), {"corpus cpg": "PROBLEM"}),
            "a changed index file": (lambda d: append(os.path.join(d, "processed", "index", "medcpt", "ids.txt"), b"x"),
                                     {"index medcpt": "PROBLEM"}),
            "a missing index file": (lambda d: os.remove(os.path.join(d, "processed", "index", "medcpt", "ids.txt")), {"index medcpt": "PROBLEM"}),
            "a corpus rebuilt after the index": (lambda d: update_corpus_sha(d), {"index medcpt": "PROBLEM", "leakage check": "PROBLEM"}),
            "a partial search": (lambda d: search(d, "--method", "medcpt.opt", "--limit", "2"),
                                 {"search medqa standard validation": "TODO"}),
            "a search of other questions": (lambda d: edit_search_meta(d), {"search medqa standard validation": "PROBLEM"}),
            "a half-written answer": (lambda d: append(os.path.join(self.run_folder, "predictions.jsonl"), b'{"id": "q9", "pr'),
                                      {"run validation/llama/standard/2-passages": "PROBLEM"}),
            "a stopped run": (lambda d: stop_run(self.run_folder), {"run validation/llama/standard/2-passages": "TODO"}),
        }

        def update_corpus_sha(d):
            path = os.path.join(d, "processed", "corpus", "report.json")
            with open(path, encoding="utf-8") as f:
                report = json.load(f)
            report["cpg"]["sha256"] = "0" * 64
            write_json(path, report)

        def edit_search_meta(d):
            path = os.path.join(d, "processed", "retrieval", "medqa", "options", "validation.json")
            with open(path, encoding="utf-8") as f:
                meta = json.load(f)
            write_json(path, {**meta, "question_file_sha256": "0" * 64})

        def stop_run(folder):
            with open(os.path.join(folder, "run.json"), encoding="utf-8") as f:
                info = json.load(f)
            write_json(os.path.join(folder, "run.json"), {**info, "status": "stopped", "answered": 3})

        for name, (hurt, expected) in damage.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as d:
                self.build(d)
                hurt(d)
                levels = self.levels(d)
                for stage, level in expected.items():
                    self.assertEqual(levels[stage], level, stage)
                self.assertEqual(print_status(d, self.results, out=lambda line: None),
                                 1 if "PROBLEM" in expected.values() else 0)

    def test_quick_does_not_hash_the_large_index_files(self):
        with tempfile.TemporaryDirectory() as d:
            self.build(d)
            with open(os.path.join(d, "processed", "index", "medcpt", "embeddings.npy"), "ab") as f:
                f.write(b"\x00")
            self.assertEqual(self.levels(d, quick=True)["index medcpt"], "ok")
            self.assertEqual(self.levels(d)["index medcpt"], "PROBLEM")


if __name__ == "__main__":
    if "--status" in sys.argv:
        sys.exit(print_status(str(DATA), str(ROOT / "results"), quick="--quick" in sys.argv))
    unittest.main()
