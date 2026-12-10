"""System tests: the committed repository and the program as a whole. The layout is the researcher's (2026-12-03), every command
answers --help, and a dry run shows the prompt of a real question without a key."""
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tests  # noqa: E402
from src.main import COMMANDS  # noqa: E402
from src.models.model import MODELS  # noqa: E402
from src.utils import read_json  # noqa: E402
from src import runner, utils  # noqa: E402
from src.evaluation import metrics  # noqa: E402



# ---- The results READMEs, as a "golden file" check. results/<system>/README.md (one table of the finished validation and test runs of that
# system) and results/comparisons/README.md are NOT written by hand: they are generated here from the report.json of each run folder and the JSON
# files of results/comparisons/, so every number in them is copied from a saved report. The tests below fail when a committed README differs from
# what this writes; after new runs, `python -m tests.system --update-readmes` rewrites them. A stopped run or a train-split format check is
# not listed. A system without a finished run keeps its (empty) README. ----
SYSTEMS = {"no_retrieval": "E1, no retrieval (`no_retrieval`)",
           "standard": "E2, standard RAG (`standard`)",
           "baseline": "E3, the base-paper RAG² (`baseline`)",
           "proposed": "E4, the proposed method (`proposed`)"}
SPLITS = ("validation", "test")
NOTE = ("<!-- Written by `python -m tests.system --update-readmes` from the saved run reports; do not edit by hand. -->\n\n"
        "Accuracy is the share of questions answered correctly; an answer without a readable option letter counts as wrong. "
        "The interval is Wilson's 95% interval. Unreadable and cut off are answers without a readable letter and answers stopped by the "
        "2,048-token limit (both counted wrong).\n")


def tidy(lines):
    """The lines joined into one text, with no more than one blank line in a row and one newline at the end."""
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).rstrip("\n") + "\n"


def percent(x):
    return f"{100 * x:.1f}%"


def p_value(p):
    return "< 0.0001" if p < 0.0001 else f"{p:.4f}"


def run_reports(results, system):
    """[(folder relative to results, report)] of the finished validation and test runs of one system, in a fixed order: split, model, search, k."""
    found = []
    for path in glob.glob(os.path.join(results, system, "*", "*", "*", "report.json")):
        rep = read_json(path)
        if rep["status"] == "complete" and not rep["partial_run"] and rep["run"]["split"] in SPLITS:
            found.append((os.path.relpath(os.path.dirname(path), results).replace(os.sep, "/"), rep))
    models = list(MODELS)

    def order(item):
        run = item[1]["run"]
        retrieval = run.get("retrieval") or {}
        return (SPLITS.index(run["split"]), models.index(run["model"]) if run["model"] in models else len(models), retrieval.get("method", ""),
                retrieval.get("k", 0))
    return sorted(found, key=order)


def settings_of(runs):
    """The settings the runs were made with, as short phrases; a setting that differs between runs lists every value."""
    def values(get):
        return " / ".join(sorted({str(get(r)) for _, r in runs}))
    hosts = "; ".join(f"{m} on {h}" for m, h in sorted({(r["run"]["model"], ", ".join(r["run"]["model_settings"]["route"])) for _, r in runs}))
    return [f"prompt `{values(lambda r: r['run']['prompt'])}`", f"answer rule `{values(lambda r: r['answer_rule'])}`",
            f"temperature {values(lambda r: r['run']['model_settings']['temperature'])}", f"seed {values(lambda r: r['run']['model_settings']['seed'])}",
            f"output limit {values(lambda r: format(r['run']['model_settings']['max_tokens'], ','))} tokens", f"hosts: {hosts}"]


def system_readme(results, system):
    """The README text of one system, or None when it has no finished run."""
    runs = run_reports(results, system)
    if not runs:
        return None
    rag = system != "no_retrieval"
    lines = [f"# {SYSTEMS[system]}\n", NOTE]
    for split in SPLITS:
        rows = [(folder, r) for folder, r in runs if r["run"]["split"] == split]
        if not rows:
            continue
        first = rows[0][1]
        lines.append(f"\n## MedQA {split} ({first['questions']:,} questions)\n")
        lines.append(f"Always answering the most frequent letter scores {percent(first['majority_letter_accuracy'])}.\n")
        head = ["Model", *(["Search", "k", "Passages per question", "No passage"] if rag else []), "Accuracy", "95% interval", "Unreadable", "Cut off", "Run folder"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "|".join("---" for _ in head) + "|")
        for folder, r in rows:
            retrieval = r["run"].get("retrieval") or {}
            lo, hi = r["accuracy_95ci_wilson"]
            cells = [r["run"]["model"],
                     *([retrieval.get("method", ""), str(retrieval.get("k", "")), f"{r['passages_per_question']:.2f}",
                        str(r["questions_without_passages"])] if rag else []),
                     percent(r["accuracy"]), f"[{100 * lo:.1f}, {100 * hi:.1f}]", str(r["invalid_answers"]), str(r["truncated"]), f"`results/{folder}`"]
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("\nSettings of these runs (from their run.json): " + "; ".join(settings_of(runs)) + ".\n")
    return tidy(lines)


def label(folder):
    """results/<system>/<dataset>/<split>/<run> as `<system>/<run>`."""
    parts = folder.replace("\\", "/").split("/")
    return f"{parts[-4]}/{parts[-1]}"


def comparisons_readme(results):
    """The README text of results/comparisons, or None when there is no comparison file."""
    files = sorted(glob.glob(os.path.join(results, "comparisons", "*.json")))
    if not files:
        return None
    lines = ["# Paired comparisons\n", "<!-- Written by `python -m tests.system --update-readmes` from the JSON files in this folder; do not edit by hand. -->\n",
             "Each row compares two runs on the same questions: the difference is A minus B in percentage points; \"only A right\" and \"only B right\" "
             "count the questions that one run answered correctly and the other did not; p is McNemar's exact test, and Holm's p corrects it "
             "for the pairs tested together (one file = one family).\n"]
    for path in files:
        data = read_json(path)
        lines.append(f"\n## {os.path.basename(path)}\n")
        head = ["A", "B", "Split", "Questions", "Accuracy A", "Accuracy B", "Difference", "Only A right", "Only B right", "p", "Holm p"]
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "|".join("---" for _ in head) + "|")
        for r in data["pairs"]:
            cells = [f"`{label(r['a'])}`", f"`{label(r['b'])}`", r["split"], f"{r['questions']:,}", percent(r["accuracy_a"]), percent(r["accuracy_b"]),
                     f"{100 * r['difference']:+.1f} points", str(r["only_a_right"]), str(r["only_b_right"]), p_value(r["p_mcnemar"]), p_value(r["p_holm"])]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append(f"\nTest: {data['method']}; answer rule `{data['answer_rule']}`. Source: `results/comparisons/{os.path.basename(path)}`.\n")
    return tidy(lines)


def readmes(results):
    """{path: text} of every README that can be written from the saved results."""
    out = {os.path.join(results, system, "README.md"): system_readme(results, system) for system in SYSTEMS}
    out[os.path.join(results, "comparisons", "README.md")] = comparisons_readme(results)
    return {path: text for path, text in out.items() if text is not None}


def write_readmes(results):
    """Writes every README that can be made from the saved results; returns the paths written."""
    written = readmes(results)
    for path, text in written.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return sorted(written)


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.splitlines()


class ReadmeTableTests(unittest.TestCase):
    """results/<system>/README.md is written from report.json files, so every number in it can be traced to a run."""

    def report(self, results, system, folder, model_name="llama-3.1-8b-instruct", split="validation", correct=60, n=100, status="complete", partial=False, retrieval=None):
        run = {"system": system, "dataset": "medqa", "split": split, "model": model_name, "prompt": "p",
               "model_settings": {"temperature": 0.0, "seed": 0, "max_tokens": 2048, "route": ["host/fp8"]}}
        if retrieval:
            run["retrieval"] = retrieval
        data = {"run": run, "status": status, "partial_run": partial, "answer_rule": "standard", "questions": n, "answered": n, "correct": correct,
                "accuracy": correct / n, "accuracy_95ci_wilson": metrics.wilson(correct, n), "invalid_answers": 3, "truncated": 1,
                "majority_letter_accuracy": 0.277, "passages_per_question": 1.0 if retrieval else None, "questions_without_passages": 0 if retrieval else None}
        utils.write_json(os.path.join(results, system, "medqa", split, folder, "report.json"), data)

    def test_one_row_per_finished_run_in_a_fixed_order_and_no_stopped_or_train_run(self):
        with tempfile.TemporaryDirectory() as results:
            self.report(results, "no_retrieval", "mistral-small-3.2-24b-instruct", "mistral-small-3.2-24b-instruct", correct=81)
            self.report(results, "no_retrieval", "llama-3.1-8b-instruct", correct=67)
            self.report(results, "no_retrieval", "a-limit-check", status="stopped", partial=True, correct=1)
            self.report(results, "no_retrieval", "format-check", split="train", correct=2)
            text = system_readme(results, "no_retrieval")
            self.assertLess(text.index("llama-3.1-8b-instruct"), text.index("mistral-small-3.2-24b-instruct"))     # the order of MODELS, not of the disk
            self.assertIn("| llama-3.1-8b-instruct | 67.0% | [57.3, 75.4] | 3 | 1 | `results/no_retrieval/medqa/validation/llama-3.1-8b-instruct` |", text)
            self.assertNotIn("a-limit-check", text)
            self.assertNotIn("format-check", text)
            self.assertIn("27.7%", text)
            self.assertIn("output limit 2,048 tokens", text)
            self.assertIsNone(system_readme(results, "baseline"))                     # no finished run: nothing to write, the placeholder stays

    def test_a_rag_table_names_the_search_k_and_the_passages_given(self):
        with tempfile.TemporaryDirectory() as results:
            self.report(results, "baseline", "llama-3.1-8b-instruct__medcpt.baseline-k5", correct=70, retrieval={"method": "medcpt.baseline", "k": 5})
            text = system_readme(results, "baseline")
            self.assertIn("| Model | Search | k | Passages per question | No passage | Accuracy |", text)
            self.assertIn("| llama-3.1-8b-instruct | medcpt.baseline | 5 | 1.00 | 0 | 70.0% |", text)

    def test_comparisons_show_the_difference_in_points_and_tiny_p_values_as_a_bound(self):
        with tempfile.TemporaryDirectory() as results:
            pair = {"a": "results/no_retrieval/medqa/validation/m1", "b": "results/standard/medqa/validation/m2__medcpt-k1", "split": "validation",
                    "questions": 1272, "accuracy_a": 0.814, "accuracy_b": 0.805, "difference": 0.009, "only_a_right": 30, "only_b_right": 19,
                    "p_mcnemar": 0.00001, "p_holm": 0.1234567}
            utils.write_json(os.path.join(results, "comparisons", "x.json"), {"method": "McNemar", "answer_rule": "standard", "pairs": [pair]})
            text = comparisons_readme(results)
            self.assertIn("| `no_retrieval/m1` | `standard/m2__medcpt-k1` | validation | 1,272 | 81.4% | 80.5% | +0.9 points | 30 | 19 | < 0.0001 | 0.1235 |", text)
            self.assertIsNone(comparisons_readme(os.path.join(results, "none")))

    def test_only_the_readmes_with_results_are_written(self):
        with tempfile.TemporaryDirectory() as results:
            self.report(results, "no_retrieval", "llama-3.1-8b-instruct")
            self.assertEqual(len(write_readmes(results)), 1)
            self.assertEqual(sorted(os.listdir(os.path.join(results, "no_retrieval"))), ["README.md", "medqa"])
            self.assertFalse(os.path.exists(os.path.join(results, "baseline")))
            self.assertFalse(os.path.exists(os.path.join(results, "comparisons")))


class WorkspaceTests(unittest.TestCase):
    def test_the_top_level_is_the_one_fixed_for_the_new_direction(self):
        top = {p.split("/")[0] for p in tracked()}
        self.assertEqual(top, {".claude", ".gitattributes", ".gitignore", "README.md", "data", "requirements.txt", "results", "src",
                               "tests"})

    def test_the_data_folder_holds_the_processed_medqa_splits_their_report_and_the_datasheet(self):
        data = sorted(p[len("data/"):] for p in tracked() if p.startswith("data/"))
        required = ["DATASHEET.md", *(f"processed/medqa/{f}" for f in ("report.json", "test.jsonl", "train.jsonl", "validation.jsonl"))]
        optional = ["processed/corpus/report.json", "processed/corpus/leakage.json", "processed/corpus/audit.json",
                    "processed/index/report.json"]
        filter_files = re.compile(r"processed/filter/[^/]+/(labels\.jsonl|report\.json|training\.json|check\.json|cv\.json)$")        # the labels and the filter's records, not its weights
        self.assertTrue(set(required) <= set(data), data)
        self.assertEqual([p for p in data if p not in required + optional and not filter_files.match(p)], [])

    def test_the_results_folder_holds_one_folder_per_system_and_only_protocol_files_and_runs(self):
        files = [p for p in tracked() if p.startswith("results/")]
        systems = ("standard", "no_retrieval", "proposed", "baseline")
        self.assertTrue({f"results/{s}/README.md" for s in systems} <= set(files))
        allowed = re.compile(r"results/((%s)/README\.md|(%s)/medqa/(validation|test)/[^/]+/(predictions\.jsonl|run\.json|report\.json)|"
                             r"experiments\.jsonl|protocol\.json|final_protocol\.json|comparisons/(README\.md|[^/]+\.json))$" % ("|".join(systems), "|".join(systems)))
        self.assertEqual([p for p in files if not allowed.match(p)], [])

    def test_every_text_file_the_code_writes_uses_unix_line_endings(self):
        """On Windows a text file opened for writing turns "\\n" into "\\r\\n" unless newline="\\n" is given, so the same run would give other bytes (and other
        SHA-256) on the researcher's laptop than here. Binary writes ("wb", "ab", "r+b") and the helper that writes atomically are not text writes."""
        pattern = re.compile(r"open\([^()]*?,\s*[\"'](?:w|a)[\"'](?P<rest>[^()]*)\)")
        loose = [f"{path}: {m.group(0)[:80]}" for path in glob.glob(str(ROOT / "src" / "**" / "*.py"), recursive=True)
                 for m in pattern.finditer(Path(path).read_text(encoding="utf-8")) if "newline" not in m.group("rest")]
        self.assertEqual(loose, [])

    def test_the_pinned_article_encoder_is_the_one_the_committed_index_was_built_with(self):
        from src.models import embeddings
        recorded = read_json(str(ROOT / "data" / "processed" / "index" / "report.json"))["medcpt"]["encoder"]["revision"]
        self.assertEqual(embeddings.REVISION["article"], recorded)

    def test_src_is_the_researchers_package_layout(self):
        self.assertEqual(sorted(p for p in tracked() if p.startswith("src/")),
                         sorted(f"src/{m}.py" for m in ("__init__", "main", "utils", "runner", "data/preprocessing",
                                                        "models/model", "models/embeddings", "models/filter",
                                                        "pipelines/no_retrieval", "pipelines/standard", "pipelines/baseline", "pipelines/proposed",
                                                        "retrieval/corpus", "retrieval/indexer", "retrieval/retriever",
                                                        "evaluation/evaluate", "evaluation/metrics")))

    def test_the_pipelines_folder_holds_exactly_the_four_systems_and_none_imports_another(self):
        files = sorted(path.name for path in (ROOT / "src" / "pipelines").glob("*.py"))
        self.assertEqual(files, ["baseline.py", "no_retrieval.py", "proposed.py", "standard.py"])
        for name in files:
            for other in files:
                if other != name:
                    with self.subTest(file=name, other=other):
                        self.assertNotRegex((ROOT / "src" / "pipelines" / name).read_text(encoding="utf-8"), rf"src\.pipelines\.{other[:-3]}\b")
        for shared in ("runner.py",):                                  # the shared modules know no system
            with self.subTest(file=shared):
                self.assertNotRegex((ROOT / "src" / shared).read_text(encoding="utf-8"), r"src\.pipelines")

    def test_each_rag_command_refuses_the_searches_of_the_other_system(self):
        from src.pipelines import baseline, standard
        standard.only_the_standard_search("medcpt")
        for method in ("medcpt.baseline", "medcpt.bal", "medcpt.rat", "medcpt+filter", "medcpt.baseline+filter"):
            with self.subTest(method=method):
                with self.assertRaises(SystemExit) as caught:
                    standard.only_the_standard_search(method)
                self.assertIn("baseline", str(caught.exception))
                if method != "medcpt.baseline+filter":                      # E3 is the whole RAG² only: no search without the filter (2026-12-09)
                    with self.assertRaises(SystemExit):
                        baseline.only_the_whole_method(method)
        baseline.only_the_whole_method("medcpt.baseline+filter")
        with self.assertRaises(SystemExit) as caught:
            baseline.only_the_whole_method("medcpt")
        self.assertIn("standard", str(caught.exception))
        with self.assertRaises(SystemExit):
            baseline.only_the_whole_method("bm25")

    def test_every_committed_run_agrees_with_its_folder_its_fingerprint_and_the_experiment_record(self):
        registry = [json.loads(line) for line in (ROOT / "results" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
        runs = [p for p in tracked() if re.fullmatch(r"results/(no_retrieval|standard|baseline|proposed)/medqa/[^/]+/[^/]+/run\.json", p)]
        self.assertTrue(runs)
        for path in runs:
            with self.subTest(run=path):
                folder = path[:-len("/run.json")]
                info = json.loads((ROOT / path).read_text(encoding="utf-8"))
                self.assertEqual(info["settings"]["system"], folder.split("/")[1])                 # the folder names the system the run says it is
                self.assertEqual(info["config_sha256"], runner.config_sha256(info["settings"]))     # the saved fingerprint is the settings' fingerprint
                rows = [r for r in registry if r["folder"] == folder]
                self.assertTrue(rows)
                self.assertTrue(all((r["system"], r["config_sha256"]) == (info["settings"]["system"], info["config_sha256"]) for r in rows))

    def test_the_committed_results_readmes_are_the_tables_of_the_committed_reports(self):
        written = readmes(str(ROOT / "results"))
        self.assertTrue(written)                                              # the committed runs and comparisons give at least one README
        for path, text in written.items():
            with self.subTest(readme=os.path.relpath(path, ROOT)):
                self.assertEqual(Path(path).read_text(encoding="utf-8"), text, "run: python -m tests.system --update-readmes")
        for system in SYSTEMS:                                         # and every committed finished run is in its system's README
            readme = ROOT / "results" / system / "README.md"
            for report in (ROOT / "results" / system).glob("*/*/*/report.json"):
                data = json.loads(report.read_text(encoding="utf-8"))
                if data["status"] == "complete" and data["run"]["split"] in SPLITS:
                    with self.subTest(run=str(report.parent.relative_to(ROOT))):
                        self.assertIn(str(report.parent.relative_to(ROOT / "results")).replace(os.sep, "/"), readme.read_text(encoding="utf-8"))
                        self.assertIn(f"{100 * data['accuracy']:.1f}%", readme.read_text(encoding="utf-8"))

    def test_tests_are_the_four_levels_and_all_four_are_run(self):
        self.assertEqual(sorted(p for p in tracked() if p.startswith("tests/")),
                         sorted(f"tests/{m}.py" for m in ("__init__", "unit", "integration", "system", "acceptance")))
        self.assertEqual(set(tests.FILES), {"unit", "integration", "system", "acceptance"})

    def test_any_frozen_test_runs_compare_systems_fairly_one_question_file_one_decoding_per_model_and_no_repeated_fingerprint(self):
        runs = json.loads((ROOT / "results" / "final_protocol.json").read_text(encoding="utf-8"))["runs"]      # empty while nothing is frozen
        self.assertTrue({(r["dataset"], r["split"]) for r in runs} <= {("medqa", "test")})
        self.assertLessEqual(len({r["questions_sha256"] for r in runs}), 1)                # every system answers the same questions
        self.assertEqual(len({r["config_sha256"] for r in runs}), len(runs))               # no fingerprint is listed twice
        by_model = {}
        for r in runs:
            by_model.setdefault(r["model"], []).append(r)
        for model, entries in by_model.items():
            with self.subTest(model=model):
                self.assertEqual(len({json.dumps(e["model_settings"], sort_keys=True) for e in entries}), 1)    # one decoding setting per model
                self.assertEqual(json.loads(json.dumps(entries[0]["model_settings"])), json.loads(json.dumps(MODELS[model])))   # the current one
        self.assertLessEqual(len({tuple(sorted(e["system"] for e in entries)) for entries in by_model.values()}), 1)   # every model in the same systems
        self.assertTrue(all("no_retrieval" in [e["system"] for e in entries] for entries in by_model.values()))            # and always with the no-retrieval reference
        shared = {(r["model_settings"]["temperature"], r["model_settings"]["seed"], r["model_settings"]["max_tokens"]) for r in runs}
        self.assertLessEqual(len(shared), 1)                                                # the same temperature, seed and output limit for all

    def test_the_written_plan_and_the_code_agree_on_models_decoding_and_prompts(self):
        plan = json.loads((ROOT / "results" / "protocol.json").read_text(encoding="utf-8"))
        self.assertEqual(set(plan["models"]), set(MODELS))
        for name, cfg in MODELS.items():
            with self.subTest(model=name):
                self.assertEqual((cfg["temperature"], cfg["seed"], cfg["max_tokens"]),
                                 (plan["decoding"]["temperature"], plan["decoding"]["seed"], plan["decoding"]["max_tokens"]))
        self.assertEqual(plan["prompts"]["no_retrieval"], {**plan["prompts"]["no_retrieval"], "name": runner.NO_RETRIEVAL_NAME, "sha256": runner.no_retrieval_sha256()})
        self.assertEqual(plan["prompts"]["passages_template"]["sha256"], runner.passages_sha256())
        self.assertEqual(plan["prompts"]["passages_template"]["name"], runner.PASSAGES_NAME)
        self.assertEqual(plan["retrieval"]["k_candidates"], sorted(plan["retrieval"]["k_candidates"]))

    def test_the_readme_holds_only_the_overview_and_the_objectives(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^#{2,3} (.+)$", readme, re.M), ["Overview", "Objectives"])

    def test_raw_downloads_corpus_chunks_and_keys_stay_out_of_git(self):
        for path in ("data/raw/medqa/questions/test.jsonl", "data/raw/textbooks/corpus/train.jsonl", "data/processed/corpus/textbooks.jsonl",
                     "data/raw/cpg/CPG_128.tar.gz", "data/raw/pubmed/pubmed26n1334.xml.gz", "data/processed/corpus/pubmed.jsonl", ".env",
                     "data/raw/pmc/articles.jsonl", "data/processed/corpus/pmc.jsonl",
                     ".env.txt", "data/processed/index/medcpt/embeddings.npy", "data/processed/index/medcpt/ids.txt",
                     "data/processed/index/medcpt/manifest.json",
                     "data/processed/retrieval/medcpt/validation.jsonl", "data/processed/retrieval/medcpt.baseline/validation.partial.jsonl", "data/processed/filter/llama-3.1-8b-instruct/closed/predictions.jsonl",
                     "data/processed/filter/llama-3.1-8b-instruct/pairs/predictions.jsonl", "data/processed/filter/llama-3.1-8b-instruct/model/model.safetensors",
                     "data/processed/filter/llama-3.1-8b-instruct/cv/fold0.json", "data/processed/filter/llama-3.1-8b-instruct/cv_check/fold0.json"):
            with self.subTest(path=path):
                self.assertEqual(subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode, 0)

    def test_every_command_answers_help(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                r = subprocess.run([sys.executable, "-m", "src.main", command, "--help"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_every_command_answers_help_on_a_windows_console_encoding(self):
        env = {**os.environ, "PYTHONIOENCODING": "cp1252"}                      # her laptop prints in cp1252, which has no ◻
        for command in ("", *COMMANDS):
            with self.subTest(command=command):
                r = subprocess.run([sys.executable, "-m", "src.main", *([command, "--help"] if command else [])], cwd=ROOT, capture_output=True,
                                   text=True, encoding="cp1252", env=env)
                self.assertEqual(r.returncode, 0, r.stderr[-300:])

    def test_a_dry_run_shows_the_prompt_without_a_key(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
        r = subprocess.run([sys.executable, "-m", "src.main", "no_retrieval", "--model", "llama-3.1-8b-instruct", "--dataset", "medqa",
                            "--dry-run", "--env-file", "no-such-file"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        first = json.loads((ROOT / "data" / "processed" / "medqa" / "validation.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIn(f"Here is the question: {first['question']}", r.stderr + r.stdout)


if __name__ == "__main__":
    if "--update-readmes" in sys.argv:
        for written in write_readmes(str(ROOT / "results")):
            print("wrote", os.path.relpath(written, ROOT).replace(os.sep, "/"))
    else:
        unittest.main()
