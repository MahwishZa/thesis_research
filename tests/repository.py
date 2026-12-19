"""The committed repository and the program as a whole. The layout is the researcher's (2026-12-03), every command
answers --help, and a dry run shows the prompt of a real question without a key."""
import glob
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tests  # noqa: E402
from src.main import COMMANDS  # noqa: E402
from src.models.model import MODELS  # noqa: E402
from src.models.model import SHORT  # noqa: E402
from src.retrieval.retriever import METHOD_OF_FOLDER  # noqa: E402
from src.utils import read_json  # noqa: E402
from src import runner  # noqa: E402
from src.runner import design_name  # noqa: E402


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.splitlines()


class WorkspaceTests(unittest.TestCase):
    def test_the_top_level_is_the_one_fixed_for_the_new_direction(self):
        top = {p.split("/")[0] for p in tracked()}
        self.assertEqual(top, {".claude", ".gitattributes", ".gitignore", "README.md", "data", "requirements.txt", "results", "src",
                               "tests"})                                                          # .claude is the researcher's "plus dot files"

    def test_the_default_k_of_every_rag_command_is_a_k_of_the_written_plan(self):
        import contextlib
        import io
        from src.pipelines import baseline, standard
        from src.retrieval import retriever
        grid = json.loads((ROOT / "results" / "protocol.json").read_text(encoding="utf-8"))["retrieval"]["k_candidates"]
        self.assertIn(baseline.DEFAULT_K, grid)
        self.assertIn(standard.DEFAULT_K, grid)
        for name, main in (("baseline", baseline.baseline_main), ("standard", standard.standard_main), ("retrieve", retriever.retrieve_main)):
            with self.subTest(command=name):
                text = io.StringIO()
                with contextlib.redirect_stdout(text), self.assertRaises(SystemExit):
                    main(["--help"])
                shown = re.search(r"\n\s+--k K\s.*?\(default (\d+)", text.getvalue(), re.S)                   # what the command tells the user
                self.assertIsNotNone(shown)
                self.assertIn(int(shown.group(1)), grid)
                if name != "retrieve":
                    self.assertEqual(int(shown.group(1)), {"baseline": baseline.DEFAULT_K, "standard": standard.DEFAULT_K}[name])

    def test_the_data_folder_holds_the_processed_medqa_splits_their_report_and_the_datasheet(self):
        data = sorted(p[len("data/"):] for p in tracked() if p.startswith("data/"))
        required = ["DATASHEET.md", *(f"processed/evaluation/medqa/{f}" for f in ("report.json", "test.jsonl", "train.jsonl", "validation.jsonl"))]
        optional = ["processed/corpus/report.json", "processed/corpus/leakage.json", "processed/corpus/audit.json",
                    "processed/index/report.json"]
        filter_files = re.compile(r"processed/filter/[^/]+/(labels\.jsonl|report\.json|training\.json|signals\.json|crossval\.json)$")        # the labels and the filter's records, not its weights
        self.assertTrue(set(required) <= set(data), data)
        self.assertEqual([p for p in data if p not in required + optional and not filter_files.match(p)], [])

    def test_the_datasheet_quotes_the_numbers_of_the_committed_reports(self):
        sheet = (ROOT / "data" / "DATASHEET.md").read_text(encoding="utf-8")
        self.assertGreater(len(sheet.split()), 200)                                               # an empty file is not a data sheet
        medqa = json.loads((ROOT / "data" / "processed" / "evaluation" / "medqa" / "report.json").read_text(encoding="utf-8"))
        corpus = json.loads((ROOT / "data" / "processed" / "corpus" / "report.json").read_text(encoding="utf-8"))
        leakage = json.loads((ROOT / "data" / "processed" / "corpus" / "leakage.json").read_text(encoding="utf-8"))
        expected = {f"{split} questions": medqa["splits"][split]["written"] for split in ("train", "validation", "test")}
        expected.update({f"{source} chunks": corpus[source]["chunks"] for source in ("textbooks", "cpg", "pubmed", "pmc")})
        expected["all chunks"] = sum(corpus[source]["chunks"] for source in ("textbooks", "cpg", "pubmed", "pmc"))
        expected["train 12-word runs"] = leakage["splits"]["train"]["with_a_shared_run"]
        expected["test 12-word runs"] = leakage["splits"]["test"]["with_a_shared_run"]
        for name, number in expected.items():
            with self.subTest(number=name):
                self.assertTrue(f"{number:,}" in sheet or re.search(rf"\b{number}\b", sheet), f"{name}: {number:,} is not on the data sheet")
        languages = corpus["pubmed"]["languages"]
        self.assertIn(f"{languages['eng']:,} of its {sum(languages.values()):,}", sheet)
        self.assertEqual(medqa["source"]["revision"] in sheet, True)

    def test_the_results_folder_holds_one_readme_one_folder_per_system_and_only_protocol_files_and_runs(self):
        files = [p for p in tracked() if p.startswith("results/")]
        systems = ("standard", "no_retrieval", "proposed", "baseline", "retrieval/subqueries")      # the four systems of src/pipelines/, and the sub-queries of src/retrieval/
        self.assertIn("results/README.md", files)
        allowed = re.compile(r"results/(README\.md|(%s)/medqa/(validation|test)/[^/]+/(predictions\.jsonl|run\.json|report\.json)|"
                             r"experiments\.jsonl|protocol\.json|final_protocol\.json|comparisons/[^/]+\.json|metrics/[^/]+\.(csv|md))$" % "|".join(systems))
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

    def test_rag2_is_rationale_guided_throughout_by_default_as_figure_1_and_the_authors_code(self):
        from src.pipelines import baseline
        self.assertEqual(baseline.DEFAULT_METHOD, "medcpt.baseline+filter")                 # the rationale searches AND re-ranks (rerank.py)
        out = subprocess.run([sys.executable, "-m", "src.main", "filter-labels", "--help"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        self.assertIn("default medcpt.baseline", " ".join(out.split()))                      # future labels come from the same retrieval

    def test_each_rag_command_refuses_the_searches_of_the_other_system(self):
        from src.pipelines import baseline, standard
        standard.only_the_standard_search("medcpt")
        for method in ("medcpt.baseline", "medcpt.bal", "medcpt.rat", "medcpt.baseline+filter", "medcpt.rat+filter", "medcpt.bal+filter"):
            with self.subTest(method=method):
                with self.assertRaises(SystemExit) as caught:
                    standard.only_the_standard_search(method)
                self.assertIn("baseline", str(caught.exception))
                baseline.rag2_search(method)                         # every RAG² variant, with or without the filter (ablations, 2026-12-14)
        for method in ("medcpt", "medcpt+filter"):
            with self.subTest(method=method):
                with self.assertRaises(SystemExit) as caught:
                    baseline.rag2_search(method)
                self.assertIn("standard", str(caught.exception))
        with self.assertRaises(SystemExit):
            baseline.rag2_search("bm25")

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
                newest = rows[-1]                  # earlier lines of the folder may belong to a run that was removed and made again (RAG², 2026-12-14)
                self.assertEqual((newest["system"], newest["config_sha256"]), (info["settings"]["system"], info["config_sha256"]))

    def test_every_line_of_the_experiment_record_names_a_folder_that_is_there(self):
        """A rename of a run folder must rewrite the older lines of the record too; the lines of the filter labels name git-ignored folders of her laptop."""
        registry = [json.loads(line) for line in (ROOT / "results" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
        for row in registry:
            if not row["system"].startswith("filter_labels"):
                with self.subTest(folder=row["folder"]):
                    self.assertTrue((ROOT / row["folder"]).is_dir())

    def test_evaluating_a_committed_run_again_gives_its_committed_report(self):
        """The reports are not trusted but recomputed: the predictions of every finished run, scored again, must give the saved report.json."""
        import shutil
        import tempfile
        from src.evaluation import evaluate
        folders = sorted(p.parent for p in (ROOT / "results").glob("*/*/*/*/report.json"))      # MedQA
        self.assertTrue(folders)
        for folder in folders:
            with self.subTest(run=str(folder.relative_to(ROOT))), tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp) / folder.name
                shutil.copytree(folder, copy)                                # the committed folder itself is never rewritten
                saved = json.loads((folder / "report.json").read_text(encoding="utf-8"))
                again = evaluate.evaluate_folder(str(copy), data=str(ROOT / "data"))
                self.assertEqual(json.loads(json.dumps(again)), saved)

    def test_every_committed_comparison_is_what_compare_gives_again_from_the_committed_runs(self):
        """The comparison files are not trusted but recomputed: each family's pairs, compared again from the committed predictions with the family's answer
        rule, give the saved rows (accuracies, difference and its interval, the questions only one run got right, McNemar p and Holm p)."""
        from src.evaluation import evaluate
        families = 0
        for path in sorted((ROOT / "results" / "comparisons").glob("*.json")):
            for family, body in json.loads(path.read_text(encoding="utf-8"))["families"].items():
                with self.subTest(file=path.name, family=family):
                    pairs = [(str(ROOT / p["a"]), str(ROOT / p["b"])) for p in body["pairs"]]
                    again = json.loads(json.dumps(evaluate.compare_pairs(pairs, data=str(ROOT / "data"), answer_rule=body["answer_rule"])))
                    drop = lambda row: {k: v for k, v in row.items() if k not in ("a", "b")}          # noqa: E731  (the paths are written relative, compared absolute)
                    self.assertEqual([drop(r) for r in again], [drop(r) for r in body["pairs"]])
                    self.assertEqual([(r["a"], r["b"]) for r in body["pairs"]], [(p[0][len(str(ROOT)) + 1:].replace("\\", "/"), p[1][len(str(ROOT)) + 1:].replace("\\", "/")) for p in pairs])      # saved with /, also on Windows
                    families += 1
        self.assertGreaterEqual(families, 10)

    def test_results_readme_quotes_what_retrieval_fixes_and_breaks_and_the_cost_per_correct_answer(self):
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        families = json.loads((ROOT / "results" / "comparisons" / "medqa.json").read_text(encoding="utf-8"))["families"]
        shown = (("llama", "Llama-3.1-8B"), ("mistral", "Mistral Small 3.2"))
        counts = {}                                                 # {(row, model, column): "fixed / broken"}: A = the run, B = no retrieval, so only A right = fixed, only B right = broken
        cell = lambda p: f"{p['only_a_right']} / {p['only_b_right']}"       # noqa: E731
        for model, _ in shown:
            for p in families["standard"]["pairs"]:
                if p["a"].endswith(f"{model}_standard_k1") and p["b"].endswith("/" + model):
                    counts[("Standard RAG", model, "k = 1")] = cell(p)
            for family, row in ((f"rag2_{model}", "RAG²"), (f"hybrid_{model}", "Hybrid"), (f"merge_{model}", "Merge")):
                for p in families[family]["pairs"]:
                    if p["b"].endswith("/" + model):
                        counts[(row, model, f"k = {p['a'].rsplit('_k', 1)[1]}")] = cell(p)
        columns = ("k = 1", "k = 2", "k = 4", "k = 8", "k = 16", "k = 32")
        rows = 0
        for row in ("Standard RAG", "RAG²", "Hybrid", "Merge"):
            for model, name in shown:
                with self.subTest(row=row, model=model):
                    self.assertIn(f"| {row} | {name} | " + " | ".join(counts.get((row, model, c), "") for c in columns) + " |", text)
                rows += 1
        block = text.split("#### What retrieval fixes and what it breaks")[1].split("\n- **")[0]
        self.assertEqual(sum(line.startswith("| ") for line in block.splitlines()) - 1, rows)       # no other row in the table
        for name, path in (("No retrieval", "no_retrieval/medqa/validation/{m}"), ("Standard RAG, k = 1", "standard/medqa/validation/{m}_standard_k1"),
                           ("RAG², k = 4", "baseline/medqa/validation/{m}_rag2_k4"), ("RAG², k = 32", "baseline/medqa/validation/{m}_rag2_k32"),
                           ("Hybrid, k = 32", "proposed/medqa/validation/{m}_hybrid_k32"), ("Merge, k = 32", "proposed/medqa/validation/{m}_merge_k32")):
            cells = []
            for model, _ in shown:
                report = json.loads((ROOT / "results" / path.format(m=model) / "report.json").read_text(encoding="utf-8"))
                total = report["tokens_in"] + report["tokens_out"]
                cells += [f"{total / report['answered']:,.0f}", f"{total / report['correct']:,.0f}"]
            with self.subTest(cost=name):
                self.assertIn(f"| {name} | " + " | ".join(cells) + " |", text)

    def test_results_readme_quotes_the_overlap_of_the_passages_recomputed_from_the_committed_answers(self):
        from src.evaluation import evaluate
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        contexts = lambda run: {p["id"]: p["context_ids"] for p in (json.loads(x) for x in (ROOT / "results" / f"{run}/predictions.jsonl").read_text(encoding="utf-8").splitlines())   # noqa: E731
                                if "context_ids" in p}
        for design, name in (("hybrid", "Hybrid"), ("merge", "Merge")):
            for model, shown in (("llama", "Llama-3.1-8B"), ("mistral", "Mistral Small 3.2")):
                cells = []
                for k in (1, 2, 4, 8, 16, 32):
                    overlap, shared = evaluate.passage_overlap(contexts(f"baseline/medqa/validation/{model}_rag2_k{k}"), contexts(f"proposed/medqa/validation/{model}_{design}_k{k}"))
                    cells.append(f"{100 * overlap:.1f}% ({shared:.1f})")
                with self.subTest(design=design, model=model):
                    self.assertIn(f"| {name} | {shown} | " + " | ".join(cells) + " |", text)

    ROW_OF_DESIGN = {"standard": "Standard RAG", "rag2": "RAG²", "hybrid": "Hybrid", "merge": "Merge"}   # the row of a run's design (its folder's name) in results/README.md; "rag2_adaptive" is the Adaptive k row

    def results_grids(self):
        """The accuracy tables of results/README.md: {(dataset, model): {row label: {column: cell}}}, read from the headings `#### <dataset>: <model>`."""
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        grids = {}
        for dataset, model, body in re.findall(r"^#### (medqa): (\S+)\n\n((?:\|.*\n)+)", text, re.M):
            rows = [[c.strip().replace("*", "") for c in line.strip().strip("|").split("|")] for line in body.splitlines()]
            heads = rows[0][1:]
            grids[(dataset, model)] = {row[0]: dict(zip(heads, row[1:])) for row in rows[2:]}
        return grids

    def test_results_readme_quotes_the_accuracy_of_every_complete_validation_run_in_its_cell(self):
        """results/README.md is written by hand: every finished validation run has its saved accuracy in the cell of its system and k, and no cell is empty of a run."""
        grids = self.results_grids()
        self.assertEqual(sorted(grids), sorted((d, m) for d in ("medqa",) for m in ("llama-3.1-8b-instruct", "mistral-small-3.2-24b-instruct", "gpt-4o-mini-2024-07-18")))
        quoted = 0
        for path in sorted((ROOT / "results").glob("*/*/validation/*/report.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] != "complete" or report["partial_run"]:
                continue
            system, dataset, run = path.parts[-5], path.parts[-4], path.parts[-2]
            model = report["run"]["model"]                                                   # the full model name, as the headings of the page
            with self.subTest(run=str(path.parent.relative_to(ROOT))):
                if system == "no_retrieval":
                    row, column = "No retrieval", "no passages"
                else:
                    design, k = re.fullmatch(r"[a-z]+_(.+)_k(\d+)", run).groups()
                    adaptive = design == "rag2_adaptive"
                    row = "Adaptive k" if adaptive else self.ROW_OF_DESIGN[design]
                    column = "adaptive" if adaptive else f"k = {k}"
                self.assertEqual(grids[(dataset, model)][row][column], f"{100 * report['accuracy']:.1f}%")
                quoted += 1
        cells = sum(1 for grid in grids.values() for row in grid.values() for cell in row.values() if cell)
        self.assertEqual(cells, quoted, "results/README.md has a cell without a run, or a run twice")

    def test_results_readme_quotes_the_three_level_comparisons_and_the_gain_over_rag2(self):
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        p_text = lambda p: "< 0.0001" if p < 0.0001 else f"{p:.3f}"                       # noqa: E731
        comparisons = ROOT / "results" / "comparisons"
        for name, wanted in (("medqa_levels.json", None), ("medqa.json", True)):
            for family, body in json.loads((comparisons / name).read_text(encoding="utf-8"))["families"].items():
                for pair in body["pairs"]:
                    if wanted and not (family.startswith(("hybrid_", "merge_")) and pair["a"].endswith(("_hybrid_k32", "_merge_k32")) and pair["b"].endswith(("_rag2_k32", "_hybrid_k32"))):
                        continue                                                       # medqa.json: the proposed RAG at the best k against RAG² and hybrid, with Holm over its family of pairs (the pairs against no retrieval are in medqa_levels.json)
                    low, high = pair["difference_ci95"]
                    with self.subTest(file=name, family=family, a=pair["a"], b=pair["b"]):
                        self.assertIn(f"{100 * pair['difference']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}], {p_text(pair['p_holm'])}", text)
        grids = self.results_grids()
        gains = {}
        for line in text.split("#### gain over RAG², medqa")[1].split("\n\n")[1].splitlines()[2:]:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            gains[(cells[0], cells[1])] = dict(zip(("k = 1", "k = 2", "k = 4", "k = 8", "k = 16", "k = 32"), cells[2:8]))
        shown = {"Llama-3.1-8B": "llama-3.1-8b-instruct", "Mistral Small 3.2": "mistral-small-3.2-24b-instruct"}
        self.assertEqual(sorted(gains), sorted((d, m) for d in ("Hybrid", "Merge") for m in shown))
        for (design, model), row in gains.items():
            grid = grids[("medqa", shown[model])]
            for column, cell in row.items():
                if cell:
                    with self.subTest(design=design, model=model, column=column):
                        run, base = float(grid[design][column].rstrip("%")), float(grid["RAG²"][column].rstrip("%"))
                        self.assertAlmostEqual(float(cell), run - base, delta=0.11)       # the gain is the difference of the two cells (rounded to 0.1)
                else:
                    self.assertEqual(grid[design][column], "")

    def test_every_test_file_is_listed_and_run_and_offline_holds_no_test(self):
        """`tests.FILES` (what `python -m unittest` loads) names every test file; offline.py (what replaces the network, the key and the GPU) defines no test."""
        self.assertEqual(sorted(p for p in tracked() if p.startswith("tests/")), sorted(f"tests/{m}.py" for m in ("__init__", "offline", *tests.FILES)))
        self.assertEqual(len(tests.FILES), len(set(tests.FILES)))
        self.assertNotRegex((ROOT / "tests" / "offline.py").read_text(encoding="utf-8"), r"def test_")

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

    def test_raw_downloads_corpus_chunks_and_keys_stay_out_of_git(self):
        for path in ("data/raw/evaluation/medqa/questions/test.jsonl", "data/raw/textbooks/corpus/train.jsonl", "data/processed/corpus/textbooks.jsonl",
                     "data/raw/cpg/CPG_128.tar.gz", "data/raw/pubmed/pubmed26n1334.xml.gz", "data/processed/corpus/pubmed.jsonl", ".env",
                     "data/raw/pmc/articles.jsonl", "data/processed/corpus/pmc.jsonl",
                     ".env.txt", "data/processed/index/medcpt/embeddings.npy", "data/processed/index/medcpt/ids.txt",
                     "data/processed/index/medcpt/manifest.json",
                     "data/processed/retrieval/medcpt/validation.jsonl", "data/processed/retrieval/medcpt.baseline/validation.partial.jsonl", "data/processed/filter/mistral/closed_book/predictions.jsonl",
                     "data/processed/filter/llama/with_passage/predictions.jsonl", "data/processed/filter/llama/weights/model.safetensors",
                     "data/processed/filter/llama/crossval/fold0.json", "data/processed/filter/llama/crossval_check/fold0.json"):
            with self.subTest(path=path):
                self.assertEqual(subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode, 0)

    def test_every_command_answers_help(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                r = subprocess.run([sys.executable, "-m", "src.main", command, "--help"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_dry_run_shows_the_prompt_without_a_key(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
        r = subprocess.run([sys.executable, "-m", "src.main", "no_retrieval", "--model", "llama-3.1-8b-instruct", "--dataset", "medqa",
                            "--dry-run", "--env-file", "no-such-file"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        first = json.loads((ROOT / "data" / "processed" / "evaluation" / "medqa" / "validation.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIn(f"Here is the question: {first['question']}", r.stderr + r.stdout)


class NameTests(unittest.TestCase):
    def test_the_committed_filter_folders_run_folders_and_comparison_files_have_the_short_names(self):
        filters = sorted({p.split("/")[3] for p in tracked() if p.startswith("data/processed/filter/")})
        self.assertEqual(filters, ["llama", "mistral"])
        names = sorted({p.split("/")[4] for p in tracked() if re.match(r"results/(standard|baseline|proposed)/", p) and p.count("/") >= 5})
        self.assertTrue(names)
        for name in names:
            with self.subTest(run=name):
                self.assertRegex(name, r"^(" + "|".join(sorted(SHORT.values())) + r")_(" + "|".join(sorted({design_name(m) for m in METHOD_OF_FOLDER.values()})) + r")(_adaptive[0-9.]*)?_k\d+$")
        comparisons = sorted(p[len("results/comparisons/"):] for p in tracked() if p.startswith("results/comparisons/") and p.endswith(".json"))
        self.assertEqual(comparisons, ["medqa.json", "medqa_levels.json"])
        self.assertFalse([p for p in tracked() if p.startswith(("data/", "results/")) and not p.endswith("predictions.jsonl") and ("+" in p or "medcpt." in p)])


if __name__ == "__main__":
    unittest.main()
