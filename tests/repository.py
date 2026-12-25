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
from src.utils import read_json  # noqa: E402
from src.models.model import MODELS  # noqa: E402
from src.retrieval.retriever import METHOD_OF_FOLDER  # noqa: E402
from src.runs import design_name  # noqa: E402
from src import names, runs as runner  # noqa: E402


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.splitlines()


class WorkspaceTests(unittest.TestCase):
    def test_the_top_level_is_the_one_fixed_for_the_new_direction(self):
        top = {p.split("/")[0] for p in tracked()}
        self.assertEqual(top - {".claude"}, {".gitattributes", ".gitignore", "README.md", "data", "requirements.txt", "results", "src",
                               "tests"})                                                          # .claude (the working notes) is removed at the end of the research

    def test_src_holds_only_the_agreed_folders_and_files(self):
        """The layout the researcher chose on 2026-12-19: main, runs and utils at the top, and one folder each for the data, the models, the pipelines, the retrieval and the evaluation."""
        expected = {"src/__init__.py", "src/main.py", "src/names.py", "src/runs.py", "src/utils.py", "src/data/preprocessing.py", "src/models/model.py", "src/models/embeddings.py",
                    "src/pipelines/no_retrieval.py", "src/pipelines/standard.py", "src/pipelines/proposed.py",
                    "src/retrieval/corpus.py", "src/retrieval/indexer.py", "src/retrieval/retriever.py", "src/retrieval/subqueries.py", "src/evaluation/evaluate.py", "src/evaluation/metrics.py", "src/evaluation/statistics.py"}
        self.assertEqual({p for p in tracked() if p.startswith("src/")}, expected)

    def test_the_default_k_of_every_rag_command_is_a_k_of_the_written_plan(self):
        import contextlib
        import io
        from src.pipelines import proposed, standard
        from src.retrieval import retriever
        grid = json.loads((ROOT / "results" / "protocol.json").read_text(encoding="utf-8"))["validation"]["retrieval"]["k_candidates"]
        self.assertIn(proposed.PROPOSED_K, grid)
        self.assertIn(standard.STANDARD_K, grid)
        self.assertEqual(standard.STANDARD_K, proposed.PROPOSED_K)                                      # no k is special: both systems start from the same k
        for name, main in (("proposed", proposed.proposed_main), ("standard", standard.standard_main), ("retrieve", retriever.retrieve_main)):
            with self.subTest(command=name):
                text = io.StringIO()
                with contextlib.redirect_stdout(text), self.assertRaises(SystemExit):
                    main(["--help"])
                shown = re.search(r"\n\s+--k K\s.*?\(default (\d+)", text.getvalue(), re.S)                   # what the command tells the user
                self.assertIsNotNone(shown)
                self.assertIn(int(shown.group(1)), grid)
                if name != "retrieve":
                    self.assertEqual(int(shown.group(1)), {"proposed": proposed.PROPOSED_K, "standard": standard.STANDARD_K}[name])

    def test_the_data_folder_holds_the_processed_medqa_splits_their_report_and_the_datasheet(self):
        data = sorted(p[len("data/"):] for p in tracked() if p.startswith("data/"))
        required = ["DATASHEET.md", *(f"processed/evaluation/medqa/{f}" for f in ("report.json", "test.jsonl", "train.jsonl", "validation.jsonl"))]
        optional = ["processed/corpus/report.json", "processed/corpus/leakage.json", "processed/corpus/audit.json",
                    "processed/index/report.json"]
        self.assertTrue(set(required) <= set(data), data)
        self.assertEqual([p for p in data if p not in required + optional], [])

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
        self.assertIn("results/README.md", files)
        run = r"(llama|mistral)/(no-retrieval|subqueries|(%s)(-cutoff-[0-9.]+)?/\d+-passages)" % "|".join(names.LABEL)
        allowed = re.compile(r"results/(README\.md|experiments\.jsonl|protocol\.json|(validation|test)/(comparisons\.json|measures\.md|evidence\.json|similarity\.json|(llama|mistral)/measures\.json|"
                             + run + r"/(predictions\.jsonl|run\.json|report\.json)))$")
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
        report = ROOT / "data" / "processed" / "index" / "report.json"
        if not report.exists():
            self.skipTest("the index report is committed after the index is built")
        recorded = read_json(str(report))["medcpt"]["encoder"]["revision"]
        self.assertEqual(embeddings.REVISION["article"], recorded)

    def test_each_rag_command_refuses_the_searches_of_the_other_system(self):
        from src.pipelines import proposed, standard
        standard.only_the_standard_search("medcpt.opt")
        for method in ("medcpt.baseline", "medcpt.rat", "hybrid.baseline", "hybrid.stepdown", "hybrid.ordinary"):
            with self.subTest(method=method), self.assertRaises(SystemExit) as caught:
                standard.only_the_standard_search(method)
            self.assertIn("proposed", str(caught.exception))
        for method in ("medcpt.baseline", "medcpt.stepdown", "hybrid.baseline", "hybrid.stepdown", "hybrid.ordinary", "medcpt.rat"):          # the ablations run as the proposed RAG
            proposed.proposed_search(method)
        with self.assertRaises(SystemExit) as caught:
            proposed.proposed_search("medcpt.opt")
        self.assertIn("standard", str(caught.exception))
        with self.assertRaises(SystemExit):
            proposed.proposed_search("bm25")

    def test_every_committed_run_agrees_with_its_folder_its_fingerprint_and_the_experiment_record(self):
        registry = [json.loads(line) for line in (ROOT / "results" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
        runs = [p for p in tracked() if p.startswith("results/") and p.endswith("/run.json") and not p.endswith("/subqueries/run.json")]
        for path in runs:
            with self.subTest(run=path):
                folder = path[:-len("/run.json")]
                info = json.loads((ROOT / path).read_text(encoding="utf-8"))
                system = names.parse_run(folder)["system"]                                        # the folder names the system the run says it is
                self.assertEqual(info["settings"]["system"], {"no-retrieval": "no_retrieval", "standard": "standard", "random-passages": "standard"}.get(system, "proposed"))
                self.assertEqual(info["config_sha256"], runner.config_sha256(info["settings"]))     # the saved fingerprint is the settings' fingerprint
                rows = [r for r in registry if r["folder"] == folder]
                self.assertTrue(rows)
                newest = rows[-1]                  # earlier lines of the folder may belong to a run that was removed and made again (RAG², 2026-12-14)
                self.assertEqual((newest["system"], newest["config_sha256"]), (info["settings"]["system"], info["config_sha256"]))

    def test_every_line_of_the_experiment_record_names_a_folder_that_is_there(self):
        """A rename of a run folder must rewrite the older lines of the record too."""
        registry = [json.loads(line) for line in (ROOT / "results" / "experiments.jsonl").read_text(encoding="utf-8").splitlines()]
        for row in registry:
            with self.subTest(folder=row["folder"]):
                self.assertTrue((ROOT / row["folder"]).is_dir())

    def test_evaluating_a_committed_run_again_gives_its_committed_report(self):
        """The reports are not trusted but recomputed: the predictions of every finished run, scored again, must give the saved report.json."""
        import shutil
        import tempfile
        from src.evaluation import evaluate
        folders = sorted(p.parent for p in (ROOT / "results").rglob("report.json"))      # MedQA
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
        for path in sorted((ROOT / "results").glob("*/comparisons.json")):
            for family, body in json.loads(path.read_text(encoding="utf-8"))["families"].items():
                with self.subTest(file=path.parent.name, family=family):
                    pairs = [(str(ROOT / p["a"]), str(ROOT / p["b"])) for p in body["pairs"]]
                    again = json.loads(json.dumps(evaluate.compare_pairs(pairs, data=str(ROOT / "data"))))
                    self.assertEqual(body["answer_rule"], runner.STUDY_RULE)
                    drop = lambda row: {k: v for k, v in row.items() if k not in ("a", "b")}          # noqa: E731  (the paths are written relative, compared absolute)
                    self.assertEqual([drop(r) for r in again], [drop(r) for r in body["pairs"]])
                    self.assertEqual([(r["a"], r["b"]) for r in body["pairs"]], [(p[0][len(str(ROOT)) + 1:].replace("\\", "/"), p[1][len(str(ROOT)) + 1:].replace("\\", "/")) for p in pairs])      # saved with /, also on Windows
                    families += 1

    ROW_OF_SYSTEM = {"standard": "Standard RAG", "random-passages": "Random-passage control", "reasoning-query": "Reasoning query", "proposed": "Proposed RAG",
                     "proposed-without-reasoning": "Proposed RAG without reasoning", "proposed-with-subqueries": "Proposed RAG with sub-queries",
                     "proposed-without-fusion": "Proposed RAG without fusion", "proposed-cutoff-6": "Cut-off 6", "proposed-cutoff-8": "Cut-off 8", "proposed-cutoff-10.5": "Cut-off 10.5"}      # the row of a run (its folder's name) in results/README.md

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
        self.assertTrue(set(grids) <= {("medqa", m) for m in ("llama-3.1-8b-instruct", "mistral-small-3.2-24b-instruct", "gpt-4o-mini-2024-07-18")})
        quoted = 0
        for path in sorted((ROOT / "results" / "validation").rglob("report.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            if report["status"] != "complete" or report["partial_run"]:
                continue
            run, dataset = names.parse_run(str(path.parent)), "medqa"
            model = report["run"]["model"]                                                   # the full model name, as the headings of the page
            with self.subTest(run=str(path.parent.relative_to(ROOT))):
                if run["system"] == "no-retrieval":
                    row, column = "No retrieval", "no passages"
                else:
                    system = run["system"] + (f"-cutoff-{run['cut']}" if run["cut"] else "")
                    row, column = self.ROW_OF_SYSTEM[system], f"k = {run['k']}"
                self.assertEqual(grids[(dataset, model)][row][column], f"{100 * report['accuracy']:.1f}%")
                quoted += 1
        cells = sum(1 for grid in grids.values() for row in grid.values() for cell in row.values() if cell)
        self.assertEqual(cells, quoted, "results/README.md has a cell without a run, or a run twice")

    def test_results_readme_quotes_every_test_accuracy_and_test_comparison(self):
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        reports = sorted((ROOT / "results" / "test").rglob("report.json"))
        self.assertEqual(len(reports), 10)
        for path in reports:
            report = json.loads(path.read_text(encoding="utf-8"))
            low, high = report["accuracy_95ci_wilson"]
            with self.subTest(run=str(path.parent.relative_to(ROOT))):
                self.assertIn(f"{100 * report['accuracy']:.1f}% [{100 * low:.1f}, {100 * high:.1f}]", text)
        for family, body in json.loads((ROOT / "results" / "test" / "comparisons.json").read_text(encoding="utf-8"))["families"].items():
            for pair in body["pairs"]:
                p = "< 0.0001" if pair["p_holm"] < 0.0001 else f"{pair['p_holm']:.3f}"
                with self.subTest(family=family, a=pair["a"]):
                    self.assertIn(f"{100 * pair['difference']:+.1f}, h {pair['cohens_h']:+.2f}, {p} | {pair['only_a_right']} / {pair['only_b_right']} |", text)

    def test_results_readme_quotes_the_comparisons_and_the_counts_of_fixed_and_broken_answers(self):
        text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
        p_text = lambda p: "< 0.0001" if p < 0.0001 else f"{p:.3f}"                       # noqa: E731
        path = ROOT / "results" / "validation" / "comparisons.json"
        if not path.exists():
            self.skipTest("no comparison is committed yet")
        families = json.loads(path.read_text(encoding="utf-8"))["families"]
        for family, body in families.items():
            for pair in body["pairs"]:
                with self.subTest(family=family, a=pair["a"], b=pair["b"]):
                    self.assertIn(f"{100 * pair['difference']:+.1f}, h {pair['cohens_h']:+.2f}, {p_text(pair['p_holm'])}", text)
            for pair in body["pairs"]:          # A only right = fixed, B only right = broken
                self.assertIn(f"{pair['only_a_right']} / {pair['only_b_right']}", text)

    def test_every_test_file_is_listed_and_run_and_offline_holds_no_test(self):
        """`tests.FILES` (what `python -m unittest` loads) names every test file; offline.py (what replaces the network, the key and the GPU) defines no test."""
        self.assertEqual(sorted(p for p in tracked() if p.startswith("tests/")), sorted(f"tests/{m}.py" for m in ("__init__", "offline", *tests.FILES)))
        self.assertEqual(len(tests.FILES), len(set(tests.FILES)))
        self.assertNotRegex((ROOT / "tests" / "offline.py").read_text(encoding="utf-8"), r"def test_")

    def test_any_frozen_test_runs_compare_systems_fairly_one_question_file_one_decoding_per_model_and_no_repeated_fingerprint(self):
        runs = json.loads((ROOT / "results" / "protocol.json").read_text(encoding="utf-8"))["test"]["runs"]      # empty while nothing is frozen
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
        protocol = json.loads((ROOT / "results" / "protocol.json").read_text(encoding="utf-8"))
        plan = protocol["shared"]
        self.assertEqual(set(plan["models"]), set(MODELS))
        for name, cfg in MODELS.items():
            with self.subTest(model=name):
                self.assertEqual((cfg["temperature"], cfg["seed"], cfg["max_tokens"]),
                                 (plan["decoding"]["temperature"], plan["decoding"]["seed"], plan["decoding"]["max_tokens"]))
        self.assertEqual({key: (prompt["name"], prompt["sha256"]) for key, prompt in plan["prompts"].items()},
                         {"no_retrieval": (runner.PROMPT_NAME, runner.prompt_sha256()), "passages": (runner.PASSAGES_PROMPT_NAME, runner.prompt_sha256(True))})
        for path in (p for p in (ROOT / "results" / "validation").rglob("run.json") if p.parent.name != "subqueries"):   # and every answer run used them
            settings = json.loads(path.read_text(encoding="utf-8"))["settings"]
            self.assertIn((settings["prompt"], settings["prompt_sha256"]), {(p["name"], p["sha256"]) for p in plan["prompts"].values()}, path)
        grid = protocol["validation"]["retrieval"]["k_candidates"]
        self.assertEqual(grid, sorted(grid))

    def test_raw_downloads_corpus_chunks_and_keys_stay_out_of_git(self):
        for path in ("data/raw/evaluation/medqa/questions/test.jsonl", "data/raw/textbooks/corpus/train.jsonl", "data/processed/corpus/textbooks.jsonl",
                     "data/raw/cpg/CPG_128.tar.gz", "data/raw/pubmed/pubmed26n1334.xml.gz", "data/processed/corpus/pubmed.jsonl", ".env",
                     "data/raw/pmc/articles.jsonl", "data/processed/corpus/pmc.jsonl",
                     ".env.txt", "data/processed/index/medcpt/embeddings.npy", "data/processed/index/medcpt/ids.txt",
                     "data/processed/index/medcpt/manifest.json",
                     "data/processed/retrieval/medcpt/validation.jsonl", "data/processed/retrieval/medcpt.baseline/validation.partial.jsonl", "data/processed/semantic/bge_small_vectors.npy"):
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
                            "--dry-run", "--full-prompt", "--env-file", "no-such-file"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        first = json.loads((ROOT / "data" / "processed" / "evaluation" / "medqa" / "validation.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIn(f"Here is the question: {first['question']}", r.stderr + r.stdout)


class NameTests(unittest.TestCase):
    def test_a_plain_name_and_the_recorded_name_mean_the_same_search_and_no_name_is_used_twice(self):
        for column in range(3):
            self.assertEqual(len({row[column] for row in names.SEARCHES}), len(names.SEARCHES))
        self.assertEqual({row[1] for row in names.SEARCHES}, set(METHOD_OF_FOLDER.values()))                # every search has a plain name
        for plain, recorded, _ in names.SEARCHES:
            self.assertEqual((names.recorded_search(plain), names.recorded_search(recorded), names.plain_search(recorded), design_name(recorded)), (recorded, recorded, plain, plain))
        self.assertEqual((names.recorded_search("proposed"), names.recorded_search("proposed-without-reasoning")), ("hybrid.baseline", "hybrid.ordinary"))      # the finished runs depend on these
        self.assertEqual((names.full_model("llama"), names.full_model("mistral-small-3.2-24b-instruct")), ("llama-3.1-8b-instruct", "mistral-small-3.2-24b-instruct"))

    def test_every_finished_run_is_found_by_its_plain_name_and_shown_in_words(self):
        found = 0
        for path in sorted((ROOT / "results" / "validation").rglob("run.json")):
            run = names.parse_run(str(path.parent))
            if run is None:                                                   # the sub-query replies are not an answer run
                self.assertEqual(path.parent.name, "subqueries")
                continue
            self.assertNotIn("_", names.run_label(str(path.parent)))
            system = run["system"] + (f"-cutoff-{run['cut']}" if run["cut"] else "")
            name = f"{run['model']}/{system}/{run['k']}" if run["k"] else f"{run['model']}/no-retrieval"
            self.assertEqual(Path(names.find_run(name, str(ROOT / "results"))), path.parent)
            found += 1
        self.assertGreaterEqual(found, 48)
        self.assertEqual(names.run_label("results/validation/llama/proposed-without-reasoning/32-passages"), "Llama, Proposed RAG without the reasoning query, 32 passages")
        self.assertEqual(names.find_run(str(ROOT / "results")), str(ROOT / "results"))                    # a folder is taken as it is
        for wrong in ("llama/proposed", "llama/hybrid/32", "bert/proposed/32", "llama/proposed/64", "llama/proposed/32/exam"):
            with self.subTest(name=wrong), self.assertRaises(SystemExit):
                names.find_run(wrong, str(ROOT / "results"))

    def test_no_committed_result_keeps_an_old_name(self):
        self.assertFalse([p for p in tracked() if p.startswith("data/processed/filter/")])        # the RAG² filter was removed on 2026-12-19
        old = re.compile(r"_text|_k\d|hybrid|rag2|rationale|merge|ordinary|control|medcpt\.|\+|supplementary|final_protocol")
        self.assertEqual([p for p in tracked() if p.startswith("results/") and old.search(p)], [])


if __name__ == "__main__":
    unittest.main()
