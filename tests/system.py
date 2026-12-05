"""System tests: the committed repository and the program as a whole. The layout is the researcher's (2026-12-03), every command
answers --help, and a dry run shows the prompt of a real question without a key."""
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


def tracked():
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return out.splitlines()


class WorkspaceTests(unittest.TestCase):
    def test_the_top_level_is_the_one_fixed_for_the_new_direction(self):
        top = {p.split("/")[0] for p in tracked()}
        self.assertEqual(top, {".claude", ".gitattributes", ".gitignore", "README.md", "data", "requirements.txt", "results", "src",
                               "tests"})

    def test_the_data_folder_holds_the_processed_medqa_splits_their_report_and_the_datasheet(self):
        data = sorted(p[len("data/"):] for p in tracked() if p.startswith("data/"))
        required = ["DATASHEET.md", *(f"processed/medqa/{f}" for f in ("report.json", "test.jsonl", "train.jsonl", "validation.jsonl"))]
        optional = ["processed/corpus/report.json", "processed/corpus/leakage.json", "processed/index/report.json"]
        self.assertTrue(set(required) <= set(data) <= set(required + optional), data)

    def test_the_results_folder_holds_one_folder_per_system_and_only_protocol_files_and_runs(self):
        files = [p for p in tracked() if p.startswith("results/")]
        systems = ("baseline_rag", "llm_only", "proposed_rag")
        self.assertTrue({f"results/{s}/README.md" for s in systems} <= set(files))
        allowed = re.compile(r"results/((%s)/README\.md|(%s)/medqa/(validation|test)/[^/]+/(predictions\.jsonl|run\.json|report\.json)|"
                             r"experiments\.jsonl|protocol\.json|final_protocol\.json|comparisons/[^/]+\.json)$" % ("|".join(systems), "|".join(systems)))
        self.assertEqual([p for p in files if not allowed.match(p)], [])

    def test_src_is_the_researchers_package_layout(self):
        self.assertEqual(sorted(p for p in tracked() if p.startswith("src/")),
                         sorted(f"src/{m}.py" for m in ("__init__", "main", "status", "utils", "data/preprocessing", "models/model", "models/embeddings",
                                                        "pipelines/llm_only", "pipelines/baseline_rag",
                                                        "pipelines/proposed_rag", "retrieval/corpus", "retrieval/indexer",
                                                        "retrieval/retriever", "evaluation/evaluate", "evaluation/metrics")))

    def test_tests_are_the_four_levels_and_all_four_are_run(self):
        self.assertEqual(sorted(p for p in tracked() if p.startswith("tests/")),
                         sorted(f"tests/{m}.py" for m in ("__init__", "unit", "integration", "system", "acceptance")))
        self.assertEqual(set(tests.FILES), {"unit", "integration", "system", "acceptance"})

    def test_the_frozen_test_runs_compare_systems_fairly_one_question_file_one_decoding_per_model_and_no_repeated_fingerprint(self):
        runs = json.loads((ROOT / "results" / "final_protocol.json").read_text(encoding="utf-8"))["runs"]
        self.assertEqual({(r["dataset"], r["split"]) for r in runs}, {("medqa", "test")})
        self.assertEqual(len({r["questions_sha256"] for r in runs}), 1)                    # every system answers the same questions
        self.assertEqual(len({r["config_sha256"] for r in runs}), len(runs))               # no fingerprint is listed twice
        by_model = {}
        for r in runs:
            by_model.setdefault(r["model"], []).append(r)
        for model, entries in by_model.items():
            with self.subTest(model=model):
                self.assertEqual(len({json.dumps(e["model_settings"], sort_keys=True) for e in entries}), 1)    # one decoding setting per model
                self.assertEqual(sorted(e["system"] for e in entries), ["baseline_rag", "llm_only"])               # each model in both systems
        shared = {(r["model_settings"]["temperature"], r["model_settings"]["seed"], r["model_settings"]["max_tokens"]) for r in runs}
        self.assertEqual(shared, {(0.0, 0, 1024)})                                          # the same temperature, seed and output limit for all
        self.assertEqual({json.dumps(r["retrieval"], sort_keys=True) for r in runs if r["system"] == "baseline_rag"}, {'{"k": 5, "method": "bge"}'})

    def test_the_readme_holds_only_the_overview_and_the_objectives(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^#{2,3} (.+)$", readme, re.M), ["Overview", "Objectives"])

    def test_raw_downloads_corpus_chunks_and_keys_stay_out_of_git(self):
        for path in ("data/raw/medqa/questions/test.jsonl", "data/raw/textbooks/corpus/train.jsonl", "data/processed/corpus/textbooks.jsonl",
                     "data/raw/cpg/CPG_128.tar.gz", "data/raw/pubmed/pubmed26n1334.xml.gz", "data/processed/corpus/pubmed.jsonl", ".env",
                     ".env.txt", "data/processed/index/medcpt/embeddings.npy", "data/processed/index/medcpt/ids.txt",
                     "data/processed/index/medcpt/manifest.json", "data/processed/index/bm25/docs.bin",
                     "data/processed/retrieval/bm25/validation.jsonl"):
            with self.subTest(path=path):
                self.assertEqual(subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode, 0)

    def test_every_command_answers_help(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                r = subprocess.run([sys.executable, "-m", "src.main", command, "--help"], cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, r.stderr)

    def test_a_dry_run_shows_the_prompt_without_a_key(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
        r = subprocess.run([sys.executable, "-m", "src.main", "llm-only", "--model", "llama-3.1-8b-instruct", "--dataset", "medqa",
                            "--dry-run", "--env-file", "no-such-file"], cwd=ROOT, capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        first = json.loads((ROOT / "data" / "processed" / "medqa" / "validation.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIn(f"Here is the question: {first['question']}", r.stderr + r.stdout)
