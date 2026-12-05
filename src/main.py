"""The one entry point: python -m src.main <command> [options]   (python -m src.main <command> --help for the options)

  prepare-medqa  MedQA's train, validation and test splits from Hugging Face (raw: data/raw/medqa/; processed: data/processed/medqa/)
  build-corpus   the textbook corpus: MedQA's 18 textbooks in 128-word chunks (data/processed/corpus/)
  models         price and availability of the answering models on OpenRouter (free)
  llm-only       the closed-book system on one set (paid: needs --allow-paid)
  evaluate       accuracy with its 95% interval and the checks of each run (report.json)
  compare        paired comparisons of runs on the same questions (McNemar, Holm)"""
import importlib
import sys

COMMANDS = {"prepare-medqa": ("src.data.preprocessing", "prepare_medqa_main"),
            "build-corpus": ("src.retrieval.corpus", "build_corpus_main"), "models": ("src.models.model", "models_main"),
            "llm-only": ("src.pipelines.llm_only", "llm_only_main"), "evaluate": ("src.evaluation.evaluate", "evaluate_main"),
            "compare": ("src.evaluation.evaluate", "compare_main")}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    module, function = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), function)(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
