"""The one entry point: python -m src.main <command> [options]   (python -m src.main <command> --help for the options)

  prepare-medqa  MedQA's train, validation and test splits from Hugging Face (raw: data/raw/medqa/; processed: data/processed/medqa/)
  build-corpus   the retrieval corpus, one source at a time (textbooks, cpg, pubmed, pmc), in the paper's sliding-window chunks (data/processed/corpus/)
  check-leakage  whether question texts occur in the corpus (counts and ids only; data/processed/corpus/leakage.json)
  audit-corpus   facts about the quality of the corpus chunks per source (counts only; data/processed/corpus/audit.json)
  build-index    the MedCPT index of the corpus, one embedding per chunk (data/processed/index/)
  retrieve       the top chunks for each question by MedCPT: the question or the model's reasoning, pooled or balanced over the sources, re-ranked (data/processed/retrieval/)
  status         every pipeline file against its report, and every run (read-only; exit code 1 on a problem)
  models         price and availability of the answering models on OpenRouter (free)
  baseline-rag   the standard RAG system: the retrieved passages and the question go to one model (paid: needs --allow-paid)
  llm-only       the closed-book system on one split (paid: needs --allow-paid)
  evaluate       accuracy with its 95% interval and the checks of each run (report.json)
  compare        paired comparisons of runs on the same questions (McNemar, Holm)"""
import importlib
import sys

COMMANDS = {"prepare-medqa": ("src.data.preprocessing", "prepare_medqa_main"),
            "build-corpus": ("src.retrieval.corpus", "build_corpus_main"), "build-index": ("src.retrieval.indexer", "build_index_main"),
            "check-leakage": ("src.retrieval.corpus", "check_leakage_main"),
            "audit-corpus": ("src.retrieval.corpus", "audit_corpus_main"),
            "retrieve": ("src.retrieval.retriever", "retrieve_main"), "models": ("src.models.model", "models_main"),
            "status": ("src.status", "status_main"),
            "llm-only": ("src.pipelines.llm_only", "llm_only_main"),
            "baseline-rag": ("src.pipelines.baseline_rag", "baseline_rag_main"), "evaluate": ("src.evaluation.evaluate", "evaluate_main"),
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
