"""The one entry point: python -m src.main <command> [options]   (python -m src.main <command> --help for the options)

Data and library (free)
  prepare-medqa  MedQA's train, validation and test splits from Hugging Face (raw: data/raw/medqa/; processed: data/processed/medqa/)
  build-corpus   the retrieval corpus, one source at a time (textbooks, cpg, pubmed, pmc), in the paper's sliding-window chunks (data/processed/corpus/)
  check-leakage  whether question texts occur in the corpus (counts and ids only; data/processed/corpus/leakage.json)
  audit-corpus   facts about the quality of the corpus chunks per source (counts only; data/processed/corpus/audit.json)
  build-index    the MedCPT index of the corpus, one embedding per chunk (data/processed/index/)
  retrieve       the top chunks for each question by MedCPT: the question or the model's reasoning, pooled or balanced over the sources, re-ranked (data/processed/retrieval/)
Systems (paid: need --allow-paid; results/<system>/)
  no_retrieval   E1, no retrieval: the model answers from its own knowledge (src/pipelines/no_retrieval.py)
  standard       E2, the standard RAG: the question is the search text, the top k passages go to one model (src/pipelines/standard.py)
  baseline       E3, the base paper's RAG²: reasoning query, balanced search, re-ranking, filter (src/pipelines/baseline.py)
RAG² filter (src/models/filter.py)
  filter-labels  labels for the filter: train questions answered closed-book and with one passage at a time (paid)
  filter-train   trains the filter (Flan-T5) on those labels or on that file (on a GPU, free)
  filter-apply   marks each passage of a saved search helpful or not with the trained filter (writes <method>+filter; free)
  filter-check   is there any signal for "helpful" in the labelled pairs? AUC with 95% intervals of free signals and of Flan-T5 without training (free)
Results (free)
  evaluate       accuracy with its 95% interval and the checks of each run (report.json)
  compare        paired comparisons of runs on the same questions (McNemar, Holm)
  models         price and availability of the answering models on OpenRouter (free)"""
import importlib
import sys

COMMANDS = {"prepare-medqa": ("src.data.preprocessing", "prepare_medqa_main"),
            "build-corpus": ("src.retrieval.corpus", "build_corpus_main"), "build-index": ("src.retrieval.indexer", "build_index_main"),
            "check-leakage": ("src.retrieval.corpus", "check_leakage_main"), "audit-corpus": ("src.retrieval.corpus", "audit_corpus_main"),
            "retrieve": ("src.retrieval.retriever", "retrieve_main"),
            "no_retrieval": ("src.pipelines.no_retrieval", "no_retrieval_main"),
            "standard": ("src.pipelines.standard", "standard_main"),
            "baseline": ("src.pipelines.baseline", "baseline_main"),
            "filter-labels": ("src.models.filter", "filter_labels_main"),
            "filter-train": ("src.models.filter", "filter_train_main"),
            "filter-apply": ("src.models.filter", "filter_apply_main"),
            "filter-check": ("src.models.filter", "filter_check_main"),
            "evaluate": ("src.evaluation.evaluate", "evaluate_main"), "compare": ("src.evaluation.evaluate", "compare_main"),
            "models": ("src.models.model", "models_main")}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    for stream in (sys.stdout, sys.stderr):             # a Windows console (cp1252) cannot print marks such as ◻ in help texts
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        asked = bool(argv) and argv[0] not in ("-h", "--help")
        if asked:
            print(f"unknown command {argv[0]!r}", file=sys.stderr)
        print(__doc__)
        return 2 if asked else 0
    module, function = COMMANDS[argv[0]]
    return getattr(importlib.import_module(module), function)(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
