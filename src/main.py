"""The one entry point: python -m src.main <command> [options]   (python -m src.main <command> --help for the options)

Data and library (free)
  prepare-medqa  MedQA's train, validation and test splits from Hugging Face (raw: data/raw/evaluation/medqa/; processed: data/processed/evaluation/medqa/)
  build-corpus   the retrieval corpus, one source at a time (textbooks, cpg, pubmed, pmc), in the paper's sliding-window chunks (data/processed/corpus/)
  check-leakage  whether question texts occur in the corpus (counts and ids only; data/processed/corpus/leakage.json)
  audit-corpus   facts about the quality of the corpus chunks per source (counts only; data/processed/corpus/audit.json)
  build-index    the MedCPT index of the corpus, one embedding per chunk (data/processed/index/)
  retrieve       the top chunks for each question by MedCPT: the question or the model's reasoning, pooled or balanced over the sources; RAG²'s step
                 (medcpt.baseline) searches and re-ranks with the reasoning, as the paper's Figure 1 and the authors' code (data/processed/retrieval/<dataset>/)
Systems (paid: need --allow-paid; results/<system>/)
  no_retrieval   no retrieval: the model answers from its own knowledge (src/pipelines/no_retrieval.py)
  standard       the standard RAG: the question is the search text, the top k passages go to one model (src/pipelines/standard.py)
  baseline       the base paper's RAG²: reasoning query, balanced search, re-ranking, filter (src/pipelines/baseline.py)
  proposed       the proposed RAG: RAG² with MedCPT and BGE-small fused inside each source (the default, the main candidate), Step-Down sub-queries and/or a score threshold instead of a fixed k (--tau) (src/pipelines/proposed.py)
  subqueries     the Step-Down sub-queries of the proposed RAG: one model rewrites each question into 6 short searches (src/retrieval/subqueries.py)
RAG² filter (src/models/filter.py)
  filter-labels  labels for the filter: train questions answered closed-book and with one passage at a time (paid; MedQA's train questions)
  filter-train   trains the filter (Flan-T5) on those labels (on a GPU, free)
  filter-apply   marks each passage of a saved search helpful or not with the trained filter (writes <method>+filter; free)
  filter-check   is there any signal for "helpful" in the labelled pairs? AUC with 95% intervals of free signals and of Flan-T5 without training (free)
Results (free)
  evaluate       accuracy with its 95% interval and the checks of each run (report.json), with median tokens and seconds
  compare        paired comparisons of runs on the same questions (McNemar, Holm)
  retrieval-check  how often the passages of a saved search name the correct option, with the wrong options as control (free)
  evidence-check what the passages a run was given said about the option it chose; answers retrieval fixed or broke; Hit@k, MRR, MAP, NDCG (free)
  answer-similarity the supervisor's cosine, Jaccard and Jaro-Winkler answer similarity with the Wilcoxon test (free)
  cluster-check  option-anchored clusters of the passages a run was given: purity, vote accuracy, and the conflict check against the closed-book answers (free)
  evidence-funnel where the right option's evidence is lost: in the prompt, the best k, the saved pool, another search, or never; then a search of the library for each option (free)
  selection-check which passages of the saved pool make the prompt: the run's own against option-balanced selections; how often they name the right option (free)
  library-scale  would more PubMed and PMC help? the same search with a random share of their rows, with the wrong options as control (free)
  cluster-route-check  does searching only the query's nearest topic clusters change the evidence found? against the global search, wrong options as control (free)
  selective-check  can the answers of a run be trusted selectively? agreement signals between the saved runs, risk-coverage, AURC, plurality vote, arbitration (free)
  cluster-quality  silhouette, Davies-Bouldin, Calinski-Harabasz, purity and NMI of the topic clusters, and their central passages (free)
  show-answer    a question with each run's answer, the end of its explanation and the passages it was given (free; for the examples of the write-up)
  cluster-corpus topic clusters of the corpus (spherical K-means on the MedCPT article vectors; free; data/processed/clusters/)
  cluster-expansion can topic clusters of the corpus bring in a passage naming the right option that the run's own passages lack? (free)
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
            "proposed": ("src.pipelines.proposed", "proposed_main"),
            "subqueries": ("src.retrieval.subqueries", "subqueries_main"),
            "filter-labels": ("src.models.filter", "filter_labels_main"),
            "filter-train": ("src.models.filter", "filter_train_main"),
            "filter-apply": ("src.models.filter", "filter_apply_main"),
            "filter-check": ("src.models.filter", "filter_check_main"),
            "evaluate": ("src.evaluation.evaluate", "evaluate_main"), "compare": ("src.evaluation.evaluate", "compare_main"),
            "retrieval-check": ("src.evaluation.evaluate", "retrieval_check_main"),
            "evidence-check": ("src.evaluation.evaluate", "evidence_check_main"),
            "answer-similarity": ("src.evaluation.evaluate", "answer_similarity_main"),
            "cluster-check": ("src.evaluation.clusters", "cluster_check_main"),
            "evidence-funnel": ("src.evaluation.funnel", "evidence_funnel_main"),
            "selection-check": ("src.evaluation.selection", "selection_check_main"),
            "library-scale": ("src.evaluation.scaling", "library_scale_main"),
            "cluster-route-check": ("src.evaluation.routing", "cluster_route_check_main"),
            "cluster-quality": ("src.evaluation.cluster_quality", "cluster_quality_main"),
            "selective-check": ("src.evaluation.selective", "selective_check_main"),
            "show-answer": ("src.evaluation.show", "show_answer_main"),
            "cluster-corpus": ("src.retrieval.topics", "cluster_corpus_main"),
            "cluster-expansion": ("src.evaluation.expansion", "expansion_check_main"),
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
