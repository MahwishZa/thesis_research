"""The one entry point: python -m src.main <command> [options]   (python -m src.main <command> --help for the options)

Data and library (free)
  prepare-medqa  MedQA's train, validation and test splits from Hugging Face (raw: data/raw/evaluation/medqa/; processed: data/processed/evaluation/medqa/)
  build-corpus   the retrieval corpus, one source at a time (textbooks, cpg, pubmed, pmc), in recursive chunks, cleaned, without the chunks that copy a question (data/processed/corpus/)
  check-leakage  whether question texts occur in the corpus (counts and ids only; data/processed/corpus/leakage.json)
  audit-corpus   facts about the quality of the corpus chunks per source (counts only; data/processed/corpus/audit.json)
  build-index    the MedCPT index of the corpus, one embedding per chunk (data/processed/index/)
  retrieve       the best passages for each question: --search standard, proposed, proposed-without-reasoning, ... (add --model for a search made from a model's reasoning)
  vector-index-check  FAISS flat inner-product indexes of the MedCPT index and a check that they find the same chunks as the NumPy search (free; retrieve uses them by default; --backend numpy is the reference)
  group-check    do the passages found for a question form clear and useful topic groups? The first check of Paper 2 (free; data/processed/groups/)
  textbook-check do the textbooks form clear, stable topics that join several books, and do look-alike conditions land next to each other? (free; data/processed/topics/)
Systems (paid: need --allow-paid; results/<split>/<model>/<system>/)
  no_retrieval   no retrieval: the model answers from its own knowledge (src/pipelines/no_retrieval.py)
  standard       the standard RAG: the question and its options are the search text, the top k passages go to one model (src/pipelines/standard.py); --control gives each question the passages of another question (the random-passage control)
  proposed       the proposed RAG, or a variant of it with --search (src/pipelines/proposed.py)
  subqueries     the Step-Down sub-queries of the proposed RAG: the model steps its own reasoning down into 6 short searches (src/retrieval/subqueries.py)
Results (free; a run is named <model>/<system>/<passages>, e.g. llama/proposed/32 or llama/no-retrieval)
  evaluate       accuracy with its 95% interval and the checks of each run (report.json), with median tokens and seconds
  compare        paired comparisons of runs on the same questions (McNemar, Holm)
  evidence-check the passages a run was given as a ranked list: Hit@1/3/5, MRR, MAP, NDCG (free)
  answer-similarity the cosine similarity (Aziz et al. 2026) of the reply to the right option, with the Wilcoxon test (free)
  measures       does retrieval help or hurt? effect size, McNemar with Holm, answers fixed and broken, cost per correct answer (free; fixed rules, no judge model)
  show-answer    a question with each run's answer, the end of its explanation and the passages it was given (free; for the examples of the write-up)
  models         price and availability of the answering models on OpenRouter (free)"""
import importlib
import sys

from src.utils import NETWORK_ERRORS

COMMANDS = {"prepare-medqa": ("src.data.preprocessing", "prepare_medqa_main"),
            "build-corpus": ("src.retrieval.corpus", "build_corpus_main"), "build-index": ("src.retrieval.indexer", "build_index_main"),
            "check-leakage": ("src.retrieval.corpus", "check_leakage_main"), "audit-corpus": ("src.retrieval.corpus", "audit_corpus_main"),
            "retrieve": ("src.retrieval.retriever", "retrieve_main"),
            "vector-index-check": ("src.retrieval.indexer", "vector_index_check_main"),
            "group-check": ("src.retrieval.groups", "group_check_main"),
            "textbook-check": ("src.retrieval.topics", "textbook_check_main"),
            "no_retrieval": ("src.pipelines.no_retrieval", "no_retrieval_main"),
            "standard": ("src.pipelines.standard", "standard_main"),
            "proposed": ("src.pipelines.proposed", "proposed_main"),
            "subqueries": ("src.retrieval.subqueries", "subqueries_main"),
            "evaluate": ("src.evaluation.evaluate", "evaluate_main"), "compare": ("src.evaluation.evaluate", "compare_main"),
            "evidence-check": ("src.evaluation.evaluate", "evidence_check_main"),
            "answer-similarity": ("src.evaluation.evaluate", "answer_similarity_main"),
            "measures": ("src.evaluation.evaluate", "measures_main"),
            "show-answer": ("src.evaluation.evaluate", "show_answer_main"),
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
    try:
        return getattr(importlib.import_module(module), function)(argv[1:])
    except KeyboardInterrupt:
        print("\nstopped. What was finished is saved: run the same command again to continue.", file=sys.stderr)
        return 130
    except NETWORK_ERRORS as e:
        print(f"\nstopped: a server could not be reached or refused the request ({e}). What was finished is saved: run the same command again to continue.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
