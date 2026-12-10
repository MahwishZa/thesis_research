"""E3, the base paper's RAG² (Sohn et al., NAACL 2025): the model's own reasoning as the search text, a balanced search (every source on its
own), the MedCPT cross-encoder re-ranking against the original question, and the TRAINED filter that keeps only the helpful passages. This command
answers the questions with the passages of the whole method, `medcpt.baseline+filter`; the searches are made by `retrieve` and, for the filter, by
`filter-apply` (src/models/filter.py). It refuses every search without the filter: the plain search is the standard RAG (src/pipelines/standard.py),
and the steps before the filter are not E3 (a filter that is not trained is not used: the supervisor's decision of 2026-12-09).

Command: python -m src.main baseline --model llama-3.1-8b-instruct --method medcpt.baseline+filter --k 5 --dry-run   (free; then --allow-paid)
Results: results/baseline/medqa/<split>/<model>__medcpt.baseline+filter-k<k>/ (the shared prompt, answer rule and run record are in src/runner.py)."""
from src.retrieval.retriever import parse_method
from src.runner import rag_main

SYSTEM = "baseline"
DEFAULT_METHOD = "medcpt.baseline+filter"


def only_the_whole_method(method):
    parse_method(method)                                  # a name that is no method at all stops here, with the list of methods
    if method != DEFAULT_METHOD:
        raise SystemExit(f"baseline answers with the whole RAG² only: use --method {DEFAULT_METHOD} (made by retrieve --method medcpt.baseline, "
                         "then filter-apply); the plain search (medcpt) is the standard RAG, python -m src.main standard")


def baseline_main(argv=None):
    return rag_main(argv, system=SYSTEM, command=SYSTEM,
                    description="E3, the base paper's RAG²: the passages of its whole retrieval (reasoning query, balanced search, re-ranking, "
                                "trained filter) and the question go to one model.",
                    method_help="the search results to use (made by retrieve, then filter-apply): medcpt.baseline+filter (the only one)",
                    default_method=DEFAULT_METHOD, check_method=only_the_whole_method)
