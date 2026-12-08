"""E3, the base paper's RAG² (Sohn et al., NAACL 2025), built step by step: the model's own reasoning as the search text, a balanced search (every
source on its own), the MedCPT cross-encoder re-ranking against the original question, and the trained filter that keeps only the helpful
passages. This command answers the questions with the passages of ONE of those searches (--method); the searches are made by `retrieve` and,
for the filter, by `filter-apply` (src/models/filter.py). It refuses the plain search (medcpt): that is the standard RAG, a different system
with its own results folder (src/pipelines/standard.py).

  medcpt.rat          the reasoning as the query, one pooled search            (one step: the query)
  medcpt.bal          the question, equal numbers from every source            (one step: the balance)
  medcpt.baseline         reasoning query + balance + cross-encoder re-ranking     (the paper's retrieval, without the filter)
  <method>+filter     the same, then only the passages the filter judged helpful (the whole RAG²)

Command: python -m src.main baseline --model llama-3.1-8b-instruct --method medcpt.baseline --k 5 --dry-run   (free; then --allow-paid)
Results: results/baseline/medqa/<split>/<model>__<method>-k<k>/ (the shared prompt, answer rule and run record are in src/runner.py)."""
from src.retrieval.retriever import parse_method
from src.runner import rag_main

SYSTEM = "baseline"
DEFAULT_METHOD = "medcpt.baseline"


def not_the_standard_search(method):
    parse_method(method)                                  # a name that is no method at all stops here, with the list of methods
    if method == "medcpt":
        raise SystemExit("baseline does not use the plain search (medcpt): that is the standard RAG, use python -m src.main standard; "
                         "here use medcpt.rat, medcpt.bal, medcpt.baseline or one of them followed by +filter")


def baseline_main(argv=None):
    return rag_main(argv, system=SYSTEM, command=SYSTEM,
                    description="E3, the base paper's RAG²: the passages of one of its retrieval steps (reasoning query, balanced search, "
                                "re-ranking, filter) and the question go to one model.",
                    method_help="the search results (made by retrieve, and filter-apply for +filter) to use: medcpt.rat, medcpt.bal, "
                                "medcpt.baseline (default) or one of them followed by +filter", default_method=DEFAULT_METHOD,
                    check_method=not_the_standard_search)
