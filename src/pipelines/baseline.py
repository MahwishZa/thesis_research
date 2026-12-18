"""The base paper's RAG² (Sohn et al., NAACL 2025): the model's own reasoning (rationale) as the query of the whole retrieval step, a balanced
search (every source on its own) whose pooled candidates the MedCPT cross-encoder re-ranks against the same rationale, and the trained filter, which
reads each snippet with the initial query and keeps only the helpful ones; the answer prompt holds the kept snippets and the initial query. This is
the paper's Figure 1 (the initial query is drawn only into the filter and answer prompts) and Section 3.3 ("we search for document snippets solely
using the rationale"), and exactly the authors' code (dmis-lab/RAG2 retriever/main.py passes the rationale file both to the query encoder and to
rerank.py). The default search is the whole method, `medcpt.baseline+filter` (made by `retrieve --method medcpt.baseline`, then `filter-apply`).
A search re-ranked against the question (an earlier misreading of the Figure 1 caption) is refused. Every other RAG² variant is accepted too, for ablations such as the paper's own "RAG² w/o filter"
(`medcpt.baseline`, Figure 3), the reasoning query alone (`medcpt.rat`) or the balanced search alone (`medcpt.bal`); only the plain question search
belongs to the standard RAG (src/pipelines/standard.py).

Command: python -m src.main baseline --model llama-3.1-8b-instruct --method medcpt.baseline+filter --k 32 --dry-run   (free; then --allow-paid)
Results: results/baseline/<dataset>/<split>/<model>_<design>_k<k>/ (for example llama_rag2_k16) (the shared prompt, answer rule and run record are in src/runner.py)."""
from src.retrieval.retriever import STEPDOWN_POOL, parse_method
from src.runner import rag_main

SYSTEM = "baseline"
DEFAULT_METHOD = "medcpt.baseline+filter"
DEFAULT_K = 32            # the largest k of the paper's grid 1, 2, 4, 8, 16, 32 (k is chosen on validation; one search made with k = 32 serves every k)


def rag2_search(method):
    """Stops on a name that is no method, and on the plain question search (with or without the filter), which is the standard RAG."""
    components, mode = parse_method(method)               # a name that is no method at all stops here, with the list of methods
    if "bge" in components or mode == STEPDOWN_POOL:
        raise SystemExit(f"{method!r} is a search of the proposed RAG (Step-Down sub-queries or the hybrid search): python -m src.main proposed")
    if mode is None:
        raise SystemExit(f"{method!r} is the plain question search of the standard RAG: python -m src.main standard; baseline takes a RAG² search "
                         f"(default {DEFAULT_METHOD}; also medcpt.baseline, medcpt.rat, medcpt.bal, each with or without +filter)")


def baseline_main(argv=None):
    return rag_main(argv, system=SYSTEM, command=SYSTEM,
                    description="The base paper's RAG²: the passages of its retrieval (reasoning query, balanced search, re-ranking, trained "
                                "filter) and the question go to one model; RAG² variants without one of the steps are accepted for ablations.",
                    method_help=f"the search results to use (made by retrieve, and filter-apply for +filter): {DEFAULT_METHOD} (default, the "
                                "whole method), medcpt.baseline (the paper's 'RAG² w/o filter'), medcpt.rat, medcpt.bal, each also with +filter",
                    default_method=DEFAULT_METHOD, check_method=rag2_search, default_k=DEFAULT_K)
