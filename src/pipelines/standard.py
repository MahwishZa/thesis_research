"""The standard (naive) RAG: the question is the search text, one pooled MedCPT search over the whole library, the top k passages go into the
prompt, and one model answers. Nothing else: no reasoning query, no balancing of the sources, no re-ranking, no filter. Those belong to the base
paper's RAG² (src/pipelines/baseline.py); this command refuses their searches so that the two systems cannot be mixed up by a wrong --method.

Command: python -m src.main standard --model llama-3.1-8b-instruct --k 1 --dry-run   (free; then --allow-paid)
Results: results/standard/<dataset>/<split>/<model>_standard_k<k>/ (for example llama_standard_k1) (the shared prompt, answer rule and run record are in src/runner.py)."""
from src.runner import rag_main

SYSTEM = "standard"
METHOD = "medcpt"          # the only search this system uses: the question, one pooled search
DEFAULT_K = 1              # the base paper reports its plain MedCPT baseline at k = 1 only (Table 2); the standard RAG is run at k = 1


def only_the_standard_search(method):
    if method != METHOD:
        raise SystemExit(f"standard uses only the standard search ({METHOD}); {method!r} belongs to the base-paper RAG²: "
                         f"use python -m src.main baseline --method {method}")


def standard_main(argv=None):
    return rag_main(argv, system=SYSTEM, command=SYSTEM,
                    description="The standard RAG: the question is the search text; the top k passages and the question go to one model.",
                    method_help=f"the search results (made by retrieve) to use; only {METHOD} (default)", default_method=METHOD,
                    check_method=only_the_standard_search, default_k=DEFAULT_K)
