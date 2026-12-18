"""The proposed RAG: RAG² (src/pipelines/baseline.py) changed in the steps its weakness points to. RAG²'s search mostly finds what the model already
believes, and its prompt can hold many copies of one text (the evidence is in results/README.md). Everything else is the
base paper's: the model's own reasoning is the query of the whole step, the balanced search (every source on its own), the MedCPT cross-encoder
re-ranking against the same reasoning, the trained filter, the answer prompt of the standard and base systems. The changes, each one a part of the method
name so that a run says which it used and any difference has one cause:
  medcpt.stepdownpool  design 2: inside each source the reasoning AND the sub-queries of the Step-Down run (command subqueries) are searched, the candidates of a source are every query's top k together (each chunk with its best
                    rank in any query) instead of the first k taken in turn: nothing is cut before the re-ranker
  hybrid.baseline   design 1: inside each source MedCPT and BGE-small both search, fused (alpha = 0.4 for BGE, Aziz et al. 2026, Eqs. 1-2); needs the BGE index
  hybrid.stepdownpool  design 7, the merge of the supervisor's concepts into RAG²: the reasoning AND every Step-Down sub-query is searched by both encoders, each
                    query's two lists fused (as design 1), the queries' lists pooled with their best rank (as medcpt.stepdownpool), re-ranked against the reasoning; needs the
                    BGE index and a `subqueries` run (`retrieve --method hybrid.stepdownpool --rationales ... --subqueries ...`)
Every one may end with +filter (made by filter-apply). The default is the main candidate, the hybrid fusion (design 1): `hybrid.baseline+filter`.
  --tau <t>         design 6, adaptive k (the supervisor's similarity threshold): of the k best passages by cross-encoder score the run keeps those whose score,
                    rescaled to 0-1 inside the question, is at least t (0.5: about 4 of 10); on any pooled search, also on plain RAG²
                    (medcpt.baseline+filter --k 10 --tau 0.5); the folder is named ..._adaptive_k<k>

Command: python -m src.main proposed --model llama-3.1-8b-instruct --dataset medqa --k 32 --dry-run   (free; then --allow-paid)
Results: results/proposed/<dataset>/<split>/<model>_<design>_k<k>/ (for example llama_hybrid_k16) (the shared prompt, answer rule and run record are in src/runner.py)."""
from src.retrieval.retriever import FILTERED, STEPDOWN_POOL, parse_method
from src.runner import rag_main

SYSTEM = "proposed"
DEFAULT_METHOD = f"hybrid.baseline{FILTERED}"       # design 1, the main candidate       # design 1, the main candidate
DEFAULT_K = 32            # the largest k of the grid 1, 2, 4, 8, 16, 32, as RAG²: one search made with k = 32 serves every k


def proposed_search(method, adaptive=False):
    """Stops on a name that is no method, and on a search that changes nothing against RAG² (those belong to the standard RAG and RAG²), unless the
    run keeps a different number of passages for each question (`adaptive`, --tau), which is a change too."""
    components, mode = parse_method(method)
    if "bge" not in components and mode != STEPDOWN_POOL and not adaptive:
        raise SystemExit(f"{method!r} is a search of the standard RAG or RAG² (python -m src.main standard or baseline); proposed takes a search with "
                         f"Step-Down sub-queries (medcpt.{STEPDOWN_POOL}) or the hybrid fusion (hybrid.baseline, hybrid.stepdownpool); "
                         f"default {DEFAULT_METHOD}")


def proposed_main(argv=None):
    return rag_main(argv, system=SYSTEM, command=SYSTEM,
                    description="The proposed RAG: RAG² with MedCPT and BGE-small fused inside each source (the main candidate), or with Step-Down sub-queries; "
                                " the passages and the question go to one model.",
                    method_help=f"the search to use (made by retrieve, and filter-apply for {FILTERED}): {DEFAULT_METHOD} "
                                f"(default), medcpt.{STEPDOWN_POOL}, hybrid.baseline, hybrid.stepdownpool, medcpt.baseline{FILTERED}, each with or without {FILTERED}",
                    default_method=DEFAULT_METHOD, check_method=proposed_search, default_k=DEFAULT_K, allow_tau=True)
