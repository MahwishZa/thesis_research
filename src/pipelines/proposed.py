"""The proposed RAG and its variants."""

from src.names import plain_search, recorded_search
from src.retrieval.retriever import REASONING_QUERY, RERANKED, parse_method
from src.runs import rag_main


# The proposed RAG adapts the retrieval steps of RAG² (Sohn et al. 2025) and the score fusion of the supervisor's paper (Aziz et al. 2026, Eqs. 1-2, alpha = 0.4 for BGE):
# the model's own reasoning is the query; each of the four sources is searched on its own by MedCPT and BGE-small, whose scores are fused; the MedCPT cross-encoder
# re-ranks the candidates against the same reasoning; the k best go to the model.
#
# --search chooses the system; each name changes one thing, so that a difference has one cause (src/names.py lists the names, src/retrieval/retriever.py explains them):
#   proposed                     the system above (the default)
#   proposed-without-reasoning   the question and its options are the query instead of the reasoning: shows what the reasoning adds
#   proposed-without-fusion      MedCPT alone, without BGE-small: shows what the second encoder adds
#   reasoning-query              the reasoning with one simple search, without balanced sources, fusion or re-ranking
#   proposed-with-subqueries     six sub-queries written from the reasoning are searched too: a variant that was not adopted
# --min-score keeps only passages above a re-ranker score: also a variant that was not adopted.
#
# Command: python -m src.main proposed --model llama --k 32 --dry-run   (free; then --allow-paid)
# Results: results/<split>/<model>/<system>/<k>-passages/, with the plain names above

PROPOSED = "proposed"
PROPOSED_METHOD = recorded_search("proposed")
PROPOSED_K = 32            # the largest k of the grid 1, 2, 4, 8, 16, 32, as RAG²: one search made with k = 32 serves every k


def proposed_search(method):
    """Stops on a name that is no search and on the searches of the other systems: the standard RAG."""
    _, mode = parse_method(method)
    if mode not in RERANKED and mode != REASONING_QUERY:
        raise SystemExit(f"{plain_search(method)!r} is not a search of the proposed RAG (the standard RAG has its own command: python -m src.main standard)")


def proposed_main(argv=None):
    return rag_main(argv, system=PROPOSED, command=PROPOSED,
                    description="The proposed RAG, or one of its variants (--search): the passages and the question go to one model.",
                    method_help="proposed (default), proposed-without-reasoning, proposed-without-fusion, proposed-with-subqueries or reasoning-query",
                    default_method=PROPOSED_METHOD, check_method=proposed_search, default_k=PROPOSED_K, allow_min_score=True)
