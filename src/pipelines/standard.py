"""The standard RAG: the question and its options are the search text, the top k passages go to the model."""

from src.names import plain_search, recorded_search
from src.runs import rag_main


# The standard (naive) RAG: the question and its four options are the search text, one pooled MedCPT search over the whole library, the top k passages go into the
# prompt, and one model answers. Nothing else: no reasoning query, no balancing of the sources, no re-ranking, no filter. Those belong to the proposed RAG
# (src/pipelines/proposed.py); this command refuses their searches so that the two systems cannot be mixed up by a wrong --search.
#
# The options are in the search text because the reasoning query of the proposed RAG was written after the model saw them: both systems search with the same
# information. An earlier form that searched with the question alone was replaced on 2026-12-23 (.claude/decisions.md).
#
# Command: python -m src.main standard --model llama --k 8 --dry-run   (free; then --allow-paid)
# Results: results/<split>/<model>/standard/<k>-passages/ (the control: random-passages) (the shared prompt, answer rule and run record are in src/runs.py).

STANDARD = "standard"
STANDARD_METHOD = recorded_search("standard")          # the only search this system uses: the question and its options, one pooled search
STANDARD_K = 32             # the same default as the proposed RAG: every system runs on the same grid 1, 2, 4, 8, 16, 32 (--k), none has a special k (her instruction, 2026-12-20)


def only_the_standard_search(method):
    if method != STANDARD_METHOD:
        raise SystemExit(f"the standard RAG uses only its own search; {plain_search(method)!r} is not it. "
                         f"The searches of the proposed RAG are run with python -m src.main proposed --search <name>")


def standard_main(argv=None):
    return rag_main(argv, system=STANDARD, command=STANDARD,
                    description="The standard RAG: the question and its options are the search text; the top k passages and the question go to one model.",
                    method_help="only standard (default)", default_method=STANDARD_METHOD,
                    check_method=only_the_standard_search, default_k=STANDARD_K, allow_control=True)
