"""The tests of the research code. Run them all from the repository folder with:  python -m unittest
One file per stage of the research, each with the unit tests and the integration tests of its code side by side (the docstring of each file names the code):
library.py (question sets, corpus, index), search.py (the searches and the sub-queries), runs.py (the run loop, the systems, the client, scores and
comparisons), filter.py (the RAG² filter). repository.py checks the committed repository as a whole, status.py the real data on the researcher's laptop,
offline.py has what lets the tests run without network, key or GPU (a fake model client, fake encoders, a small fake corpus and index; no test)."""
import logging
import unittest

FILES = ("library", "search", "runs", "filter", "repository", "status")


def load_tests(loader, standard_tests, pattern):
    logging.disable(logging.INFO)          # the commands' progress lines would only clutter the test output
    suite = unittest.TestSuite()
    for name in FILES:
        suite.addTests(loader.loadTestsFromName(f"tests.{name}"))
    return suite
