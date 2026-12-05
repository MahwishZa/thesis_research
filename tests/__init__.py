"""The tests of the research code. Run them all from the repository folder with:  python -m unittest
The test files have plain names (unit, integration, system, acceptance), so they are loaded here."""
import logging
import unittest

FILES = ("unit", "integration", "system", "acceptance")


def load_tests(loader, standard_tests, pattern):
    logging.disable(logging.INFO)          # the commands' progress lines would only clutter the test output
    suite = unittest.TestSuite()
    for name in FILES:
        suite.addTests(loader.loadTestsFromName(f"tests.{name}"))
    return suite
