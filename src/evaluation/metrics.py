"""The statistical measures of the evaluation protocol (see src/evaluation/evaluate.py), each from its source:
  wilson         Wilson's score interval of a proportion (Wilson 1927, JASA 22:209-212)
  mcnemar_exact  McNemar's test in its exact (binomial) form (McNemar 1947, Psychometrika 12:153-157)
  holm           Holm's step-down correction for several tests (Holm 1979, Scand. J. Statistics 6:65-70)"""
import math

Z95 = 1.959963984540054


def wilson(k, n, z=Z95):
    """Wilson's 95% score interval of k successes in n trials, as [low, high]."""
    if n == 0:
        return [None, None]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value: a binomial test (p = 0.5) on the b + c questions where the two runs disagree."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvalues):
    """Holm's step-down adjusted p-values, in the order given."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted
