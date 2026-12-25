"""The statistical tests, intervals and effect sizes of the evaluation protocol, plain functions of numbers, each from its source:
  wilson         Wilson's score interval of a proportion (Wilson 1927, JASA 22:209-212)
  mcnemar_exact  McNemar's test in its exact (binomial) form (McNemar 1947, Psychometrika 12:153-157)
  holm           Holm's step-down correction for several tests (Holm 1979, Scand. J. Statistics 6:65-70)
  cohens_h       the effect size of two accuracies (Cohen 1988)
  wilcoxon_signed_rank  the paired test of per-question numbers of two runs (Wilcoxon 1945, Biometrics Bulletin 1:80-83), the supervisor's test for similarity
                 values (Aziz et al. 2026, Table 6); right or wrong answers keep McNemar's test
The measures these are applied to (accuracy, ranking, similarity, cost) are in src/evaluation/metrics.py."""

import math

Z95 = 1.959963984540054


def wilson_exact(k, n, z=Z95):
    """Wilson's score interval of k successes in n trials, as (low, high), not rounded."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def wilson(k, n, z=Z95):
    """Wilson's 95% score interval of k successes in n trials, as [low, high]."""
    if n == 0:
        return [None, None]
    low, high = wilson_exact(k, n, z)
    return [round(low, 6), round(high, 6)]


def cohens_h(p1, p2):
    """Cohen's h (1988) of two proportions: 2 asin(sqrt p1) - 2 asin(sqrt p2); about 0.2 is a small, 0.5 a medium, 0.8 a large effect."""
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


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


def wilcoxon_signed_rank(first, second):
    """(W+, W-, pairs used, two-sided p) of the Wilcoxon signed-rank test on paired numbers: the differences first - second, zeros left out,
    their sizes ranked (ties share the average rank). The p-value is exact when no more than 25 pairs are used and no sizes tie, and
    otherwise comes from the normal approximation with the tie correction and a continuity correction of 0.5. No pair differing: p = 1."""
    diffs = [a - b for a, b in zip(first, second, strict=True) if a != b]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0, 1.0
    order = sorted(range(n), key=lambda i: abs(diffs[i]))
    ranks, i, ties = [0.0] * n, 0, []
    while i < n:
        j = i
        while j + 1 < n and abs(diffs[order[j + 1]]) == abs(diffs[order[i]]):
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        ties.append(j - i + 1)
        i = j + 1
    plus = sum(r for r, d in zip(ranks, diffs, strict=True) if d > 0)
    minus = n * (n + 1) / 2 - plus
    if n <= 25 and all(t == 1 for t in ties):
        counts = [1] + [0] * (n * (n + 1) // 2)                  # counts[w]: the sign patterns whose positive ranks sum to w
        for rank in range(1, n + 1):
            for w in range(len(counts) - 1, rank - 1, -1):
                counts[w] += counts[w - rank]
        low = int(min(plus, minus))
        p = min(1.0, 2 * sum(counts[: low + 1]) / 2 ** n)
    else:
        mean = n * (n + 1) / 4
        variance = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties) / 48
        z = max(0.0, abs(plus - mean) - 0.5) / math.sqrt(variance) if variance > 0 else 0.0
        p = min(1.0, math.erfc(z / math.sqrt(2)))
    return plus, minus, n, p
