"""The statistical measures of the evaluation protocol (see src/evaluation/evaluate.py), each from its source:
  wilson         Wilson's score interval of a proportion (Wilson 1927, JASA 22:209-212)
  mcnemar_exact  McNemar's test in its exact (binomial) form (McNemar 1947, Psychometrika 12:153-157)
  holm           Holm's step-down correction for several tests (Holm 1979, Scand. J. Statistics 6:65-70)
  auc_rank       the area under the ROC curve by the rank-sum (Mann-Whitney U), None for one kind of target (Hanley and McNeil 1982, Radiology 143:29-36)
  newcombe_paired  the 95% interval of the difference of two accuracies on the same questions (Newcombe 1998, Statistics in Medicine 17:2635-2650, method 10)
  wilcoxon_signed_rank  the paired test of per-question numbers (similarities, ranking scores) of two runs (Wilcoxon 1945, Biometrics Bulletin 1:80-83),
                 the supervisor's paired test for similarity values (Aziz et al. 2026, Table 6); right or wrong answers keep McNemar's test
  jaccard_tokens, jaro_winkler, cosine  the three similarity functions of the supervisor's evaluation (Aziz et al. 2026, Section 3.6 and Table 6):
                 token-level Jaccard, character-level Jaro-Winkler (Winkler 1990), and the cosine of two embedding vectors
  ranking_figures  Hit@k, reciprocal rank, average precision and NDCG of one ranked list of 0/1 relevance (Jarvelin and Kekalainen 2002,
                 ACM TOIS 20:422-446, for NDCG)"""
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


def newcombe_paired(both, only_a, only_b, neither, z=Z95):
    """The 95% interval [low, high] of accuracy A minus accuracy B on the same questions, from the four counts of the 2 x 2 table: right in both,
    right only in A, right only in B, right in neither. Newcombe's method 10: the Wilson intervals of the two accuracies, joined through the
    correlation phi of the two runs' right and wrong answers (the same questions make the two accuracies move together, so the interval is narrower
    than for two independent samples). A table with an empty margin (a run that is always right or always wrong) takes phi = 0."""
    n = both + only_a + only_b + neither
    if n == 0:
        return [None, None]
    p1, p2 = (both + only_a) / n, (both + only_b) / n
    l1, u1 = wilson_exact(both + only_a, n, z)
    l2, u2 = wilson_exact(both + only_b, n, z)
    margins = (both + only_a) * (only_b + neither) * (both + only_b) * (only_a + neither)
    phi = (both * neither - only_a * only_b) / math.sqrt(margins) if margins else 0.0
    delta = p1 - p2
    low = delta - math.sqrt(max(0.0, (p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2)))
    high = delta + math.sqrt(max(0.0, (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)))
    return [round(low, 6), round(high, 6)]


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


def auc_rank(scores, targets):
    """Area under the ROC curve by the rank-sum (Mann-Whitney U): the chance that a random target-1 item scores above a random target-0 item,
    ties counting half; None when the targets hold one kind only. The same number as comparing every pair, in O(n log n)."""
    positives = sum(1 for t in targets if t == 1)
    negatives = len(targets) - positives
    if not positives or not negatives:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks, i = [0.0] * len(scores), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1                 # tied items share the average rank
        i = j + 1
    return (sum(r for r, t in zip(ranks, targets, strict=True) if t == 1) - positives * (positives + 1) / 2) / (positives * negatives)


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


def jaccard_tokens(a, b):
    """|A and B| / |A or B| of the two texts' sets of tokens, split on white space and in lower case; 1.0 for two empty texts."""
    first, second = set(a.lower().split()), set(b.lower().split())
    return len(first & second) / len(first | second) if first | second else 1.0


def jaro_winkler(a, b, scale=0.1, longest_prefix=4):
    """Jaro-Winkler similarity of two strings, character by character: the Jaro similarity (matching characters within half the longer
    length, and their transpositions), raised for a shared beginning of up to 4 characters by `scale` (Winkler 1990)."""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    window = max(0, max(len(a), len(b)) // 2 - 1)
    used_a, used_b = [False] * len(a), [False] * len(b)
    matches = 0
    for i, ch in enumerate(a):
        for j in range(max(0, i - window), min(len(b), i + window + 1)):
            if not used_b[j] and b[j] == ch:
                used_a[i] = used_b[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    a_matched = [ch for ch, used in zip(a, used_a, strict=True) if used]
    b_matched = [ch for ch, used in zip(b, used_b, strict=True) if used]
    transpositions = sum(x != y for x, y in zip(a_matched, b_matched, strict=True)) / 2
    jaro = (matches / len(a) + matches / len(b) + (matches - transpositions) / matches) / 3
    prefix = 0
    for x, y in zip(a[:longest_prefix], b[:longest_prefix]):
        if x != y:
            break
        prefix += 1
    return jaro + prefix * scale * (1 - jaro)


def cosine(u, v):
    """The cosine of the angle between two vectors (1 = same direction); 0.0 when one of them is all zeros."""
    dot = sum(x * y for x, y in zip(u, v, strict=True))
    norms = math.sqrt(sum(x * x for x in u)) * math.sqrt(sum(y * y for y in v))
    return dot / norms if norms else 0.0


def ranking_figures(relevant, ks=(1, 3, 5)):
    """The ranking measures of one list of 0/1 relevance, best first: hit@k (any relevant item in the first k), the reciprocal rank of
    the first relevant item (0 when none), the average precision over the relevant items of the list (0 when none) and the NDCG of the
    whole list with gains 0/1 (its DCG over the DCG of the same items sorted relevant first; 0 when none)."""
    found = [i for i, r in enumerate(relevant) if r]
    dcg = sum(1 / math.log2(i + 2) for i in found)
    ideal = sum(1 / math.log2(i + 2) for i in range(len(found)))
    return {**{f"hit@{k}": float(any(relevant[:k])) for k in ks},
            "reciprocal_rank": 1 / (found[0] + 1) if found else 0.0,
            "average_precision": sum((n + 1) / (i + 1) for n, i in enumerate(found)) / len(found) if found else 0.0,
            "ndcg": dcg / ideal if found else 0.0}

