"""Ranking metrics and paired significance tests."""
import numpy as np
from scipy.stats import binomtest

MISS = 10 ** 9


def rank_in_list(ranking, target):
    """Zero-based position of the target, or MISS if it is absent."""
    for i, p in enumerate(ranking):
        if int(p) == int(target):
            return i
    return MISS


def summary(ranks, ks=(1, 5, 10)):
    r = np.asarray(ranks)
    out = {f"Acc@{k}": float((r < k).mean()) for k in ks}
    out["MRR@10"] = float(np.where(r < 10, 1.0 / (r + 1), 0.0).mean())
    return out


def paired_bootstrap(hits_a, hits_b, n_resamples=2000, seed=0):
    """Mean difference b - a with a 95% percentile interval."""
    a, b = np.asarray(hits_a, float), np.asarray(hits_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_resamples, len(a)))
    diffs = (b[idx] - a[idx]).mean(1)
    return float((b - a).mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def mcnemar(hits_a, hits_b):
    """Exact McNemar test on paired binary outcomes."""
    a, b = np.asarray(hits_a, bool), np.asarray(hits_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    if only_a + only_b == 0:
        return 1.0
    return float(binomtest(only_b, only_a + only_b, 0.5).pvalue)
