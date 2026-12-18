"""Statistics: bootstrap confidence intervals and the exact McNemar test.

All bootstraps resample test items with replacement (10,000 resamples, seed 0) and
report the 2.5th and 97.5th percentiles.
"""
import numpy as np
from scipy.stats import binom

N_RESAMPLES = 10_000
SEED = 0


def bootstrap_ci(correct, n_resamples=N_RESAMPLES, seed=SEED, alpha=0.05):
    """Percentile CI for the mean of a 0/1 vector (accuracy)."""
    x = np.asarray(correct, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_resamples, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def macro_f1(y_true, y_pred, n_classes):
    """Macro-F1 over classes 0..n_classes-1. Predictions equal to n_classes mean invalid.

    Matches sklearn f1_score(labels=range(n_classes), average="macro", zero_division=0).
    """
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    k = n_classes
    tp = np.bincount(y[p == y], minlength=k + 1)[:k]
    pred_count = np.bincount(p, minlength=k + 1)[:k]
    gold_count = np.bincount(y, minlength=k + 1)[:k]
    denom = pred_count + gold_count
    f1 = np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0)
    return float(f1.mean())


def bootstrap_macro_f1_ci(y_true, y_pred, n_classes, n_resamples=N_RESAMPLES, seed=SEED, alpha=0.05):
    y = np.asarray(y_true)
    p = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, len(y), len(y))
        vals[i] = macro_f1(y[idx], p[idx], n_classes)
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_diff_ci(correct_a, correct_b, n_resamples=N_RESAMPLES, seed=SEED, alpha=0.05):
    """CI for accuracy(A) - accuracy(B) on the same items (paired bootstrap)."""
    d = np.asarray(correct_a, dtype=float) - np.asarray(correct_b, dtype=float)
    return bootstrap_ci(d, n_resamples, seed, alpha)


def mcnemar_exact(correct_a, correct_b):
    """Exact two-sided McNemar test on paired 0/1 correctness vectors.

    b = items A got right and B got wrong, c = the reverse.
    Under H0 the discordant pairs split 50/50, so p = 2 * P(X <= min(b, c)), X ~ Bin(b + c, 0.5).
    """
    a = np.asarray(correct_a, dtype=bool)
    bb = np.asarray(correct_b, dtype=bool)
    assert a.shape == bb.shape
    b = int(np.sum(a & ~bb))
    c = int(np.sum(~a & bb))
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * binom.cdf(min(b, c), n, 0.5)))
    return {"b": b, "c": c, "n_discordant": n, "p_value": p}
