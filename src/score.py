"""Scoring: normalisation, strict and lenient label matching, metrics for one run.

strict   : the whole normalised output must equal a normalised label. Headline metric.
lenient  : outputs that are not a label are mapped to the most similar label
           (difflib ratio on normalised strings; ties go to the alphabetically first label).
invalid  : the output is not a label under the strict rule.
macro-F1 : computed on strict predictions over the 77 labels; invalid outputs count
           as a miss for the gold class and as a false positive for no class.
"""
import difflib
import re

import numpy as np

from stats import macro_f1


def normalise(s):
    s = s.lower().strip()
    s = re.sub(r"[\s\-]+", "_", s)
    s = re.sub(r"[^a-z0-9_]", "", s)
    s = re.sub(r"_+", "_", s)
    return s.strip("_")


class LabelMatcher:
    def __init__(self, labels):
        self.labels = list(labels)
        self.by_norm = {normalise(l): l for l in self.labels}
        assert len(self.by_norm) == len(self.labels), "normalised labels collide"
        self._norm_sorted = sorted(self.by_norm)

    def strict(self, output):
        return self.by_norm.get(normalise(output))

    def lenient(self, output):
        hit = self.strict(output)
        if hit is not None:
            return hit
        n = normalise(output)
        best = max(self._norm_sorted, key=lambda l: (difflib.SequenceMatcher(None, n, l).ratio(), -self._norm_sorted.index(l)))
        return self.by_norm[best]


def score_predictions(gold, outputs, labels):
    """Return metrics plus per-item strict/lenient predictions for one run."""
    m = LabelMatcher(labels)
    idx = {l: i for i, l in enumerate(labels)}
    invalid = len(labels)
    strict = [m.strict(o) for o in outputs]
    lenient = [m.lenient(o) for o in outputs]
    y = np.array([idx[g] for g in gold])
    ps = np.array([idx[p] if p is not None else invalid for p in strict])
    pl = np.array([idx[p] for p in lenient])
    return {
        "n": len(gold),
        "strict_accuracy": float(np.mean(ps == y)),
        "lenient_accuracy": float(np.mean(pl == y)),
        "invalid_rate": float(np.mean(ps == invalid)),
        "macro_f1": macro_f1(y, ps, len(labels)),
        "lenient_macro_f1": macro_f1(y, pl, len(labels)),
        "strict_pred": strict,
        "lenient_pred": lenient,
    }
