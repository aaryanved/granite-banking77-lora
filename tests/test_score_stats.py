import json
import os
import sys

import numpy as np
import pytest
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from score import LabelMatcher, normalise, score_predictions  # noqa: E402
from stats import bootstrap_ci, macro_f1, mcnemar_exact, paired_diff_ci  # noqa: E402

LABELS = json.load(open(os.path.join(os.path.dirname(__file__), "..", "results", "data_stats.json")))["labels"]


# ---------- normalisation ----------

@pytest.mark.parametrize("raw,expected", [
    ("card_arrival", "card_arrival"),
    ("  Card_Arrival \n", "card_arrival"),
    ("card arrival", "card_arrival"),
    ("card-arrival.", "card_arrival"),
    ("`card_arrival`", "card_arrival"),
    ("Refund_not_showing_up", "refund_not_showing_up"),
    ("reverted_card_payment?", "reverted_card_payment"),
    ("card  arrival", "card_arrival"),
    ("", ""),
])
def test_normalise(raw, expected):
    assert normalise(raw) == expected


def test_normalised_labels_are_unique():
    assert len({normalise(l) for l in LABELS}) == 77


# ---------- label matching ----------

def test_strict_exact_and_case():
    m = LabelMatcher(LABELS)
    assert m.strict("card_arrival") == "card_arrival"
    assert m.strict("Card Arrival") == "card_arrival"
    assert m.strict("refund_not_showing_up") == "Refund_not_showing_up"
    assert m.strict("reverted_card_payment") == "reverted_card_payment?"


def test_strict_rejects_near_duplicates_and_extra_text():
    m = LabelMatcher(LABELS)
    assert m.strict("card_arrivals") is None
    assert m.strict("card_delivery") is None
    assert m.strict("Label: card_arrival") is None
    assert m.strict("card_arrival because the card has not come") is None


def test_near_duplicate_labels_stay_distinct():
    m = LabelMatcher(LABELS)
    assert m.strict("card_arrival") == "card_arrival"
    assert m.strict("card_delivery_estimate") == "card_delivery_estimate"
    assert m.lenient("card_delivery_estimat") == "card_delivery_estimate"
    assert m.lenient("card_arival") == "card_arrival"
    assert m.lenient("top_up_limit") == "top_up_limits"
    assert m.lenient("pending_top_ups") == "pending_top_up"


def test_lenient_equals_strict_when_strict_matches():
    m = LabelMatcher(LABELS)
    for l in LABELS:
        assert m.lenient(l) == m.strict(l) == l


def test_score_predictions_counts():
    gold = ["card_arrival", "card_arrival", "age_limit", "age_limit"]
    out = ["card_arrival", "card_arival", "Age limit", "nonsense words here"]
    s = score_predictions(gold, out, LABELS)
    assert s["n"] == 4
    assert s["strict_accuracy"] == 0.5
    assert s["invalid_rate"] == 0.5
    assert s["lenient_accuracy"] >= 0.75


# ---------- statistics ----------

def test_bootstrap_all_correct_is_degenerate():
    lo, hi = bootstrap_ci(np.ones(200), n_resamples=1000, seed=0)
    assert lo == hi == 1.0


def test_bootstrap_matches_normal_approximation():
    x = np.array([1] * 500 + [0] * 500)
    lo, hi = bootstrap_ci(x, n_resamples=10000, seed=0)
    half = 1.96 * np.sqrt(0.25 / 1000)
    assert abs(lo - (0.5 - half)) < 0.004
    assert abs(hi - (0.5 + half)) < 0.004


def test_bootstrap_is_seeded():
    x = np.random.default_rng(1).integers(0, 2, 300)
    assert bootstrap_ci(x, seed=0) == bootstrap_ci(x, seed=0)


def test_macro_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    k = 10
    y = rng.integers(0, k, 500)
    p = np.where(rng.random(500) < 0.6, y, rng.integers(0, k + 1, 500))  # k = invalid
    ours = macro_f1(y, p, k)
    ref = f1_score(y, p, labels=list(range(k)), average="macro", zero_division=0)
    assert abs(ours - ref) < 1e-12


def test_mcnemar_hand_computed():
    # b = 1 (A right, B wrong), c = 6 (A wrong, B right), 13 concordant.
    # Exact two-sided p = 2 * P(X <= 1 | n=7, 0.5) = 2 * (1 + 7) / 128 = 0.125
    a = np.array([1] * 1 + [0] * 6 + [1] * 10 + [0] * 3)
    b = np.array([0] * 1 + [1] * 6 + [1] * 10 + [0] * 3)
    r = mcnemar_exact(a, b)
    assert r["b"] == 1 and r["c"] == 6
    assert abs(r["p_value"] - 0.125) < 1e-12


def test_mcnemar_no_discordant_pairs():
    a = np.array([1, 0, 1])
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_mcnemar_symmetric_and_capped():
    a = np.array([1] * 5 + [0] * 5)
    b = np.array([0] * 5 + [1] * 5)
    assert mcnemar_exact(a, b)["p_value"] == 1.0


def test_paired_diff_ci_contains_zero_for_identical():
    a = np.random.default_rng(2).integers(0, 2, 400)
    lo, hi = paired_diff_ci(a, a)
    assert lo == hi == 0.0
