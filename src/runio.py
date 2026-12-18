"""Shared helpers: load splits and write per-item predictions plus metrics for one run."""
import json

import numpy as np

from score import score_predictions
from stats import bootstrap_ci, bootstrap_macro_f1_ci


def labels():
    return json.load(open("results/data_stats.json"))["labels"]


def load_split(name):
    return [json.loads(l) for l in open(f"data/{name}.jsonl")]


def save_run(run, split, items, outputs, extra=None, out_dir="results"):
    """Score outputs against gold, write preds_<run>.jsonl and metrics_<run>.json."""
    labs = labels()
    gold = [it["label"] for it in items]
    s = score_predictions(gold, outputs, labs)
    idx = {l: i for i, l in enumerate(labs)}
    y = np.array([idx[g] for g in gold])
    ps = np.array([idx[p] if p is not None else len(labs) for p in s["strict_pred"]])
    correct = (ps == y).astype(int)
    lenient_correct = np.array([p == g for p, g in zip(s["lenient_pred"], gold)], dtype=int)
    with open(f"{out_dir}/preds_{run}.jsonl", "w") as f:
        for it, o, sp, lp, c in zip(items, outputs, s["strict_pred"], s["lenient_pred"], correct):
            f.write(json.dumps({"id": it["id"], "text": it["text"], "gold": it["label"], "output": o,
                                "strict_pred": sp, "lenient_pred": lp, "correct": int(c)}) + "\n")
    metrics = {
        "run": run,
        "split": split,
        "n": s["n"],
        "strict_accuracy": s["strict_accuracy"],
        "strict_accuracy_ci95": bootstrap_ci(correct),
        "lenient_accuracy": s["lenient_accuracy"],
        "lenient_accuracy_ci95": bootstrap_ci(lenient_correct),
        "macro_f1": s["macro_f1"],
        "macro_f1_ci95": bootstrap_macro_f1_ci(y, ps, len(labs)),
        "lenient_macro_f1": s["lenient_macro_f1"],
        "invalid_rate": s["invalid_rate"],
        "bootstrap": {"n_resamples": 10000, "seed": 0, "method": "percentile"},
        **(extra or {}),
    }
    json.dump(metrics, open(f"{out_dir}/metrics_{run}.json", "w"), indent=2)
    return metrics
