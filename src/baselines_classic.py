"""Majority-class and TF-IDF + logistic regression baselines.

TF-IDF: word 1-2 grams and character 2-5 grams (char_wb), sublinear tf, concatenated.
C is chosen by strict accuracy on the validation split; the final model is trained on
train_full only (the same data the main LoRA run sees) and evaluated once on test.
"""
import json
import time
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

from runio import load_split, save_run

SEED = 0
C_GRID = [0.3, 1, 3, 10, 30, 100]


def tfidf_model(C):
    feats = make_union(
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2),
    )
    return make_pipeline(feats, LogisticRegression(C=C, max_iter=3000, random_state=SEED))


def main():
    train, valid, test = load_split("train_full"), load_split("valid"), load_split("test")
    Xtr, ytr = [r["text"] for r in train], [r["label"] for r in train]

    majority = Counter(ytr).most_common(1)[0][0]
    save_run("majority", "test", test, [majority] * len(test),
             {"method": "majority class from train_full", "majority_label": majority})

    grid = {}
    for C in C_GRID:
        m = tfidf_model(C).fit(Xtr, ytr)
        grid[C] = float(np.mean(m.predict([r["text"] for r in valid]) == np.array([r["label"] for r in valid])))
        print(f"C={C}: valid acc {grid[C]:.4f}", flush=True)
    best_C = max(C_GRID, key=lambda c: (grid[c], -c))
    t0 = time.time()
    model = tfidf_model(best_C).fit(Xtr, ytr)
    fit_s = time.time() - t0
    for run, split in [("tfidf", "test"), ("tfidf_valid500", "valid_500")]:
        items = test if split == "test" else load_split(split)
        t0 = time.time()
        preds = list(model.predict([r["text"] for r in items]))
        secs = time.time() - t0
        m = save_run(run, split, items, preds, {
            "method": "TF-IDF word(1,2)+char_wb(2,5) + LogisticRegression",
            "C_grid_valid_accuracy": {str(k): v for k, v in grid.items()},
            "best_C": best_C, "selected_on": "valid (1,001 items)", "train_split": "train_full",
            "fit_seconds": fit_s, "eval_seconds": secs, "seconds_per_item": secs / len(items)})
        print(run, json.dumps({k: m[k] for k in ["n", "strict_accuracy", "strict_accuracy_ci95", "macro_f1"]}))

    # Same method on the nested training subsets used in the LoRA data-size ablation.
    # C is re-tuned on valid for each subset size.
    for sub in ["train_100", "train_1000"]:
        rows = load_split(sub)
        X, y = [r["text"] for r in rows], [r["label"] for r in rows]
        g = {}
        for C in C_GRID:
            mdl = tfidf_model(C).fit(X, y)
            g[C] = float(np.mean(mdl.predict([r["text"] for r in valid]) == np.array([r["label"] for r in valid])))
        bc = max(C_GRID, key=lambda c: (g[c], -c))
        mdl = tfidf_model(bc).fit(X, y)
        run = "tfidf_n" + sub.split("_")[1]
        m = save_run(run, "test", test, list(mdl.predict([r["text"] for r in test])), {
            "method": "TF-IDF word(1,2)+char_wb(2,5) + LogisticRegression",
            "C_grid_valid_accuracy": {str(k): v for k, v in g.items()},
            "best_C": bc, "selected_on": "valid (1,001 items)", "train_split": sub})
        print(run, "C", bc, json.dumps({k: m[k] for k in ["n", "strict_accuracy", "strict_accuracy_ci95"]}))


if __name__ == "__main__":
    main()
