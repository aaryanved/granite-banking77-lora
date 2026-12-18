"""Build all splits for the project from Banking77 (seed 0).

Outputs
  data/{train_full,train_1000,train_100,valid,valid_500,test,test_1000}.jsonl
      each line: {"id", "text", "label", "messages"} (messages = fine-tuning chat format)
  data/mlx/<run>/{train,valid}.jsonl   directories that mlx_lm.lora reads
  data/fewshot_examples.json           fixed few-shot examples (from train_full)
  results/data_stats.json              split sizes, per-label counts, overlap checks

Splits
  valid      : stratified 10% of the official train split
  train_full : the remaining 90%
  train_1000 : stratified subset of train_full
  train_100  : one row per label from train_1000 plus 23 random rows (nested)
  valid_500  : stratified subset of valid, used for checkpoint selection
  test       : the official test split, untouched
  test_1000  : stratified subset of test (only used if full-test LLM eval is too slow)
"""
import json
import os
import random
import re
from collections import Counter

from datasets import load_dataset
from sklearn.model_selection import train_test_split

from prompts import finetune_messages

SEED = 0
DATA = "data"


def load_banking77():
    try:
        ds, source = load_dataset("PolyAI/banking77"), "PolyAI/banking77"
    except Exception:
        ds, source = load_dataset("legacy-datasets/banking77"), "legacy-datasets/banking77"
    names = ds["train"].features["label"].names
    assert len(names) == 77, len(names)
    assert len(ds["train"]) == 10003 and len(ds["test"]) == 3080
    train = [{"id": f"train-{i}", "text": r["text"], "label": names[r["label"]]} for i, r in enumerate(ds["train"])]
    test = [{"id": f"test-{i}", "text": r["text"], "label": names[r["label"]]} for i, r in enumerate(ds["test"])]
    return train, test, names, source


def strat_subset(rows, n, seed=SEED):
    """Stratified subset of exactly n rows (n >= number of classes)."""
    if n >= len(rows):
        return list(rows)
    keep, _ = train_test_split(rows, train_size=n, stratify=[r["label"] for r in rows], random_state=seed)
    return keep


def subset_all_labels(rows, n, seed=SEED):
    """One row per label, then the rest drawn uniformly at random, n rows in total.

    Plain stratified sampling at n=100 with 77 labels leaves some labels out
    (75 of 77 at seed 0), so this guarantees every label appears at least once.
    """
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: r["id"])
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    first = [rng.choice(by_label[l]) for l in sorted(by_label)]
    taken = {r["id"] for r in first}
    rest = [r for r in rows if r["id"] not in taken]
    return first + rng.sample(rest, n - len(first))


def norm_text(t):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", t.lower())).strip()


def ngrams(t, n=13):
    w = norm_text(t).split()
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def overlap_stats(train_rows, test_rows):
    train_norm = {norm_text(r["text"]) for r in train_rows}
    exact = [r for r in test_rows if norm_text(r["text"]) in train_norm]
    train_grams = set()
    for r in train_rows:
        train_grams |= ngrams(r["text"])
    gram = [r for r in test_rows if ngrams(r["text"]) & train_grams]
    n_long = sum(1 for r in test_rows if len(norm_text(r["text"]).split()) >= 13)
    return {
        "test_items": len(test_rows),
        "exact_duplicates_after_normalisation": len(exact),
        "exact_duplicate_label_agreement": sum(
            1 for r in exact if any(norm_text(t["text"]) == norm_text(r["text"]) and t["label"] == r["label"] for t in train_rows)
        ),
        "test_items_with_13gram_overlap": len(gram),
        "test_items_with_at_least_13_words": n_long,
        "exact_duplicate_examples": [r["text"] for r in exact[:10]],
    }


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({**r, "messages": finetune_messages(r["text"], r["label"])}) + "\n")


def link_run(run, train_file):
    d = f"{DATA}/mlx/{run}"
    os.makedirs(d, exist_ok=True)
    for name, target in [("train.jsonl", train_file), ("valid.jsonl", "valid.jsonl")]:
        p = f"{d}/{name}"
        if os.path.lexists(p):
            os.remove(p)
        os.symlink(f"../../{target}", p)


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs("results", exist_ok=True)
    train_all, test, names, source = load_banking77()

    train_full, valid = train_test_split(
        train_all, test_size=0.1, stratify=[r["label"] for r in train_all], random_state=SEED
    )
    train_1000 = strat_subset(train_full, 1000)
    train_100 = subset_all_labels(train_1000, 100)
    valid_500 = strat_subset(valid, 500)
    test_1000 = strat_subset(test, 1000)

    ids = lambda rows: {r["id"] for r in rows}
    assert ids(train_100) <= ids(train_1000) <= ids(train_full)
    assert not ids(valid) & ids(train_full)
    assert ids(valid_500) <= ids(valid) and ids(test_1000) <= ids(test)
    for rows in [train_full, train_1000, train_100, valid, valid_500, test, test_1000]:
        assert len({r["label"] for r in rows}) == 77

    splits = {"train_full": train_full, "train_1000": train_1000, "train_100": train_100,
              "valid": valid, "valid_500": valid_500, "test": test, "test_1000": test_1000}
    for name, rows in splits.items():
        write_jsonl(f"{DATA}/{name}.jsonl", rows)
    for run, f in [("full", "train_full.jsonl"), ("n1000", "train_1000.jsonl"), ("n100", "train_100.jsonl")]:
        link_run(run, f)

    # Few-shot examples: one per label, drawn at random (seed 0) from train_full.
    rng = random.Random(SEED)
    by_label = {}
    for r in train_full:
        by_label.setdefault(r["label"], []).append(r)
    fewshot = [rng.choice(sorted(by_label[l], key=lambda r: r["id"])) for l in names]
    rng.shuffle(fewshot)
    json.dump([{"id": r["id"], "text": r["text"], "label": r["label"]} for r in fewshot],
              open(f"{DATA}/fewshot_examples.json", "w"), indent=1)

    stats = {
        "source": source,
        "seed": SEED,
        "labels": names,
        "sizes": {k: len(v) for k, v in splits.items()},
        "per_label_counts": {k: dict(sorted(Counter(r["label"] for r in v).items())) for k, v in splits.items()},
        "overlap_train_all_vs_test": overlap_stats(train_all, test),
        "overlap_train_full_vs_valid": overlap_stats(train_full, valid),
        "fewshot_example_ids": [r["id"] for r in fewshot],
    }
    json.dump(stats, open("results/data_stats.json", "w"), indent=1)
    print(json.dumps({"source": source, "sizes": stats["sizes"],
                      "overlap_train_all_vs_test": stats["overlap_train_all_vs_test"],
                      "overlap_train_full_vs_valid": {k: v for k, v in stats["overlap_train_full_vs_valid"].items() if k != "exact_duplicate_examples"}}, indent=1))
    for k in ["train_100", "train_1000", "test"]:
        c = stats["per_label_counts"][k]
        print(k, "per-label min/max:", min(c.values()), max(c.values()))


if __name__ == "__main__":
    main()
