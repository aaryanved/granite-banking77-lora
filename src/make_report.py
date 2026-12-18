"""Build every table and figure in the README from files in results/ only.

Writes
  results/report_tables.md     all tables, each wrapped in <!-- table:NAME --> markers
  results/report_numbers.json  every other number the README prose may quote
  figures/accuracy_by_method.png
  figures/accuracy_vs_train_size.png
  figures/training_curves.png

Runs that did not happen are shown as "not run" rather than skipped silently.
"""
import json
import os
import random
from collections import Counter

import numpy as np

from runio import load_split
from stats import mcnemar_exact, paired_diff_ci

R = "results"
FIG = "figures"
MAIN = "lora_full_r8"  # headline run, fixed before any LoRA result was seen

BLUE, ORANGE, AQUA, GRAY, DARK, MID = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"

NAMES = {
    "majority": "Majority class",
    "tfidf": "TF-IDF + logistic regression",
    "zeroshot": "Granite zero-shot",
    "fewshot": "Granite few-shot (77 examples)",
    "lora_full_r8": "Granite + LoRA (rank 8, full train)",
}


# ---------------------------------------------------------------- loading

def metrics(run):
    p = f"{R}/metrics_{run}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def preds(run):
    return {d["id"]: d for d in map(json.loads, open(f"{R}/preds_{run}.jsonl"))}


def load_json(name):
    p = f"{R}/{name}"
    return json.load(open(p)) if os.path.exists(p) else None


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def ci(m, key="strict_accuracy"):
    lo, hi = m[key + "_ci95"]
    return f"{pct(m[key])} [{pct(lo)}, {pct(hi)}]"


def pval(p):
    if p == 0:
        return "<1e-300"
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def secs(s):
    if s >= 60:
        return f"{s / 60:.1f} min"
    return f"{s:.1f} s" if s < 10 else f"{s:.0f} s"


def ms(s_per_item):
    v = 1000 * s_per_item
    return f"{v:.1f}" if v >= 1 else f"{v:.3f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


# ---------------------------------------------------------------- tables

def main_table():
    rows = []
    for run, name in NAMES.items():
        m = metrics(run)
        if m is None:
            rows.append([name, "not run", "", "", "", ""])
            continue
        rows.append([name, ci(m), ci(m, "macro_f1"), pct(m["lenient_accuracy"]), pct(m["invalid_rate"]), f"{m['n']:,}"])
    return md_table(["Method", "Strict accuracy % [95% CI]", "Macro-F1 % [95% CI]", "Lenient accuracy %", "Invalid output %", "Test items"], rows)


MCNEMAR_PAIRS = [
    ("lora_full_r8", "fewshot"),
    ("lora_full_r8", "tfidf"),
    ("lora_full_r8", "zeroshot"),
    ("fewshot", "zeroshot"),
    ("tfidf", "fewshot"),
    ("lora_n1000_r8", "tfidf_n1000"),
    ("lora_n100_r8", "tfidf_n100"),
    ("lora_n100_r8", "fewshot"),
    ("lora_full_r16_1000it", "lora_full_r8_1000it"),
    ("lora_full_r4_1000it", "lora_full_r8_1000it"),
    ("lora_n100_r8_s1", "lora_n100_r8"),
    ("lora_n1000_r8_s1", "lora_n1000_r8"),
]


def mcnemar_rows():
    out = []
    for a, b in MCNEMAR_PAIRS:
        if metrics(a) is None or metrics(b) is None:
            continue
        pa, pb = preds(a), preds(b)
        assert pa.keys() == pb.keys(), f"{a} and {b} were scored on different items"
        ids = sorted(pa)
        ca = np.array([pa[i]["correct"] for i in ids])
        cb = np.array([pb[i]["correct"] for i in ids])
        t = mcnemar_exact(ca, cb)
        lo, hi = paired_diff_ci(ca, cb)
        out.append({"run_a": a, "run_b": b, "acc_a": ca.mean(), "acc_b": cb.mean(), "diff": ca.mean() - cb.mean(),
                    "diff_ci": (lo, hi), **t, "n": len(ids)})
    return out


def short(run):
    return {"lora_full_r8": "LoRA r8 (full)", "fewshot": "Few-shot", "zeroshot": "Zero-shot", "tfidf": "TF-IDF",
            "lora_n1000_r8": "LoRA r8 (1,000 ex.)", "tfidf_n1000": "TF-IDF (1,000 ex.)",
            "lora_n100_r8": "LoRA r8 (100 ex.)", "tfidf_n100": "TF-IDF (100 ex.)",
            "lora_full_r4_1000it": "LoRA r4 (full, 1,000 it.)", "lora_full_r8_1000it": "LoRA r8 (full, 1,000 it.)",
            "lora_full_r16_1000it": "LoRA r16 (full, 1,000 it.)",
            "lora_n100_r8_s1": "LoRA r8 (100 ex., seed 1)", "lora_n1000_r8_s1": "LoRA r8 (1,000 ex., seed 1)"}.get(run, run)


def mcnemar_table():
    rows = [[short(r["run_a"]), short(r["run_b"]), pct(r["acc_a"]), pct(r["acc_b"]),
             f"{pct(r['diff'])} [{pct(r['diff_ci'][0])}, {pct(r['diff_ci'][1])}]",
             r["b"], r["c"], pval(r["p_value"])] for r in mcnemar_rows()]
    return md_table(["A", "B", "A acc %", "B acc %", "A minus B, points [95% CI]", "A right, B wrong", "A wrong, B right", "Exact McNemar p"], rows)


def selection(run_key):
    return load_json(f"ckpt_select_{run_key}.json")


def train_log(run_key):
    return load_json(f"train_log_{run_key}.json")


SIZE_RUNS = [(100, "n100_r8", "lora_n100_r8", "tfidf_n100", "lora_n100_r8_s1"),
             (1000, "n1000_r8", "lora_n1000_r8", "tfidf_n1000", "lora_n1000_r8_s1"),
             (None, "full_r8", "lora_full_r8", "tfidf", None)]


def n_train(n):
    return n if n else load_json("data_stats.json")["sizes"]["train_full"]


def size_table():
    rows = []
    for n, key, run, tf, s1 in SIZE_RUNS:
        m, sel, log, mt = metrics(run), selection(key), train_log(key), metrics(tf)
        if m is None:
            rows.append([f"{n_train(n):,}", "not run", "", "", ci(mt) if mt else "", ""])
            continue
        total = int(log["config"]["iters"])
        seed1 = metrics(s1) if s1 else None
        rows.append([f"{n_train(n):,}", f"{sel['selected_iteration']:,} / {total:,}", pct(sel["selected_valid_strict_accuracy"]),
                     ci(m), ci(mt) if mt else "", ci(seed1) if seed1 else ("not run" if s1 else "n/a")])
    return md_table(["Training examples", "Selected / total iterations", "Valid-500 strict %", "LoRA test strict % [95% CI]",
                     "TF-IDF test strict % [95% CI]", "LoRA seed 1 test strict % [95% CI]"], rows)


RANK_RUNS = [(4, "full_r4", "lora_full_r4_1000it"), (8, "full_r8_le1000", "lora_full_r8_1000it"), (16, "full_r16", "lora_full_r16_1000it")]


def rank_table():
    rows = []
    adapters = load_json("adapter_stats.json") or {}
    for r, key, run in RANK_RUNS:
        m, sel = metrics(run), selection(key)
        if m is None:
            rows.append([r, "not run", "", "", "", ""])
            continue
        params = adapters.get(f"rank{r}", {}).get("trainable_params")
        rows.append([r, f"{params:,}" if params else "", f"{sel['selected_iteration']:,}", pct(sel["selected_valid_strict_accuracy"]),
                     ci(m), ci(m, "macro_f1")])
    return md_table(["LoRA rank", "Trainable parameters", "Selected iteration (of 1,000)", "Valid-500 strict %",
                     "Test strict % [95% CI]", "Test macro-F1 % [95% CI]"], rows)


TRAIN_KEYS = ["full_r8", "n1000_r8", "n100_r8", "full_r4", "full_r16", "n1000_r8_s1", "n100_r8_s1"]


def runtime_table():
    rows = []
    for run in ["tfidf", "zeroshot", "fewshot", "lora_full_r8"]:
        m = metrics(run)
        if m is None:
            continue
        train = ""
        if run == "tfidf":
            train = secs(m["fit_seconds"])
        if run == "lora_full_r8":
            train = secs(train_log("full_r8")["elapsed_seconds"])
        mem = f"{m['peak_memory_gb']:.2f}" if "peak_memory_gb" in m else ""
        rows.append([short(run) if run != "lora_full_r8" else "LoRA r8 (full)", train, ms(m["seconds_per_item"]),
                     secs(m["eval_seconds"]), mem])
    return md_table(["Method", "Training wall clock", "Test ms per item", "Test eval wall clock", "Eval peak memory GB"], rows)


def compute_table():
    rows = []
    for key in TRAIN_KEYS:
        log = train_log(key)
        if log is None:
            continue
        c = log["config"]
        sel = selection(key) or {}
        sel_s = sum(x["eval_seconds"] for x in sel.get("checkpoints", []))
        rows.append([key, c["data"].split("/")[-1],
                     c["lora_parameters"]["rank"], c["seed"], f"{int(c['iters']):,}", secs(log["elapsed_seconds"]),
                     f"{max(t['peak_memory'] for t in log['train']):.2f}", secs(sel_s) if sel_s else ""])
    return md_table(["Run", "Data", "Rank", "Seed", "Iterations", "Training wall clock", "Training peak memory GB",
                     "Checkpoint selection wall clock"], rows)


def confusions(run, k=10):
    p = preds(run).values()
    c = Counter((d["gold"], d["strict_pred"]) for d in p if not d["correct"] and d["strict_pred"] is not None)
    return c.most_common(k)


def confusion_table(run):
    rows = [[g, pr, n] for (g, pr), n in confusions(run)]
    return md_table(["Gold intent", "Predicted intent", "Count"], rows)


def error_examples(run, k=8, seed=0):
    errs = sorted([d for d in preds(run).values() if not d["correct"]], key=lambda d: d["id"])
    rng = random.Random(seed)
    pick = sorted(rng.sample(errs, min(k, len(errs))), key=lambda d: d["id"])
    rows = [[d["text"].replace("|", "/").replace("\n", " ").strip(), d["gold"], d["output"].replace("|", "/") or "(empty)"] for d in pick]
    return md_table(["Query (test set)", "Gold", "Model output"], rows)


def data_table():
    s = load_json("data_stats.json")
    z = s["sizes"]
    rows = [[k, f"{z[k]:,}"] for k in ["train_full", "valid", "valid_500", "train_1000", "train_100", "test"]]
    return md_table(["Split", "Items"], rows)


def overlap_table():
    o = load_json("data_stats.json")["overlap_train_all_vs_test"]
    rows = [["Test queries identical to a train query after normalisation", o["exact_duplicates_after_normalisation"]],
            ["... of which the train copy has the same label", o["exact_duplicate_label_agreement"]],
            ["Test queries sharing a 13-word sequence with a train query", o["test_items_with_13gram_overlap"]],
            ["Test queries with at least 13 words", o["test_items_with_at_least_13_words"]]]
    return md_table(["Check (official train vs test, 3,080 test queries)", "Count"], rows)


def build_tables():
    t = {"main": main_table(), "mcnemar": mcnemar_table(), "size": size_table(), "rank": rank_table(),
         "runtime": runtime_table(), "compute": compute_table(), "data": data_table(), "overlap": overlap_table()}
    if metrics("fewshot"):
        t["confused_fewshot"] = confusion_table("fewshot")
    if metrics(MAIN):
        t["confused_lora"] = confusion_table(MAIN)
        t["errors_lora"] = error_examples(MAIN)
    return t


# ---------------------------------------------------------------- numbers for prose

def build_numbers():
    n = {}
    for run in ["majority", "tfidf", "zeroshot", "fewshot", "lora_full_r8", "lora_n100_r8", "lora_n1000_r8", "tfidf_n100",
                "tfidf_n1000", "lora_full_r8_1000it", "lora_full_r4_1000it", "lora_full_r16_1000it", "lora_n100_r8_s1", "lora_n1000_r8_s1",
                "zeroshot_valid500", "fewshot_valid500", "tfidf_valid500"]:
        m = metrics(run)
        if m:
            n[run] = {"strict": pct(m["strict_accuracy"]), "strict_ci": [pct(x) for x in m["strict_accuracy_ci95"]],
                      "lenient": pct(m["lenient_accuracy"]), "invalid": pct(m["invalid_rate"]), "macro_f1": pct(m["macro_f1"]),
                      "n": m["n"]}
            if "seconds_per_item" in m:
                n[run]["ms_per_item"] = f"{1000 * m['seconds_per_item']:.1f}"
    for r in mcnemar_rows():
        n[f"mcnemar_{r['run_a']}_vs_{r['run_b']}"] = {"diff": pct(r["diff"]), "diff_ci": [pct(x) for x in r["diff_ci"]],
                                              "b": r["b"], "c": r["c"], "p": pval(r["p_value"])}
    env = load_json("env.json")
    n["env"] = {"python": env["python"], "macos": env["macos"], "memory_gb": f"{env['memory_gb']:.0f}", **env["packages"],
                "model_commit": env["model_commit"], "layers": env["model_config"]["num_hidden_layers"]}
    sp = load_json("speed_bf16.json")
    n["speed"] = {"prompt_tps": f"{sp['mean_prompt_tps']:.0f}", "gen_tps": f"{sp['mean_generation_tps']:.1f}",
                  "peak_gb": f"{sp['peak_memory_gb']:.2f}", "params": f"{sp['n_params']:,}",
                  "params_b": f"{sp['n_params'] / 1e9:.2f}"}
    ds = load_json("data_stats.json")
    n["data"] = {k: f"{v:,}" for k, v in ds["sizes"].items()}
    n["data"]["labels"] = len(ds["labels"])
    n["data"]["official_train"] = f"{ds['sizes']['train_full'] + ds['sizes']['valid']:,}"
    n["data"]["n_fewshot"] = len(ds["fewshot_example_ids"])
    c = ds["per_label_counts"]["train_full"]
    n["data"]["train_full_per_label_mean"] = f"{ds['sizes']['train_full'] / len(ds['labels']):.0f}"
    n["data"]["train_full_per_label_min_max"] = [min(c.values()), max(c.values())]
    t = ds["per_label_counts"]["test"]
    if min(t.values()) == max(t.values()):
        n["data"]["test_per_label"] = min(t.values())
    n["data"]["train_100_extra_after_one_per_label"] = ds["sizes"]["train_100"] - len(ds["labels"])
    tr100 = {r["id"] for r in load_split("train_100")}
    n["data"]["fewshot_examples_in_train_100"] = sum(i in tr100 for i in ds["fewshot_example_ids"])
    mc = load_json("train_log_full_r8.json")["config"]
    n["data"]["main_run_passes_over_train_full"] = f"{mc['iters'] * mc['batch_size'] / ds['sizes']['train_full']:.1f}"
    fs_, n100_ = metrics("fewshot"), metrics("lora_n100_r8")
    if fs_ and n100_:
        n["lenient_gap_fewshot_minus_lora_n100"] = pct(fs_["lenient_accuracy"] - n100_["lenient_accuracy"])
    bc = load_json("batching_check.json")
    n["batching_check"] = {k: {"agree": v["agreement"], "n": v["n"], "prompt_tokens": v["prompt_tokens"],
                               "prefix_tokens": v["shared_prefix_tokens"]} for k, v in bc.items()}
    tf = metrics("tfidf")
    n["tfidf_C"] = tf["best_C"]
    zs, fs, lo = metrics("zeroshot"), metrics("fewshot"), metrics(MAIN)
    if zs and fs and lo:
        n["prompt_tokens"] = {"zero_shot_mean": f"{zs['prompt_tokens_mean']:.1f}", "few_shot_mean": f"{fs['prompt_tokens_mean']:.1f}",
                              "finetune_mean": f"{lo['prompt_tokens_mean']:.1f}",
                              "zero_shot_prefix": zs["shared_prefix_tokens"], "few_shot_prefix": fs["shared_prefix_tokens"],
                              "label_list_ratio": f"{zs['prompt_tokens_mean'] / lo['prompt_tokens_mean']:.0f}"}
    log = train_log("full_r8")
    if log:
        c = log["config"]
        n["lora_config"] = {"rank": c["lora_parameters"]["rank"], "scale": c["lora_parameters"]["scale"],
                            "dropout": c["lora_parameters"]["dropout"], "lr": c["learning_rate"], "batch": c["batch_size"],
                            "layers": c["num_layers"], "iters": c["iters"], "save_every": c["save_every"],
                            "val_batches": c["val_batches"], "train_minutes": f"{log['elapsed_seconds'] / 60:.1f}",
                            "peak_gb": f"{max(t['peak_memory'] for t in log['train']):.2f}",
                            "first_val_loss": f"{log['val'][0]['val_loss']:.2f}", "last_val_loss": f"{log['val'][-1]['val_loss']:.2f}"}
        sel = selection("full_r8")
        if sel:
            n["lora_selection"] = {"iteration": sel["selected_iteration"], "valid": pct(sel["selected_valid_strict_accuracy"]),
                                   "n_checkpoints": len(sel["checkpoints"])}
    total = 0.0
    for key in TRAIN_KEYS:
        lg = train_log(key)
        if lg:
            total += lg["elapsed_seconds"]
        s = selection(key)
        if s:
            total += sum(x["eval_seconds"] for x in s["checkpoints"] if "reused_from" not in x)
    # full_r8_le1000 only reuses full_r8's checkpoint scores (no new evaluation), so it adds no GPU time.
    for f in os.listdir(R):
        if f.startswith("metrics_") and "eval_seconds" in (m := json.load(open(f"{R}/{f}"))) and "mode" in m:
            total += m["eval_seconds"]
    n["total_gpu_minutes_logged"] = f"{total / 60:.0f}"
    a = load_json("adapter_stats.json")
    if a:
        n["adapter"] = {k: {"params": f"{v['trainable_params']:,}", "mb": f"{v['file_mb']:.1f}"} for k, v in a.items()}
    return n


# ---------------------------------------------------------------- figures

def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#cccccc")
    ax.tick_params(colors=MID, labelsize=9)
    ax.grid(axis="x" if ax.get_ylabel() == "" else "y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def fig_methods(plt):
    order = ["majority", "zeroshot", "fewshot", "tfidf", "lora_full_r8"]
    colors = {"majority": GRAY, "zeroshot": GRAY, "fewshot": GRAY, "tfidf": ORANGE, "lora_full_r8": BLUE}
    runs = [r for r in order if metrics(r)]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=150)
    for i, r in enumerate(runs):
        m = metrics(r)
        a, (lo, hi) = 100 * m["strict_accuracy"], [100 * x for x in m["strict_accuracy_ci95"]]
        ax.barh(i, a, height=0.55, color=colors[r])
        ax.errorbar(a, i, xerr=[[a - lo], [hi - a]], fmt="none", ecolor=DARK, elinewidth=1.2, capsize=3)
        ax.text(hi + 1, i, f"{a:.1f}", va="center", fontsize=9, color=DARK)
    ax.set_yticks(range(len(runs)), [NAMES[r] for r in runs], fontsize=9, color=DARK)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Strict accuracy on the Banking77 test set (%), bars show 95% bootstrap CI", fontsize=9, color=MID)
    ax.set_title(f"Accuracy by method, {metrics(runs[0])['n']:,} test queries, 77 intents", fontsize=11, color=DARK, loc="left")
    style(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(f"{FIG}/accuracy_by_method.png")
    plt.close(fig)


def fig_size(plt):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    for label, runs, color, marker in [
        ("Granite + LoRA rank 8 (seed 0)", [(n, r) for n, _, r, _, _ in SIZE_RUNS], BLUE, "o"),
        ("TF-IDF + logistic regression", [(n, t) for n, _, _, t, _ in SIZE_RUNS], ORANGE, "s"),
    ]:
        pts = [(n_train(n), metrics(r)) for n, r in runs if metrics(r)]
        if not pts:
            continue
        x = [p[0] for p in pts]
        y = [100 * p[1]["strict_accuracy"] for p in pts]
        lo = [y[i] - 100 * p[1]["strict_accuracy_ci95"][0] for i, p in enumerate(pts)]
        hi = [100 * p[1]["strict_accuracy_ci95"][1] - y[i] for i, p in enumerate(pts)]
        ax.errorbar(x, y, yerr=[lo, hi], color=color, marker=marker, markersize=6, linewidth=2, capsize=3, label=label)
    s1 = [(n_train(n), metrics(r)) for n, _, _, _, r in SIZE_RUNS if r and metrics(r)]
    if s1:
        ax.plot([p[0] for p in s1], [100 * p[1]["strict_accuracy"] for p in s1], linestyle="none", marker="o",
                markerfacecolor="white", markeredgecolor=BLUE, markersize=7, markeredgewidth=1.5, label="Granite + LoRA rank 8 (seed 1)")
    for run, name in [("fewshot", "Granite few-shot"), ("zeroshot", "Granite zero-shot")]:
        m = metrics(run)
        if m:
            ax.axhline(100 * m["strict_accuracy"], color=GRAY, linestyle="--", linewidth=1)
            ax.text(1500, 100 * m["strict_accuracy"] + 1, f"{name} ({100 * m['strict_accuracy']:.1f})", fontsize=8, color=MID)
    ax.set_xscale("log")
    ax.set_xticks([100, 1000, n_train(None)], ["100", "1,000", f"{n_train(None):,}"])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Training examples (log scale)", fontsize=9, color=MID)
    ax.set_ylabel("Strict test accuracy (%)", fontsize=9, color=MID)
    ax.set_title("Accuracy vs training-set size, 95% bootstrap CI", fontsize=11, color=DARK, loc="left")
    style(ax)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/accuracy_vs_train_size.png")
    plt.close(fig)


def fig_curves(plt):
    keys = [(k, t) for k, t in [("full_r8", "Full train (9,002), rank 8"), ("n1000_r8", "1,000 examples, rank 8"),
                                ("n100_r8", "100 examples, rank 8")] if train_log(k)]
    fig, axes = plt.subplots(1, len(keys), figsize=(4 * len(keys), 3.4), dpi=150, squeeze=False)
    for ax, (k, title) in zip(axes[0], keys):
        log = train_log(k)
        ax.plot([t["iteration"] for t in log["train"]], [t["train_loss"] for t in log["train"]], color=BLUE, linewidth=1.5, label="Train loss")
        ax.plot([v["iteration"] + 1 for v in log["val"]], [v["val_loss"] for v in log["val"]], color=ORANGE, linewidth=2,
                marker="o", markersize=4, label="Validation loss")
        sel = selection(k)
        if sel:
            ax.axvline(sel["selected_iteration"], color=GRAY, linestyle=":", linewidth=1.2)
            ax.text(sel["selected_iteration"], 0.95, " selected", fontsize=8, color=MID, transform=ax.get_xaxis_transform(), va="top")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color=DARK, loc="left")
        ax.set_xlabel("Iteration (batch of 4)", fontsize=9, color=MID)
        style(ax)
    axes[0][0].set_ylabel("Loss on label tokens (log scale)", fontsize=9, color=MID)
    axes[0][0].legend(fontsize=8, frameon=False)
    fig.suptitle("LoRA training curves (dotted line: checkpoint chosen on validation)", fontsize=10, color=DARK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/training_curves.png")
    plt.close(fig)


def write_readme_tables(tables, path="README.md"):
    """Replace each <!-- table:NAME --> block in the README with the generated table."""
    import re
    text = open(path).read()
    for k, v in tables.items():
        text = re.sub(rf"<!-- table:{k} -->\n.*?<!-- /table:{k} -->", lambda _m: f"<!-- table:{k} -->\n{v}\n<!-- /table:{k} -->",
                      text, flags=re.S)
    open(path, "w").write(text)


def main():
    import sys

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(FIG, exist_ok=True)
    tables = build_tables()
    with open(f"{R}/report_tables.md", "w") as f:
        f.write("# Report tables (generated by src/make_report.py from results/)\n\n")
        for k, v in tables.items():
            f.write(f"<!-- table:{k} -->\n{v}\n<!-- /table:{k} -->\n\n")
    json.dump(build_numbers(), open(f"{R}/report_numbers.json", "w"), indent=1)
    fig_methods(plt)
    fig_size(plt)
    fig_curves(plt)
    if "--write-readme" in sys.argv:
        write_readme_tables(tables)
        print("README tables updated")
    else:
        print(open(f"{R}/report_tables.md").read())


if __name__ == "__main__":
    main()
