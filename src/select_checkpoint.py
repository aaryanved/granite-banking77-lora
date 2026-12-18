"""Pick the LoRA checkpoint with the best strict accuracy on the fixed valid_500 subset.

Every saved checkpoint (NNNNNNN_adapters.safetensors) in the adapter directory is
evaluated with the same prompt, decoding and scorer as the test evaluation. Ties go
to the earlier iteration. The test set is never touched here.

The selected weights are copied to <adapter_dir>/best/ so eval_llm.py can load them.

Usage: python src/select_checkpoint.py --adapter-dir adapters/full_r8 --run full_r8
"""
import argparse
import glob
import json
import os
import re
import shutil
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters

from eval_llm import BATCH_SIZE, MODEL, build_prompts, generate_outputs
from runio import labels, load_split
from score import score_predictions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="valid_500")
    ap.add_argument("--max-iter", type=int, default=None, help="only consider checkpoints up to this iteration")
    ap.add_argument("--reuse", default=None, help="ckpt_select JSON from the same adapter dir; reuse its valid scores instead of re-running")
    args = ap.parse_args()

    model, tok = load(MODEL)
    load_adapters(model, args.adapter_dir)
    model.eval()
    items = load_split(args.split)
    gold = [it["label"] for it in items]
    prompts, _ = build_prompts(tok, items, "lora")

    ckpts = sorted(glob.glob(f"{args.adapter_dir}/*_adapters.safetensors"))
    if args.max_iter is not None:
        ckpts = [c for c in ckpts if int(os.path.basename(c)[:7]) <= args.max_iter]
    results = []
    reused = {}
    if args.reuse:
        prev = json.load(open(args.reuse))
        assert all(c["checkpoint"].startswith(args.adapter_dir + "/") for c in prev["checkpoints"])
        reused = {c["checkpoint"]: c for c in prev["checkpoints"]}
    for ck in ckpts:
        if ck in reused:
            results.append({**reused[ck], "reused_from": args.reuse})
            print(json.dumps(results[-1]), flush=True)
            continue
        it = int(re.match(r"(\d+)_adapters", os.path.basename(ck)).group(1))
        model.load_weights(ck, strict=False)  # swaps in this checkpoint's LoRA weights
        mx.eval(model.parameters())
        t0 = time.time()
        outs = generate_outputs(model, tok, prompts, 0, BATCH_SIZE["lora"])
        s = score_predictions(gold, outs, labels())
        results.append({"iteration": it, "checkpoint": ck, "strict_accuracy": s["strict_accuracy"],
                        "invalid_rate": s["invalid_rate"], "macro_f1": s["macro_f1"],
                        "eval_seconds": time.time() - t0})
        print(json.dumps(results[-1]), flush=True)

    best = max(results, key=lambda r: (r["strict_accuracy"], -r["iteration"]))
    best_dir = f"{args.adapter_dir}/best" + (f"_le{args.max_iter}" if args.max_iter else "")
    os.makedirs(best_dir, exist_ok=True)
    shutil.copy(best["checkpoint"], f"{best_dir}/adapters.safetensors")
    shutil.copy(f"{args.adapter_dir}/adapter_config.json", f"{best_dir}/adapter_config.json")
    out = {"run": args.run, "selection_split": args.split, "n": len(items),
           "rule": "max strict accuracy on valid_500, ties to earlier iteration", "lora_fused": False,
           "max_iter": args.max_iter, "best_dir": best_dir, "checkpoints": results, "selected_iteration": best["iteration"],
           "selected_valid_strict_accuracy": best["strict_accuracy"]}
    json.dump(out, open(f"results/ckpt_select_{args.run}.json", "w"), indent=1)
    print("selected iteration", best["iteration"], "valid strict acc", best["strict_accuracy"])


if __name__ == "__main__":
    main()
