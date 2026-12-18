"""Evaluate Granite (zero-shot, few-shot, or with a LoRA adapter) on a data split.

Greedy decoding, at most 16 new tokens, batched with mlx_lm.batch_generate.
For zero-shot and few-shot, the shared system prefix (instruction + 77 labels
[+ examples]) is run through the model once and its KV cache is copied for every item,
so each item only pays for its own query tokens.

Usage:
  python src/eval_llm.py --mode zero_shot --split test_1000 --run zeroshot
  python src/eval_llm.py --mode lora --adapter adapters/full_r8 --split valid_500 --run x
"""
import argparse
import copy
import json
import time

import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.models.cache import make_prompt_cache
from mlx.utils import tree_unflatten

from prompts import baseline_messages, finetune_messages
from runio import labels, load_split, save_run

MODEL = "ibm-granite/granite-4.0-1b"
MAX_NEW_TOKENS = 16
# Batch sizes chosen by speed on 32 validation items (results/batching_check.json).
# Few-shot uses 8 because batch 16 with the ~2,150-token cached prefix was 7x slower per item.
BATCH_SIZE = {"zero_shot": 16, "few_shot": 8, "lora": 32}


def fuse_lora(model):
    """Merge LoRA weights into the base linears (W + scale * B A), as mlx_lm.fuse does.

    Not used for any reported number: on valid_500 it was slower than unfused LoRA layers
    and changed 8 of 500 outputs through bf16 rounding (results/fused_check.json).
    """
    fused = [(n, m.fuse()) for n, m in model.named_modules() if hasattr(m, "fuse")]
    if fused:
        model.update_modules(tree_unflatten(fused))
    mx.eval(model.parameters())
    return model


def fewshot_examples():
    return [(e["text"], e["label"]) for e in json.load(open("data/fewshot_examples.json"))]


def build_prompts(tok, items, mode):
    labs = labels()
    if mode == "lora":
        return [tok.apply_chat_template(finetune_messages(it["text"]), add_generation_prompt=True) for it in items], 0
    ex = fewshot_examples() if mode == "few_shot" else None
    full = [tok.apply_chat_template(baseline_messages(it["text"], labs, ex), add_generation_prompt=True) for it in items]
    # Shared prefix = common token prefix of all prompts (system message and the user-role header).
    p = len(full[0])
    for f in full[1:]:
        while f[:p] != full[0][:p]:
            p -= 1
    return full, p


def prefill_cache(model, prefix):
    cache = make_prompt_cache(model)
    step = 512
    for i in range(0, len(prefix), step):
        model(mx.array(prefix[i:i + step])[None], cache=cache)
        mx.eval([c.state for c in cache])
    return cache


def generate_outputs(model, tok, prompts, prefix_len, batch_size):
    outputs = []
    prefix_cache = prefill_cache(model, prompts[0][:prefix_len]) if prefix_len else None
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i:i + batch_size]
        if prefix_cache is not None:
            suffixes = [p[prefix_len:] for p in chunk]
            caches = [copy.deepcopy(prefix_cache) for _ in chunk]
        else:
            suffixes, caches = chunk, None
        r = batch_generate(model, tok, suffixes, prompt_caches=caches, max_tokens=MAX_NEW_TOKENS,
                           completion_batch_size=batch_size, prefill_batch_size=batch_size)
        outputs += [t.strip() for t in r.texts]
        print(f"  {min(i + batch_size, len(prompts))}/{len(prompts)}", flush=True)
    return outputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["zero_shot", "few_shot", "lora"], required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--fuse", action="store_true", help="merge LoRA into the base weights (not used for reported runs)")
    args = ap.parse_args()

    mx.random.seed(0)
    args.batch_size = args.batch_size or BATCH_SIZE[args.mode]
    model, tok = load(args.model, adapter_path=args.adapter)
    if args.adapter and args.fuse:
        fuse_lora(model)
    items = load_split(args.split)[: args.limit]
    prompts, prefix_len = build_prompts(tok, items, args.mode)
    mx.reset_peak_memory()
    t0 = time.time()
    outputs = generate_outputs(model, tok, prompts, prefix_len, args.batch_size)
    secs = time.time() - t0
    extra = {
        "mode": args.mode, "model": args.model, "adapter": args.adapter,
        "lora_fused": bool(args.adapter and args.fuse),
        "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, "batch_size": args.batch_size},
        "prompt_tokens_mean": sum(len(p) for p in prompts) / len(prompts),
        "shared_prefix_tokens": prefix_len,
        "eval_seconds": secs, "seconds_per_item": secs / len(items),
        "peak_memory_gb": mx.get_peak_memory() / 1e9,
    }
    m = save_run(args.run, args.split, items, outputs, extra, args.out_dir)
    print(json.dumps({k: v for k, v in m.items() if k not in ("bootstrap",)}, indent=1))


if __name__ == "__main__":
    main()
