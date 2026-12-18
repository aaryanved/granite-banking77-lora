"""Measure warm prompt and generation speed for a model with a ~600-token prompt.

Usage: python src/bench_speed.py [model_path] [out_name]
"""
import json
import sys

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = sys.argv[1] if len(sys.argv) > 1 else "ibm-granite/granite-4.0-1b"
OUT = sys.argv[2] if len(sys.argv) > 2 else "speed_bf16"


def main():
    model, tok = load(MODEL)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    filler = " ".join(f"Item {i}: the customer asked about card payments and transfers." for i in range(200))
    ids = tok.encode(filler)[:600]
    text = tok.decode(ids)
    msgs = [{"role": "user", "content": text + "\nSummarise the above in one sentence."}]
    prompt = tok.apply_chat_template(msgs, add_generation_prompt=True)
    runs = []
    for i in range(4):
        last = None
        for r in stream_generate(model, tok, prompt, max_tokens=64, sampler=make_sampler(temp=0.0)):
            last = r
        rec = {"prompt_tokens": last.prompt_tokens, "prompt_tps": last.prompt_tps,
               "generation_tokens": last.generation_tokens, "generation_tps": last.generation_tps,
               "peak_memory_gb": last.peak_memory}
        print(("warmup " if i == 0 else f"run {i} ") + json.dumps(rec))
        if i > 0:
            runs.append(rec)
    out = {"model": MODEL, "n_params": int(n_params), "warm_runs": runs,
           "mean_prompt_tps": sum(r["prompt_tps"] for r in runs) / len(runs),
           "mean_generation_tps": sum(r["generation_tps"] for r in runs) / len(runs),
           "peak_memory_gb": max(r["peak_memory_gb"] for r in runs)}
    json.dump(out, open(f"results/{OUT}.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in out.items() if k != "warm_runs"}, indent=2))


if __name__ == "__main__":
    main()
