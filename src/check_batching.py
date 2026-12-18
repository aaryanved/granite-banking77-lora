"""Check that batched, prefix-cached generation gives the same greedy outputs as plain
sequential generation without any cache. Runs on validation items only."""
import json
import time

from mlx_lm import load, stream_generate

from eval_llm import BATCH_SIZE, MAX_NEW_TOKENS, MODEL, build_prompts, generate_outputs
from runio import load_split

N = 32


def main():
    model, tok = load(MODEL)
    items = load_split("valid_500")[:N]
    out = {}
    for mode in ["zero_shot", "few_shot"]:
        prompts, p = build_prompts(tok, items, mode)
        t0 = time.time()
        batched = generate_outputs(model, tok, prompts, p, batch_size=BATCH_SIZE[mode])
        tb = time.time() - t0
        t0 = time.time()
        seq = []
        for pr in prompts:
            seq.append("".join(r.text for r in stream_generate(model, tok, pr, max_tokens=MAX_NEW_TOKENS)).strip())
        ts = time.time() - t0
        agree = sum(a == b for a, b in zip(batched, seq))
        out[mode] = {"n": N, "batch_size": BATCH_SIZE[mode], "prompt_tokens": len(prompts[0]), "shared_prefix_tokens": p,
                     "agreement": agree, "batched_s_per_item": tb / N, "sequential_s_per_item": ts / N,
                     "disagreements": [(a, b) for a, b in zip(batched, seq) if a != b],
                     "sample_outputs": batched[:8], "sample_gold": [it["label"] for it in items[:8]]}
        print(mode, json.dumps(out[mode], indent=1), flush=True)
    json.dump(out, open("results/batching_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
