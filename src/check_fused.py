"""Check that fused LoRA weights give the same greedy outputs as unfused LoRA layers.
Uses one checkpoint of the main run on valid_500 (validation only)."""
import json
import time

from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters

from eval_llm import BATCH_SIZE, MODEL, build_prompts, fuse_lora, generate_outputs
from runio import labels, load_split
from score import score_predictions

CKPT = "adapters/full_r8/0000500_adapters.safetensors"


def run(fused):
    model, tok = load(MODEL)
    load_adapters(model, "adapters/full_r8")
    model.load_weights(CKPT, strict=False)
    model.eval()
    if fused:
        fuse_lora(model)
    items = load_split("valid_500")
    prompts, _ = build_prompts(tok, items, "lora")
    t0 = time.time()
    outs = generate_outputs(model, tok, prompts, 0, BATCH_SIZE["lora"])
    return outs, time.time() - t0, [it["label"] for it in items]


def main():
    un, t_un, gold = run(False)
    fu, t_fu, _ = run(True)
    agree = sum(a == b for a, b in zip(un, fu))
    out = {"checkpoint": CKPT, "n": len(un), "agreement": agree,
           "unfused_strict_accuracy": score_predictions(gold, un, labels())["strict_accuracy"],
           "fused_strict_accuracy": score_predictions(gold, fu, labels())["strict_accuracy"],
           "unfused_seconds": t_un, "fused_seconds": t_fu,
           "disagreements": [{"unfused": a, "fused": b} for a, b in zip(un, fu) if a != b]}
    json.dump(out, open("results/fused_check.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
