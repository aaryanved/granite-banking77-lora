"""Profile few-shot eval strategies (deepcopy cost, sequential with trimmed cache, batch 4 and 8) on 32 validation items."""
import copy, time, json, sys
sys.path.insert(0, "src")
import mlx.core as mx
from mlx_lm import load, stream_generate
from mlx_lm.models.cache import trim_prompt_cache
from eval_llm import build_prompts, prefill_cache, generate_outputs, MODEL
from runio import load_split
model, tok = load(MODEL)
items = load_split("valid_500")[:32]
prompts, p = build_prompts(tok, items, "few_shot")
base = json.load(open("results/batching_check.json"))["few_shot"]
cache = prefill_cache(model, prompts[0][:p])
t0=time.time(); cs=[copy.deepcopy(cache) for _ in range(16)]; mx.eval([c.state for cc in cs for c in cc]); print("deepcopy x16 s", time.time()-t0); del cs
t0=time.time(); outs=[]
for pr in prompts:
    txt="".join(r.text for r in stream_generate(model, tok, pr[p:], max_tokens=16, prompt_cache=cache)).strip()
    outs.append(txt); n=cache[0].offset-p; trim_prompt_cache(cache, n)
print("A sequential+trim s/item", (time.time()-t0)/32, "cache offset after", cache[0].offset, "==", p)
for bs in [4, 8]:
    t0=time.time(); o=generate_outputs(model, tok, prompts, p, bs); print(f"B batch{bs} s/item", (time.time()-t0)/32)
