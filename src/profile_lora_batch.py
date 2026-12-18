import sys, time; sys.path.insert(0, "src")
from mlx_lm import load
from mlx_lm.tuner.utils import load_adapters
from eval_llm import MODEL, build_prompts, generate_outputs
from runio import load_split
model, tok = load(MODEL); load_adapters(model, "adapters/full_r8"); model.load_weights("adapters/full_r8/0000500_adapters.safetensors", strict=False); model.eval()
items = load_split("valid_500")[:192]; prompts, _ = build_prompts(tok, items, "lora")
ref = None
for bs in [32, 64, 96, 16]:
    t0 = time.time(); o = generate_outputs(model, tok, prompts, 0, bs); dt = time.time() - t0
    ref = ref or o
    print(f"bs={bs} s/item={dt/192:.3f} agree_with_bs32={sum(a==b for a,b in zip(o,ref))}/192", flush=True)
