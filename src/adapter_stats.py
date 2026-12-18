"""Record trainable parameter counts and file sizes of the selected adapters to results/adapter_stats.json."""
import json
import os

import mlx.core as mx

RUNS = {"rank4": "adapters/full_r4/best", "rank8": "adapters/full_r8/best", "rank16": "adapters/full_r16/best"}


def main():
    out = {}
    for name, d in RUNS.items():
        f = f"{d}/adapters.safetensors"
        if not os.path.exists(f):
            continue
        w = mx.load(f)
        out[name] = {"path": d, "trainable_params": int(sum(v.size for v in w.values())),
                     "tensors": len(w), "file_mb": os.path.getsize(f) / 1e6}
    json.dump(out, open("results/adapter_stats.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
