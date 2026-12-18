"""Record software versions, hardware and the model commit hash to results/env.json."""
import json
import platform
import subprocess
import sys
from importlib.metadata import version

import os

MODEL = "ibm-granite/granite-4.0-1b"


def main():
    repo = os.path.expanduser("~/.cache/huggingface/hub/models--" + MODEL.replace("/", "--"))
    commit = open(f"{repo}/refs/main").read().strip()
    path = f"{repo}/snapshots/{commit}"
    cfg = json.load(open(f"{path}/config.json"))
    env = {
        "python": sys.version.split()[0],
        "macos": platform.mac_ver()[0],
        "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
        "memory_gb": int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30,
        "packages": {p: version(p) for p in ["mlx", "mlx-lm", "datasets", "scikit-learn", "numpy", "scipy", "pandas", "matplotlib", "transformers"]},
        "model": MODEL,
        "model_commit": commit,
        "model_config": {k: cfg.get(k) for k in ["model_type", "num_hidden_layers", "hidden_size", "num_local_experts", "torch_dtype", "vocab_size"]},
        "all_layers_attention": all(t == "attention" for t in cfg.get("layer_types", [])),
    }
    json.dump(env, open("results/env.json", "w"), indent=2)
    print(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
