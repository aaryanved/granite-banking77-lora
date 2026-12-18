"""Train a LoRA adapter with mlx-lm and log train/validation loss to JSON.

This is mlx_lm.lora's own main(): same argument parser, same YAML merge, same
defaults, same load_dataset and train_model functions. The only addition is a
callback that writes every loss report to --log-file, because mlx_lm.lora.run()
does not accept a custom callback.

Usage: python src/train_lora.py -c configs/full_r8.yaml --log-file results/train_log_full_r8.json
"""
import json
import os
import time
import types

import numpy as np
import yaml
from mlx_lm import lora
from mlx_lm.tuner.callbacks import TrainingCallback


class JsonLog(TrainingCallback):
    def __init__(self, path, config):
        self.path = path
        self.log = {"config": config, "train": [], "val": [], "start_time": time.time()}

    def _dump(self):
        self.log["elapsed_seconds"] = time.time() - self.log["start_time"]
        json.dump(self.log, open(self.path, "w"), indent=1)

    def on_train_loss_report(self, info):
        self.log["train"].append({k: float(v) for k, v in info.items()})
        self._dump()

    def on_val_loss_report(self, info):
        self.log["val"].append({k: float(v) for k, v in info.items()})
        self._dump()


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    parser = lora.build_parser()
    parser.add_argument("--log-file", required=True)
    args = vars(parser.parse_args())
    log_file = args.pop("log_file")
    if args["config"]:
        with open(args["config"]) as f:
            cfg = yaml.load(f, lora.yaml_loader)
        for k, v in cfg.items():
            if args.get(k) is None:
                args[k] = v
    for k, v in lora.CONFIG_DEFAULTS.items():
        if args.get(k) is None:
            args[k] = v
    args = types.SimpleNamespace(**args)
    assert args.train, "use --train or train: true in the config"

    np.random.seed(args.seed)
    model, tokenizer = lora.load(args.model)
    train_set, valid_set, _ = lora.load_dataset(args, tokenizer)
    cb = JsonLog(log_file, {k: v for k, v in vars(args).items()})
    lora.train_model(args, model, train_set, valid_set, cb)
    cb.log["finished"] = True
    cb._dump()


if __name__ == "__main__":
    main()
