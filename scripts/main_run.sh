#!/bin/sh
# Main LoRA run: full training set, rank 8, 3,000 iterations. Selection and test
# evaluation of this run are the first two steps of scripts/main_select_and_ablations.sh.
set -e
export PYTHONPATH=src
. .venv/bin/activate
./run.sh python src/train_lora.py -c configs/base.yaml --data data/mlx/full --iters 3000 --steps-per-eval 250 --val-batches 25 --save-every 250 --adapter-path adapters/full_r8 --log-file results/train_log_full_r8.json
