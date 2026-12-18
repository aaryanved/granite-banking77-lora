#!/bin/sh
# Second seed for the 100- and 1,000-example runs. Identical to n100_r8 and n1000_r8 except --seed 1.
set -e
export PYTHONPATH=src
. .venv/bin/activate
T="./run.sh python src/train_lora.py -c configs/base.yaml --val-batches 25"
S="./run.sh python src/select_checkpoint.py"
E="./run.sh python src/eval_llm.py --mode lora --split test"
$T --data data/mlx/n100  --iters 250  --steps-per-eval 50  --save-every 50  --seed 1 --adapter-path adapters/n100_r8_s1  --log-file results/train_log_n100_r8_s1.json
$S --adapter-dir adapters/n100_r8_s1 --run n100_r8_s1
$E --adapter adapters/n100_r8_s1/best --run lora_n100_r8_s1
$T --data data/mlx/n1000 --iters 1000 --steps-per-eval 125 --save-every 250 --seed 1 --adapter-path adapters/n1000_r8_s1 --log-file results/train_log_n1000_r8_s1.json
$S --adapter-dir adapters/n1000_r8_s1 --run n1000_r8_s1
$E --adapter adapters/n1000_r8_s1/best --run lora_n1000_r8_s1
echo SEED_REPEAT_DONE
