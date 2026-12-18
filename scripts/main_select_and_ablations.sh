#!/bin/sh
# Resume after main training: select and test the main run, then the ablations.
set -e
export PYTHONPATH=src
. .venv/bin/activate
T="./run.sh python src/train_lora.py -c configs/base.yaml --val-batches 25"
S="./run.sh python src/select_checkpoint.py"
E="./run.sh python src/eval_llm.py --mode lora --split test"

$S --adapter-dir adapters/full_r8 --run full_r8
$E --adapter adapters/full_r8/best --run lora_full_r8

# Training-set size, rank 8
$T --data data/mlx/n100  --iters 250  --steps-per-eval 50  --save-every 50  --adapter-path adapters/n100_r8  --log-file results/train_log_n100_r8.json
$S --adapter-dir adapters/n100_r8 --run n100_r8
$E --adapter adapters/n100_r8/best --run lora_n100_r8
$T --data data/mlx/n1000 --iters 1000 --steps-per-eval 125 --save-every 250 --adapter-path adapters/n1000_r8 --log-file results/train_log_n1000_r8.json
$S --adapter-dir adapters/n1000_r8 --run n1000_r8
$E --adapter adapters/n1000_r8/best --run lora_n1000_r8

# Rank at a fixed 1,000-iteration budget on train_full. Rank 8 reuses the main run's
# first 1,000 iterations (constant LR, same seed and data order) and its valid scores.
$S --adapter-dir adapters/full_r8 --run full_r8_le1000 --max-iter 1000 --reuse results/ckpt_select_full_r8.json
$E --adapter adapters/full_r8/best_le1000 --run lora_full_r8_1000it
for R in 4 16; do
  sed "s/  rank: 8/  rank: $R/" configs/base.yaml > configs/rank$R.yaml
  $T -c configs/rank$R.yaml --data data/mlx/full --iters 1000 --steps-per-eval 250 --save-every 250 --adapter-path adapters/full_r$R --log-file results/train_log_full_r$R.json
  $S --adapter-dir adapters/full_r$R --run full_r$R
  $E --adapter adapters/full_r$R/best --run lora_full_r${R}_1000it
done
./run.sh python src/adapter_stats.py
echo ALL_GPU_WORK_DONE
