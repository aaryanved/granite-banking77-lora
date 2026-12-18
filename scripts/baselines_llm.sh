#!/bin/sh
set -e
export PYTHONPATH=src
. .venv/bin/activate
./run.sh python src/eval_llm.py --mode zero_shot --split valid_500 --run zeroshot_valid500
./run.sh python src/eval_llm.py --mode few_shot --split valid_500 --run fewshot_valid500
./run.sh python src/eval_llm.py --mode zero_shot --split test --run zeroshot
./run.sh python src/eval_llm.py --mode few_shot --split test --run fewshot
