#!/bin/sh
# Everything from a clean clone to every table and figure, in the order it was run.
# About 4 to 5 hours on an M4 MacBook Air, almost all of it LoRA training and LLM evaluation.
set -e
export PYTHONPATH=src
. .venv/bin/activate
./run.sh python src/env_info.py
./run.sh python src/bench_speed.py
./run.sh python src/data.py
./run.sh python -m pytest -q
./run.sh python src/check_batching.py
./run.sh python src/baselines_classic.py
sh scripts/baselines_llm.sh
sh scripts/main_run.sh
sh scripts/main_select_and_ablations.sh
sh scripts/seed_repeat.sh
./run.sh python src/make_report.py --write-readme
./run.sh python src/check_readme.py
