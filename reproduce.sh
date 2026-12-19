#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python code/python/run_experiments.py
python code/python/verify_results.py
python code/python/check_dimensions.py
python code/python/make_figures.py
