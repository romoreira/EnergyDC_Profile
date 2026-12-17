#!/usr/bin/env bash
# Reproduces every number and figure of the paper from data/raw. Usage: WORKERS=4 bash reproduce.sh
set -euo pipefail
cd "$(dirname "$0")"; W="${WORKERS:-4}"; CFG="$(pwd)/config.yaml"
[ -d data/raw ] || { echo "Download raw_data.zip from Zenodo and unzip it into data/raw"; exit 1; }
echo "== 1/7 ingestion";   python energy_dc_profile_pipeline/run_pipeline.py --config "$CFG"
echo "== 2/7 forecast";    python phase3/phase3_forecast_aware.py --config "$CFG"
echo "== 3/7 selection";   python phase3/phase3_improved_comparison.py --config "$CFG"
echo "== 4/7 profile";     python phase5/run_phase5.py --config "$CFG" --prepare-only
echo "== 5/7 optimization"; python phase8/run_phase8.py --config "$CFG" --workers "$W"
echo "== 6/7 backtest";    python phase7/run_phase7.py --config "$CFG" --workers "$W"
echo "== 7/7 figures";     python make_extra_figures.py --config "$CFG"
echo "Done: compare results/phase7/summary.txt and results/phase8/summary.txt with the paper."
