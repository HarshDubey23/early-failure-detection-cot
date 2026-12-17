#!/usr/bin/env bash
set -euo pipefail
mkdir -p input
base=https://raw.githubusercontent.com/HarshDubey23/early-failure-detection-cot/41b0bc5f7f858514c3f81249a08851bfd740fac2/results/riskcontrol
curl -fsSL "$base/scores.csv" -o input/scores.csv
curl -fsSL "$base/scores_minicheck.csv" -o input/scores_minicheck.csv
sha256sum -c <<'H'
240b36c4b26ef4a504819064e4049c3f35defaf220420803fc105b89e7782668  input/scores.csv
dedd496ad2ca7f029964cdc17723f74e60ad2a83d3e0ba301bc130273fffa184  input/scores_minicheck.csv
H
