#!/usr/bin/env bash
# Assemble the Hugging Face Space folder (build/hf_space) from this repo: only the files the demo reads.
#   bash scripts/build_hf_space.sh
#   hf upload <your-user>/choke build/hf_space . --repo-type space
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=build/hf_space
rm -rf "$OUT"
mkdir -p "$OUT/scripts" "$OUT/results" "$OUT/research/retry-label-budget/out" "$OUT/paper" "$OUT/paper2" "$OUT/paper3"
cp deploy/hf_space/Dockerfile deploy/hf_space/README.md requirements-demo.txt LICENSE "$OUT/"
cp -R choke src app "$OUT/"
cp scripts/download_verifiers.py scripts/73_score_minicheck.py "$OUT/scripts/"
cp -R results/riskcontrol results/guarded_chain results/inflation results/car "$OUT/results/"
mkdir -p "$OUT/results/chokebench"; cp results/chokebench/chokebench_v1.jsonl results/chokebench/summary.csv "$OUT/results/chokebench/"
mkdir -p "$OUT/results/figures"; cp results/figures/fig0_story.png "$OUT/results/figures/"
cp research/retry-label-budget/out/summary.json "$OUT/research/retry-label-budget/out/"
cp paper/main.pdf "$OUT/paper/"; cp paper2/main.pdf "$OUT/paper2/"; cp paper3/main.pdf "$OUT/paper3/"
find "$OUT" -name __pycache__ -type d -prune -exec rm -rf {} +
echo "built $OUT ($(du -sh "$OUT" | cut -f1))"
