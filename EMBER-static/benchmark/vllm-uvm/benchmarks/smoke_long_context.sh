#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export BATCH_SIZES=1 CONTEXT_LENGTHS=1024 OUTPUT_LENGTHS=32
export NEEDLE_DEPTHS=0,100 NUM_PROMPTS=1 REPEATS=1
export KV_CACHE_GIB="${KV_CACHE_GIB:-1}"
export OUTPUT_DIR="${OUTPUT_DIR:-$root/results/smoke-$(date +%Y%m%d-%H%M%S)}"
bash benchmarks/run_niah.sh
bash benchmarks/plot_results.sh
