#!/usr/bin/env bash
set -euo pipefail
export BACKENDS="${BACKENDS:-vllm,offload,uvm}"
benchmark="${BENCHMARK:-niah}"
case "$benchmark" in
  niah|longbench|ruler) exec bash "$(dirname "${BASH_SOURCE[0]}")/run_${benchmark}.sh" "$@" ;;
  *) echo "BENCHMARK must be niah, longbench, or ruler" >&2; exit 2 ;;
esac
