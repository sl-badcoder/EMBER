#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/long_context_common.sh"
exec "$PYTHON" benchmarks/benchmark_long_context.py --benchmark longbench "${args[@]}" "$@"
