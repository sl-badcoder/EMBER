#!/bin/sh
set -eu
PACKAGE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PACKAGE_DIR"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/a40_combined_matplotlib}"
exec "${PYTHON:-python3}" "$PACKAGE_DIR/generate_a40_combined_speedup.py"
