#!/bin/sh
set -eu
PACKAGE_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$PACKAGE_DIR"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/h200_combined_matplotlib}"
exec "${PYTHON:-python3}" "$PACKAGE_DIR/generate_h200_combined_speedup.py"
