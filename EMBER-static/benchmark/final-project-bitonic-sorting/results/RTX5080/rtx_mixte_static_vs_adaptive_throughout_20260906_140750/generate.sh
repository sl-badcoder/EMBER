#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$SCRIPT_DIR"

PYTHON_BIN=${PYTHON:-python3}
CACHE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/rtx-mixte-plot-cache.XXXXXX")
trap 'rm -rf "$CACHE_DIR"' EXIT HUP INT TERM

MPLBACKEND=Agg MPLCONFIGDIR="$CACHE_DIR/matplotlib" XDG_CACHE_HOME="$CACHE_DIR" \
    "$PYTHON_BIN" generate_rtx_mixte_static_vs_adaptive_throughout.py
