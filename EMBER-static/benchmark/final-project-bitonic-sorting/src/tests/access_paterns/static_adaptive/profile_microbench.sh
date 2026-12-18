#!/usr/bin/env bash
set -euo pipefail

SIZE="${1:-130}"
BIN="${BIN:-./microbench}"
LABEL="${LABEL:-adaptive}"

RANDOMNESS=(0 10 25 50 75 100)
SWEEPS=(32 64 128 256 512 1024)

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

RESULT_DIR="results"
NSYS_DIR="$RESULT_DIR/nsys_${LABEL}_${TIMESTAMP}"

mkdir -p "$RESULT_DIR"
mkdir -p "$NSYS_DIR"

# Use a private temporary directory for Nsight Systems
export NSYS_TMPDIR="$(pwd)/$RESULT_DIR/nsys_tmp_${USER:-$(id -u)}"
export TMPDIR="$NSYS_TMPDIR"

mkdir -p "$NSYS_TMPDIR"
chmod 700 "$NSYS_TMPDIR"

OUT="$RESULT_DIR/${LABEL}_microbench_${SIZE}_${TIMESTAMP}.csv"

echo "strategy,randomness,sweeps,runtime_ms,htod_mb,dtoh_mb,total_migration_mb" \
    > "$OUT"

echo "Results: $OUT"
echo


for r in "${RANDOMNESS[@]}"; do
    for s in "${SWEEPS[@]}"; do

        echo "================================================"
        echo "randomness=$r sweeps=$s"
        echo "================================================"


        # =========================================================
        # 1. NORMAL RUN
        #    Used for runtime measurement
        # =========================================================

        RUN_OUT=$(
            MICRO_RANDOMNESS="$r" \
            MICRO_SWEEPS="$s" \
            "$BIN" "$SIZE"
        )

        RUNTIME=$(
            echo "$RUN_OUT" |
            awk -F',' '$1 == "RESULT" {print $4}' |
            tail -1
        )

        if [[ -z "$RUNTIME" ]]; then
            echo "ERROR: Could not extract runtime."
            echo
            echo "$RUN_OUT"
            exit 1
        fi

        echo "Runtime: $RUNTIME ms"


        # =========================================================
        # 2. NSYS RUN
        #    Used only for UVM migration measurement
        # =========================================================

        BASE="$NSYS_DIR/r${r}_s${s}"

        MICRO_RANDOMNESS="$r" \
        MICRO_SWEEPS="$s" \
        nsys profile \
            --trace=cuda \
            --cuda-trace-scope=process-tree \
            --sample=none \
            --cpuctxsw=none \
            --force-overwrite=true \
            -o "$BASE" \
            "$BIN" "$SIZE" \
            >/dev/null


        # =========================================================
        # 3. GENERATE MEMORY TRANSFER REPORT
        # =========================================================

        STATS="$BASE.mem.csv"

        nsys stats \
            --quiet \
            --force-export=true \
            --report cuda_gpu_mem_size_sum \
            --format csv \
            --output - \
            "$BASE.nsys-rep" \
            > "$STATS"


        # =========================================================
        # 4. EXTRACT ONLY UNIFIED MEMORY MIGRATIONS
        #
        #    Counts:
        #      Unified Host-to-Device
        #      Unified Device-to-Host
        #
        #    Ignores:
        #      normal Host-to-Device cudaMemcpy
        #      memset
        #      d_order copy
        # =========================================================

        read HTOD DTOH < <(
            python3 - "$STATS" <<'PY'
import csv
import sys

htod = 0.0
dtoh = 0.0

with open(sys.argv[1], newline="") as f:
    reader = csv.reader(f)

    for row in reader:
        if not row:
            continue

        text = " ".join(row)

        # Only interested in UVM migration rows
        if "Unified Host-to-Device" not in text and \
           "Unified Device-to-Host" not in text:
            continue

        try:
            # First column = Total (MB)
            #
            # csv.reader already handles quoted values such as:
            # "2,178.941"
            value = float(row[0].replace(",", ""))
        except (ValueError, IndexError):
            continue

        if "Unified Host-to-Device" in text:
            htod += value

        elif "Unified Device-to-Host" in text:
            dtoh += value

print(htod, dtoh)
PY
        )


        # =========================================================
        # 5. TOTAL MIGRATION
        # =========================================================

        TOTAL=$(
            python3 - "$HTOD" "$DTOH" <<'PY'
import sys
print(float(sys.argv[1]) + float(sys.argv[2]))
PY
        )


        echo "HtoD UVM:  $HTOD MB"
        echo "DtoH UVM:  $DTOH MB"
        echo "Total UVM: $TOTAL MB"


        # =========================================================
        # 6. WRITE CSV
        # =========================================================

        echo \
"$LABEL,$r,$s,$RUNTIME,$HTOD,$DTOH,$TOTAL" \
            >> "$OUT"

        echo
    done
done


echo "================================================"
echo "Finished"
echo "================================================"
echo
echo "CSV:"
echo "$OUT"
echo
echo "Nsight reports:"
echo "$NSYS_DIR"