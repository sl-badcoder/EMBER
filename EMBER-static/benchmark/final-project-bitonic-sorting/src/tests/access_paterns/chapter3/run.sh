
#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-mapped}"

TARGET_BYTES="${TARGET_BYTES:-4294967296}"
TRIALS="${TRIALS:-5}"
PROFILE="${PROFILE:-1}"

PARAMS="/sys/module/nvidia_uvm/parameters"

if [[ "$MODE" != "mapped" && "$MODE" != "resident" ]]; then
    echo "Usage: $0 mapped|resident"
    exit 1
fi

make

L2=$(./l2_cache --l2)

CACHE=$(cat "$PARAMS/uvm_exp_gpu_cache_sysmem" \
    2>/dev/null || echo unavailable)

MIGRATION=$(cat \
    "$PARAMS/uvm_perf_access_counter_migration_enable" \
    2>/dev/null || echo unavailable)

if [[ "$MODE" == "mapped" ]]; then
    if [[ "$MIGRATION" != "0" ]]; then
        echo "Access-counter migration must be disabled."
        exit 1
    fi

    if [[ "$CACHE" != "0" && "$CACHE" != "1" ]]; then
        echo "Unknown host-memory caching configuration."
        exit 1
    fi

    CONFIG="mapped_cache_${CACHE}"
else
    CONFIG="resident_cache_${CACHE}"
fi

mkdir -p results

OUT=$(mktemp -d "results/${CONFIG}_XXXXXXXX")

echo "Results directory: $OUT"
echo "L2 capacity: $L2 bytes"
echo "Caching: $CACHE"
echo "Access-counter migration: $MIGRATION"

TIMING="$OUT/timing.csv"

echo "gpu,configuration,cache_enabled,access_counter_migration,l2_bytes,working_set_bytes,l2_ratio,phase,repetitions,time_ms,bandwidth_GBs,migration_ms,checksum_ok,trial" \
    > "$TIMING"

# Record the experimental environment.
nvidia-smi -q > "$OUT/gpu_info.txt"
nvcc --version > "$OUT/cuda_version.txt"

printf "cache=%s\nmigration=%s\ntarget_bytes=%s\ntrials=%s\n" \
    "$CACHE" "$MIGRATION" "$TARGET_BYTES" "$TRIALS" \
    > "$OUT/config.txt"

METRICS=""

if [[ "$PROFILE" == "1" ]]; then
    ncu --version > "$OUT/ncu_version.txt"

    # Query supported metric names on the current GPU.
    ncu --query-metrics \
        --query-metrics-mode all \
        --devices 0 > "$OUT/available_metrics.txt"

    CANDIDATES=(
        "lts__t_sector_hit_rate.pct"
        "lts__t_sector_op_read_hit_rate.pct"
        "lts__t_sectors_aperture_sysmem_lookup_miss.sum"
        "lts__t_sectors_op_read_aperture_sysmem_lookup_miss.sum"
        "lts__t_sectors_aperture_sysmem_op_read_lookup_miss.sum"
        "dram__bytes_read.sum"
    )

    for metric in "${CANDIDATES[@]}"; do
        if grep -Fqw "$metric" \
            "$OUT/available_metrics.txt"; then
            METRICS="${METRICS:+$METRICS,}$metric"
        else
            echo "Metric unavailable: $metric"
        fi
    done

    echo "$METRICS" > "$OUT/selected_metrics.txt"
fi

for exponent in {-4..4}; do

    if (( exponent < 0 )); then
        BYTES=$((L2 / (1 << (-exponent))))
    else
        BYTES=$((L2 * (1 << exponent)))
    fi

    # Align to 128 bytes.
    BYTES=$((BYTES / 128 * 128))

    # Keep total requested warm bytes approximately constant.
    REPS=$(((TARGET_BYTES + BYTES - 1) / BYTES))

    if (( REPS < 1 )); then
        REPS=1
    fi

    echo "Working set: $BYTES bytes, repetitions: $REPS"

    # Unprofiled execution-time measurements.
    for ((trial=1; trial<=TRIALS; trial++)); do

        RAW="$OUT/timing_${BYTES}_${trial}.tmp"

        ./l2_cache "$MODE" "$BYTES" "$REPS" \
            > "$RAW" \
            2>> "$OUT/timing.log"

        awk -v trial="$trial" \
            '{print $0 "," trial}' \
            "$RAW" >> "$TIMING"

        rm "$RAW"
    done

    # Profile cold and warm kernels separately.
    # The application still executes cold_read before warm_read.
    if [[ "$PROFILE" == "1" && -n "$METRICS" ]]; then
        for phase in cold warm; do

            ncu \
                --cache-control none \
                --replay-mode application \
                --clock-control none \
                --kernel-name-base function \
                --kernel-name "${phase}_read" \
                --metrics "$METRICS" \
                --csv \
                --page raw \
                --print-units base \
                --log-file "$OUT/ncu_${BYTES}_${phase}.csv" \
                ./l2_cache "$MODE" "$BYTES" "$REPS" \
                > "$OUT/ncu_${BYTES}_${phase}.log" 2>&1

        done
    fi
done

echo "Completed: $OUT"

