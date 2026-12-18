#!/usr/bin/env bash

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$SCRIPT_DIR/build}"
RESULT_DIR="${RESULT_DIR:-$SCRIPT_DIR/results}"
NVCC_BIN="${NVCC:-nvcc}"
RUN_ID="$(date +%Y%m%d_%H%M%S)_$$"
RESULT_FILE="$RESULT_DIR/scattered_access_thrust_${RUN_ID}.txt"

OPTIONS=(TBN Prefetch memAdvise memAdvisePrefetch)
SIZES_GIB=()
TIMEOUT_DURATION=""
TIMEOUT_BIN=""

usage() {
    echo "Usage: $0 [--timeout DURATION] <size_gib> [size_gib ...]"
    echo "Example: $0 --timeout 1h 8 16 32"
    echo "Comma-separated values are also accepted: $0 8,16,32"
    echo "Timeout units: s (seconds), m (minutes), h (hours), d (days)"
    echo
    echo "Environment variables:"
    echo "  NVCC        CUDA compiler (default: nvcc)"
    echo "  NVCC_FLAGS  Additional compiler flags"
    echo "  BUILD_DIR   Binary output directory (default: $SCRIPT_DIR/build)"
    echo "  RESULT_DIR  Result output directory (default: $SCRIPT_DIR/results)"
}

if (($# == 0)); then
    usage >&2
    exit 2
fi

while (($# > 0)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --timeout)
            if [[ -z "${2:-}" ]]; then
                echo "--timeout requires a duration, for example 1h" >&2
                exit 2
            fi
            TIMEOUT_DURATION="$2"
            shift 2
            ;;
        --timeout=*)
            TIMEOUT_DURATION="${1#*=}"
            shift
            ;;
        --)
            shift
            while (($# > 0)); do
                SIZES_GIB+=("$1")
                shift
            done
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            IFS=',' read -ra values <<< "$1"
            SIZES_GIB+=("${values[@]}")
            shift
            ;;
    esac
done

if [[ -n "$TIMEOUT_DURATION" && ! "$TIMEOUT_DURATION" =~ ^[1-9][0-9]*([smhd])?$ ]]; then
    echo "Invalid timeout: $TIMEOUT_DURATION (expected, for example, 30m or 1h)" >&2
    exit 2
fi

if ((${#SIZES_GIB[@]} == 0)); then
    echo "At least one GiB size is required" >&2
    usage >&2
    exit 2
fi

for size in "${SIZES_GIB[@]}"; do
    if [[ ! "$size" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid GiB size: $size" >&2
        usage >&2
        exit 2
    fi
done

if [[ -n "$TIMEOUT_DURATION" ]]; then
    if command -v timeout >/dev/null 2>&1; then
        TIMEOUT_BIN="$(command -v timeout)"
    elif command -v gtimeout >/dev/null 2>&1; then
        TIMEOUT_BIN="$(command -v gtimeout)"
    else
        echo "--timeout requires GNU timeout (called gtimeout when installed by Homebrew)" >&2
        exit 127
    fi
fi

if ! command -v "$NVCC_BIN" >/dev/null 2>&1; then
    echo "CUDA compiler not found: $NVCC_BIN" >&2
    exit 127
fi

mkdir -p "$BUILD_DIR" "$RESULT_DIR"

# Deliberately allow word splitting so callers can supply multiple NVCC flags.
# shellcheck disable=SC2206
EXTRA_NVCC_FLAGS=(${NVCC_FLAGS:-})
COMPILE_FLAGS=(
    -O3
    -std=c++14
    --expt-extended-lambda
    -I"$ROOT_DIR/include"
    -I"$ROOT_DIR/src/tests/access_paterns"
)

{
    echo "Scattered-access Thrust test run"
    echo "Run ID: $RUN_ID"
    echo "Started: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "Sizes GiB: ${SIZES_GIB[*]}"
    echo "Timeout per option: ${TIMEOUT_DURATION:-none}"
    echo "Options: ${OPTIONS[*]}"
    echo "NVCC: $NVCC_BIN"
    echo
} > "$RESULT_FILE"

status=0

# Compile and launch a separate process for every size.  CUDA and Thrust can
# retain allocator/context state until process exit, so passing all sizes to a
# single invocation can make later runs consume memory left cached by earlier
# ones.
for size in "${SIZES_GIB[@]}"; do
    for option in "${OPTIONS[@]}"; do
        source_file="$SCRIPT_DIR/$option/thrust_baseline.cu"
        # Reuse the path: this compilation replaces the previous size's binary.
        binary="$BUILD_DIR/thrust_baseline_$option"

        {
            echo "================================================================"
            echo "SIZE GIB: $size"
            echo "COMPILE OPTION: $option"
            echo "SOURCE: $source_file"
            echo "BINARY: $binary"
        } >> "$RESULT_FILE"

        echo "Compiling $option for $size GiB ..."
        if "$NVCC_BIN" "${COMPILE_FLAGS[@]}" "${EXTRA_NVCC_FLAGS[@]}" \
            "$source_file" -o "$binary" >> "$RESULT_FILE" 2>&1; then
            echo "COMPILE STATUS: OK" >> "$RESULT_FILE"
        else
            compile_status=$?
            echo "COMPILE STATUS: FAILED ($compile_status)" >> "$RESULT_FILE"
            echo >> "$RESULT_FILE"
            status=1
            continue
        fi

        {
            echo "RUN OPTION: $option"
            if [[ -n "$TIMEOUT_DURATION" ]]; then
                echo "COMMAND: $TIMEOUT_BIN $TIMEOUT_DURATION $binary $size"
            else
                echo "COMMAND: $binary $size"
            fi
            echo "RESULT FORMAT: allocated_bytes,elapsed_microseconds"
        } >> "$RESULT_FILE"

        echo "Running $option for $size GiB ..."
        run_command=("$binary" "$size")
        if [[ -n "$TIMEOUT_DURATION" ]]; then
            run_command=("$TIMEOUT_BIN" "$TIMEOUT_DURATION" "${run_command[@]}")
        fi

        if "${run_command[@]}" >> "$RESULT_FILE" 2>&1; then
            echo "RUN STATUS: OK" >> "$RESULT_FILE"
        else
            run_status=$?
            if [[ -n "$TIMEOUT_DURATION" && "$run_status" -eq 124 ]]; then
                echo "RUN STATUS: TIMED OUT after $TIMEOUT_DURATION" >> "$RESULT_FILE"
            else
                echo "RUN STATUS: FAILED ($run_status)" >> "$RESULT_FILE"
            fi
            status=1
        fi
        echo >> "$RESULT_FILE"
    done
done

{
    echo "================================================================"
    echo "Finished: $(date '+%Y-%m-%d %H:%M:%S %z')"
    if ((status == 0)); then
        echo "OVERALL STATUS: OK"
    else
        echo "OVERALL STATUS: FAILED"
    fi
} >> "$RESULT_FILE"

echo "Results written to: $RESULT_FILE"
exit "$status"
