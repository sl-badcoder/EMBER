#!/usr/bin/env bash
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
TEST_DIR="$ROOT_DIR/src/tests/access_paterns"
BUILD_DIR="$ROOT_DIR/build/access_paterns"
RESULT_DIR="$ROOT_DIR/results/access_paterns"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_FILE="$RESULT_DIR/access_pattern_results_${TIMESTAMP}.txt"

NVCC_BIN="${NVCC:-nvcc}"
CUDA_ARCHS="${CUDA_ARCHS:-80;86;89;90}"
GENCODE_ARGS=()
REPEATS=1
SIZES=()
ACCESS_PATTERNS=()
ACCESS_TYPES=()

usage() {
    echo "Usage: $0 [--gb-sizes 12,24,36] [--repeats 3] [--access-pattern linear,random] [--access-type TBN]"
    echo "       $0 [size_gib ...]"
    echo "Example: $0 --gb-sizes 12,24,36 --repeats 3"
    echo "Example: $0 --access-patern linear,random --access-type TBN"
    echo "Example: $0 12 24 36"
    echo "With no sizes, the tests use their default size list."
    echo "Access patterns: linear, random, scattered, wide_range"
    echo "Access types: TBN, Prefetch, memAdvise, memAdvisePrefetch, explicitMovement"
}

split_csv_arg() {
    local value="$1"
    local target_name="$2"
    local -a items
    local item

    IFS=',' read -ra items <<< "$value"
    for item in "${items[@]}"; do
        if [[ -n "$item" ]]; then
            eval "$target_name+=(\"\$item\")"
        fi
    done
}

normalize_access_pattern() {
    local value="$1"
    value="$(printf '%s' "$value" | tr '[:upper:]' '[:lower:]')"
    value="${value%-access}"
    value="${value%_access}"

    case "$value" in
        linear)
            echo "linear_access"
            ;;
        random)
            echo "random_access"
            ;;
        scattered)
            echo "scattered_access"
            ;;
        wide|wide_range|wide-range)
            echo "wide_range_access"
            ;;
        *)
            echo "$value"
            ;;
    esac
}

normalize_access_type() {
    local value="$1"
    value="$(printf '%s' "$value" | tr '[:upper:]' '[:lower:]')"

    case "$value" in
        tbn)
            echo "TBN"
            ;;
        prefetch)
            echo "Prefetch"
            ;;
        memadvise|mem_advise|mem-advise)
            echo "memAdvise"
            ;;
        memadviseprefetch|mem_advise_prefetch|mem-advise-prefetch)
            echo "memAdvisePrefetch"
            ;;
        explicitmovement|explicit_movement|explicit-movement)
            echo "explicitMovement"
            ;;
        *)
            echo "$value"
            ;;
    esac
}

list_display() {
    local -a values=("$@")
    if ((${#values[@]} == 0)); then
        echo "all"
    else
        local IFS=','
        echo "${values[*]}"
    fi
}

source_matches_filters() {
    local source="$1"
    local rel_path="${source#$TEST_DIR/}"
    local pattern="${rel_path%%/*}"
    local rest="${rel_path#*/}"
    local access_type="${rest%%/*}"
    local requested
    local normalized
    local matched

    if ((${#ACCESS_PATTERNS[@]} > 0)); then
        matched=0
        for requested in "${ACCESS_PATTERNS[@]}"; do
            normalized="$(normalize_access_pattern "$requested")"
            if [[ "$pattern" == "$normalized" ]]; then
                matched=1
                break
            fi
        done
        if ((matched == 0)); then
            return 1
        fi
    fi

    if ((${#ACCESS_TYPES[@]} > 0)); then
        matched=0
        for requested in "${ACCESS_TYPES[@]}"; do
            normalized="$(normalize_access_type "$requested")"
            if [[ "$access_type" == "$normalized" ]]; then
                matched=1
                break
            fi
        done
        if ((matched == 0)); then
            return 1
        fi
    fi

    return 0
}

while (($# > 0)); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --gb-sizes)
            if [[ -z "${2:-}" ]]; then
                echo "--gb-sizes requires a comma-separated value" >&2
                usage >&2
                exit 2
            fi
            IFS=',' read -ra SIZES <<< "$2"
            shift 2
            ;;
        --gb-sizes=*)
            IFS=',' read -ra SIZES <<< "${1#*=}"
            shift
            ;;
        --repeats)
            if [[ -z "${2:-}" || ! "$2" =~ ^[1-9][0-9]*$ ]]; then
                echo "--repeats requires a positive integer" >&2
                usage >&2
                exit 2
            fi
            REPEATS="$2"
            shift 2
            ;;
        --repeats=*)
            value="${1#*=}"
            if [[ ! "$value" =~ ^[1-9][0-9]*$ ]]; then
                echo "--repeats requires a positive integer" >&2
                usage >&2
                exit 2
            fi
            REPEATS="$value"
            shift
            ;;
        --access-pattern|--access-patern)
            if [[ -z "${2:-}" ]]; then
                echo "$1 requires a comma-separated value" >&2
                usage >&2
                exit 2
            fi
            split_csv_arg "$2" ACCESS_PATTERNS
            shift 2
            ;;
        --access-pattern=*|--access-patern=*)
            split_csv_arg "${1#*=}" ACCESS_PATTERNS
            shift
            ;;
        --access-type)
            if [[ -z "${2:-}" ]]; then
                echo "--access-type requires a comma-separated value" >&2
                usage >&2
                exit 2
            fi
            split_csv_arg "$2" ACCESS_TYPES
            shift 2
            ;;
        --access-type=*)
            split_csv_arg "${1#*=}" ACCESS_TYPES
            shift
            ;;
        --)
            shift
            while (($# > 0)); do
                SIZES+=("$1")
                shift
            done
            ;;
        -*)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
        *)
            SIZES+=("$1")
            shift
            ;;
    esac
done

for size in "${SIZES[@]}"; do
    if [[ ! "$size" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid GiB size: $size" >&2
        usage >&2
        exit 2
    fi
done

if ((${#SIZES[@]} == 0)); then
    RUN_SIZE_ARGS=()
    SIZES_DISPLAY="default test sizes"
else
    RUN_SIZE_ARGS=("${SIZES[@]}")
    SIZES_DISPLAY="${SIZES[*]}"
fi

IFS=';' read -ra ARCH_LIST <<< "$CUDA_ARCHS"
for arch in "${ARCH_LIST[@]}"; do
    if [[ -n "$arch" ]]; then
        GENCODE_ARGS+=("-gencode" "arch=compute_${arch},code=sm_${arch}")
    fi
done
GENCODE_ARGS+=("-gencode" "arch=compute_90,code=compute_90")

mkdir -p "$BUILD_DIR" "$RESULT_DIR"

{
    echo "Access pattern test run"
    echo "Timestamp: $TIMESTAMP"
    echo "Root: $ROOT_DIR"
    echo "NVCC: $NVCC_BIN"
    echo "Sizes GiB: $SIZES_DISPLAY"
    echo "Repeats: $REPEATS"
    echo "Access patterns: $(list_display "${ACCESS_PATTERNS[@]}")"
    echo "Access types: $(list_display "${ACCESS_TYPES[@]}")"
    echo
} > "$OUTPUT_FILE"

status=0
matched_sources=0

while IFS= read -r source; do
    if ! source_matches_filters "$source"; then
        continue
    fi

    matched_sources=$((matched_sources + 1))
    rel="${source#$ROOT_DIR/}"
    name="${rel%.cu}"
    name="${name//\//_}"
    binary="$BUILD_DIR/$name"

    {
        echo "================================================================"
        echo "TEST: $rel"
        echo "BINARY: $binary"
        echo "COMPILE START: $(date '+%Y-%m-%d %H:%M:%S')"
    } >> "$OUTPUT_FILE"

    if "$NVCC_BIN" \
        -O3 \
        -std=c++14 \
        --expt-extended-lambda \
        -I"$ROOT_DIR/include" \
        -I"$TEST_DIR" \
        "${GENCODE_ARGS[@]}" \
        "$source" \
        -o "$binary" >> "$OUTPUT_FILE" 2>&1; then
        {
            echo "COMPILE OK"
            echo "RUN START: $(date '+%Y-%m-%d %H:%M:%S')"
        } >> "$OUTPUT_FILE"

        for ((repeat = 1; repeat <= REPEATS; repeat++)); do
            {
                echo "----------------------------------------------------------------"
                echo "REPEAT: $repeat/$REPEATS"
                echo "RUN COMMAND: $binary ${RUN_SIZE_ARGS[*]}"
            } >> "$OUTPUT_FILE"

            if "$binary" "${RUN_SIZE_ARGS[@]}" >> "$OUTPUT_FILE" 2>&1; then
                echo "RUN OK: repeat $repeat/$REPEATS" >> "$OUTPUT_FILE"
            else
                rc=$?
                echo "RUN FAILED: repeat $repeat/$REPEATS exit code $rc" >> "$OUTPUT_FILE"
                status=1
            fi
        done
    else
        rc=$?
        echo "COMPILE FAILED: exit code $rc" >> "$OUTPUT_FILE"
        status=1
    fi

    echo >> "$OUTPUT_FILE"
done < <(find "$TEST_DIR" -name '*.cu' | sort)

if ((matched_sources == 0)); then
    {
        echo "No access pattern tests matched the selected filters."
        echo "Access patterns: $(list_display "${ACCESS_PATTERNS[@]}")"
        echo "Access types: $(list_display "${ACCESS_TYPES[@]}")"
    } >> "$OUTPUT_FILE"
    echo "No access pattern tests matched the selected filters." >&2
    status=1
fi

echo "Output written to: $OUTPUT_FILE"
exit "$status"
