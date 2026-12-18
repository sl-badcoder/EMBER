#!/usr/bin/env bash
# Unified benchmark matrix. Compatible with Bash 3.2 and newer.
set -eo pipefail
BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARKS=${BENCHMARKS:-cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,crystal,llama-bench}
GB_SIZES=${GB_SIZES:-1}
VARIANTS=${VARIANTS:-${FEATURE_CONFIGS:-all}}
REPEATS=${REPEATS:-3}
MAX_RUNTIME=${MAX_RUNTIME:-3600}
KEEP_GOING=${KEEP_GOING:-0}
OUT_DIR=${OUT_DIR:-$BENCH_ROOT/benchmark_runs/$(date +%Y%m%d_%H%M%S)_$$}
JOBS=${JOBS:-1}
GPU_RESERVE_MIB=0
GPU_RESERVE_BY_BENCHMARK=
GPU_RESERVE_OVERRIDES=()
GPU_RESERVE_PID=
SCRIPT_DIR="$BENCH_ROOT/scripts"
VLLM_BATCH_SIZES=${VLLM_BATCH_SIZES:-24}
VLLM_DIR="$BENCH_ROOT/vllm-uvm"
DRY_RUN=0
LLAMA_BIN=${BENCH_BIN:-$BENCH_ROOT/llama.cpp/build/bin/llama-bench}
LLAMA_MEMORY_RESERVE=
LLAMA_VARIANTS=${LLAMA_VARIANTS:-default,managed,prefetch,all}
LLAMA_MODELS=${LLAMA_MODELS:-bartowski/Qwen_Qwen3-32B-GGUF:Q5_K_S,bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M,bartowski/Qwen2.5-14B-Instruct-1M-GGUF:Q4_K_M,bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF:Q4_K_M,bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF:Q5_K_M,Qwen/Qwen3-30B-A3B-GGUF:Q4_K_M}

# Temporary llama.cpp model cache. One cache is reused for all variants/repeats
# of a model, then removed before moving to the next model.
LLAMA_CACHE_DIR=""

cleanup_llama_cache() {
    if [[ -n "${LLAMA_CACHE_DIR:-}" && -d "$LLAMA_CACHE_DIR" ]]; then
        echo "Removing temporary llama cache: $LLAMA_CACHE_DIR"
        rm -rf -- "$LLAMA_CACHE_DIR"
    fi
    LLAMA_CACHE_DIR=""
}

stop_gpu_reservation() {
    if [[ -n $GPU_RESERVE_PID ]]; then
        kill -TERM "$GPU_RESERVE_PID" 2>/dev/null || true
        wait "$GPU_RESERVE_PID" 2>/dev/null || true
        GPU_RESERVE_PID=
    fi
}

CRYSTAL_CASE_WORK=

cleanup_crystal_work() {
    if [[ -n $CRYSTAL_CASE_WORK ]]; then
        rm -rf -- "$CRYSTAL_CASE_WORK" || return 1
        CRYSTAL_CASE_WORK=
    fi
}

trap 'stop_gpu_reservation; cleanup_crystal_work; cleanup_llama_cache' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

EMOGI_DEGREE=16
EMOGI_ITERATIONS=1
EMOGI_ROOT=0
EMOGI_TYPE=2
EMOGI_WORK_DIR=
CRYSTAL_QUERIES=all
CRYSTAL_PROFILE=0
CRYSTAL_SCALE_FACTORS=${CRYSTAL_SCALE_FACTORS:-}
CRYSTAL_CACHE_DIR=
UVM_MODULE_LOADER=${UVM_MODULE_LOADER:-}
BASE_UVM_MODULE_PATH=${BASE_UVM_MODULE_PATH:-}
UVM_MODULE_CONFIGS=${UVM_MODULE_CONFIGS:-}
UVM_SWEEPS=()
UVM_SWEEP_MODE=cartesian
UVM_ABLATION=0
UVM_SWEEP_THRESHOLD=${UVM_SWEEP_THRESHOLD:-}
UVM_SWEEP_PREFETCH_CHUNK_MB=${UVM_SWEEP_PREFETCH_CHUNK_MB:-}
UVM_SWEEP_BATCH_COUNT=${UVM_SWEEP_BATCH_COUNT:-}
UVM_SWEEP_HIGH_WATERMARK=${UVM_SWEEP_HIGH_WATERMARK:-}
UVM_SWEEP_LOW_WATERMARK=${UVM_SWEEP_LOW_WATERMARK:-}
usage() {
    printf 'Usage: %s [options]\n' "${0##*/}"
    cat <<'EOF'
Runs cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,crystal,llama-bench,vllm.
  --benchmarks LIST          Comma-separated subset, or all
  --sizes LIST               Target GiB sizes (alias: --gb-sizes), default: 1
                            Positive integers; GB/GiB suffixes accepted
  --variants LIST            none,memadvise,pref,both,all (default: all)
                            Aliases: --feature-configs, --configs
  -r, --repeats N            Independent runs per case (default: 3)
  -o, --out-dir DIR          New/empty results directory
  --max-runtime SECONDS     Per execution timeout, 0 disables (default: 3600)
                            EMOGI includes compilation and graph generation
  --keep-going              Attempt remaining cases after failures; exit nonzero
  --jobs N                  Parallel build jobs (default: 1)
  --gpu-reserve-mib N       Hold N MiB on CUDA device 0 after each reload
                            and throughout each case (default: 0 disables).
  --gpu-reserve-by-benchmark LIST
                            Comma-separated benchmark=MiB overrides, e.g.
                            vllm=2048,crystal=12288. Zero disables reservation
                            for that benchmark. Others use --gpu-reserve-mib.
  --vllm-batch-sizes LIST   Comma-separated batch sizes for vllm (default: 24).
                            vllm writes result.json for each batch, UVM config
                            and repeat, using its own workload settings.
  --dry-run                 Print commands without building/running/writing
  --llama-models LIST        Comma-separated Hugging Face repo:quant models
                            Defaults to the five models in run_llama.sh
  --llama-variants LIST      default,managed,prefetch,advise,all
                            Default: default,managed,prefetch,all
                            Here 'all' means managed+prefetch+advice
  --llama-bin PATH           Existing llama-bench (never rebuilt)
  --llama-prompt N           Prompt tokens (P env, default: 512)
  --llama-gen N              Generated tokens (N env, default: 128)
  --llama-ngl N              GPU layers (NGL env, default: 999)
  --llama-memory-reserve LIST
                            Comma-separated VRAM reservations in MiB, in run order
                            (0 disables). Overrides GPU reservations for llama-bench.
  --llama-mmp 0|1            Memory mapping (MMP env, default: 1)
  --crystal-queries LIST    all (default), or comma-separated q11..q43
  --crystal-profile         Enable per-column and per-kernel Crystal profiling
                            Crystal sizes target columnar LINEORDER GiB, rounded
                            to integer SSB scale factors; data reused per size
  --crystal-scale-factors LIST
                            Comma-separated exact SSB scale factors for Crystal.
                            Overrides --sizes for Crystal only; useful for
                            reproducing historical SF-keyed runs.
  --crystal-cache-dir DIR   Keep and reuse generated Crystal data across runs.
                            Use the same directory for later invocations.
  --uvm-module-loader PATH   Default for ablation: load_optimized_eviction_module.sh
                            Otherwise: scripts/load_sota.sh beside benchmark/
  --uvm-module-configs LIST  Semicolon-separated name:key=value,... configs.
                            Accepts the same keys as --uvm-sweep.
  --uvm-sweep KEY=LIST       Repeat for each UVM parameter to sweep. Each
                            comma-separated list forms an independent axis.
                            Keys: threshold, prefetch_chunk_mb, batch_count,
                            speculative_prefetch_limit_mb,
                            speculative_prefetch_reserve_mb, vab_mode,
                            vab_interval_ms, vab_min_residency_ms.
                            Full module parameter names are also accepted.
                            The loader runs once before each benchmark case.
                            Without a UVM configuration, no reload is requested.
  --uvm-sweep-mode MODE     cartesian (default) combines all parameter values.
                            independent varies one parameter per configuration,
                            leaving the others to the loader's defaults.
  --uvm-ablation            Run zero-copy, prefetch, base eviction, and our
                            eviction profiles with the none workload variant.
                            Use with kmeans, vllm, crystal, or thrust_sort.
                            Set uvm_perf_vab_eviction_linear_base to the
                            verified hardware mapping for the live matrix.
  --base-uvm-module PATH    Add a stock UVM runtime to --uvm-ablation using
                            a pristine nvidia-uvm.ko matching the loaded driver.
                            Also accepted via BASE_UVM_MODULE_PATH.
  --uvm-threshold LIST       Sweep access counter threshold values
  --uvm-prefetch-chunk-mb LIST
                            Sweep CPU preferred prefetch chunk MiB values
  --uvm-batch-count LIST     Sweep eager eviction batch count values
  --uvm-high-watermark LIST  Legacy sweep for loaders supporting high_watermark
  --uvm-low-watermark LIST   Legacy sweep for loaders supporting low_watermark
  --emogi-degree N           Average graph degree (default: 16)
  --emogi-iterations N       BFS iterations within each run (default: 1)
  --emogi-root N             Root vertex (default: 0)
  --emogi-type 0|1|2         BFS implementation (default: 2)
  --emogi-work-dir DIR       Directory for temporary graphs (default: run directory)
  -h, --help                Show help
Sizes are workload targets, not identical measured memory footprints.
Llama uses models instead of --sizes and its own variants. Each process uses
llama-bench -r 1; --repeats controls independent processes. CUDA builds require
the toolchains of the individual projects. NVCC/CXX and compiler flag env vars
are inherited. BENCH_BIN also selects a prebuilt llama-bench.
Results: summary.tsv, config.txt, per-case logs, and llama JSONL.
EOF
}
die() { echo "Error: $*" >&2; exit 2; }
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --dry-run) DRY_RUN=1; shift; continue ;;
        --keep-going) KEEP_GOING=1; shift; continue ;;
        --crystal-profile) CRYSTAL_PROFILE=1; shift; continue ;;
        --uvm-ablation) UVM_ABLATION=1; shift; continue ;;
    esac
    (($# >= 2)) && [[ -n $2 && $2 != --* ]] || die "Missing value for $1"
    case "$1" in
        --benchmarks) BENCHMARKS=$2 ;;
        --sizes|--gb-sizes) GB_SIZES=$2 ;;
        --variants|--feature-configs|--configs) VARIANTS=$2 ;;
        -r|--repeats) REPEATS=$2 ;;
        -o|--out-dir) OUT_DIR=$2 ;;
        --max-runtime) MAX_RUNTIME=$2 ;;
        --jobs) JOBS=$2 ;;
        --gpu-reserve-mib) GPU_RESERVE_MIB=$2 ;;
        --gpu-reserve-by-benchmark) GPU_RESERVE_BY_BENCHMARK=$2 ;;
        --vllm-batch-sizes) VLLM_BATCH_SIZES=$2 ;;
        --llama-models) LLAMA_MODELS=$2 ;;
        --llama-variants) LLAMA_VARIANTS=$2 ;;
        --llama-bin) LLAMA_BIN=$2 ;;
        --llama-prompt) P=$2 ;;
        --llama-gen) N=$2 ;;
        --llama-ngl) NGL=$2 ;;
        --llama-memory-reserve) LLAMA_MEMORY_RESERVE=$2 ;;
        --llama-mmp) MMP=$2 ;;
        --crystal-queries) CRYSTAL_QUERIES=$2 ;;
        --crystal-scale-factors) CRYSTAL_SCALE_FACTORS=$2 ;;
        --crystal-cache-dir) CRYSTAL_CACHE_DIR=$2 ;;
        --uvm-module-loader) UVM_MODULE_LOADER=$2 ;;
        --base-uvm-module) BASE_UVM_MODULE_PATH=$2 ;;
        --uvm-module-configs) UVM_MODULE_CONFIGS=$2 ;;
        --uvm-sweep) UVM_SWEEPS+=("$2") ;;
        --uvm-sweep-mode) UVM_SWEEP_MODE=$2 ;;
        --uvm-threshold) UVM_SWEEP_THRESHOLD=$2 ;;
        --uvm-prefetch-chunk-mb) UVM_SWEEP_PREFETCH_CHUNK_MB=$2 ;;
        --uvm-batch-count) UVM_SWEEP_BATCH_COUNT=$2 ;;
        --uvm-high-watermark) UVM_SWEEP_HIGH_WATERMARK=$2 ;;
        --uvm-low-watermark) UVM_SWEEP_LOW_WATERMARK=$2 ;;
        --emogi-degree) EMOGI_DEGREE=$2 ;;
        --emogi-iterations) EMOGI_ITERATIONS=$2 ;;
        --emogi-root) EMOGI_ROOT=$2 ;;
        --emogi-type) EMOGI_TYPE=$2 ;;
        --emogi-work-dir) EMOGI_WORK_DIR=$2 ;;
        *) die "Unknown option: $1" ;;
    esac
    shift 2
done
# Split and validate before any output/build side effects. No eval or shell
# expansion of user values; commands below always use argument arrays.
split_csv() {
    [[ -n $1 && $1 != ,* && $1 != *, && $1 != *,,* ]] || die "Invalid list: $1"
    IFS=',' read -r -a VALUES <<< "$1"
}
positive() { [[ $2 =~ ^[1-9][0-9]*$ ]] || die "$1 must be a positive integer"; }
nonnegative() { [[ $2 =~ ^(0|[1-9][0-9]*)$ ]] || die "$1 must be a nonnegative integer"; }
positive repeats "$REPEATS"; positive jobs "$JOBS"
nonnegative max-runtime "$MAX_RUNTIME"
nonnegative gpu-reserve-mib "$GPU_RESERVE_MIB"
positive emogi-degree "$EMOGI_DEGREE"; positive emogi-iterations "$EMOGI_ITERATIONS"
nonnegative emogi-root "$EMOGI_ROOT"
[[ $EMOGI_TYPE =~ ^[012]$ ]] || die "Invalid EMOGI type"
[[ $KEEP_GOING =~ ^[01]$ ]] || die "KEEP_GOING must be 0 or 1"
nonnegative llama-prompt "${P:-512}"; nonnegative llama-gen "${N:-128}"
nonnegative llama-ngl "${NGL:-999}"
[[ ${MMP:-1} =~ ^[01]$ ]] || die "llama-mmp must be 0 or 1"
SUPPORTED_BENCHMARKS=cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,crystal,llama-bench,vllm
[[ $BENCHMARKS != all ]] || BENCHMARKS=$SUPPORTED_BENCHMARKS
split_csv "$BENCHMARKS"; BENCH_LIST=("${VALUES[@]}")
for b in "${BENCH_LIST[@]}"; do
    [[ ,$SUPPORTED_BENCHMARKS, == *",$b,"* ]] || die "Unknown benchmark: $b"
    if ((UVM_ABLATION)); then
        case "$b" in
            kmeans|vllm|crystal|thrust_sort) ;;
            *) die "UVM ablation does not support benchmark: $b" ;;
        esac
    fi
done
((!UVM_ABLATION)) || VARIANTS=none
[[ $CRYSTAL_QUERIES != all ]] || CRYSTAL_QUERIES=q11,q12,q13,q21,q22,q23,q31,q32,q33,q34,q41,q42,q43
split_csv "$CRYSTAL_QUERIES"; CQUERIES=("${VALUES[@]}")
for q in "${CQUERIES[@]}"; do
    case "$q" in q11|q12|q13|q21|q22|q23|q31|q32|q33|q34|q41|q42|q43) ;;
        *) die "Unknown Crystal query: $q" ;; esac
done
split_csv "$GB_SIZES"; SIZES=()
for s in "${VALUES[@]}"; do
    s=$(printf '%s' "$s" | tr '[:lower:]' '[:upper:]')
    s=${s%GIB}; s=${s%GB}; s=${s%G}
    positive size "$s"; SIZES+=("$s")
done
CRYSTAL_SIZES=("${SIZES[@]}")
if [[ -n $CRYSTAL_SCALE_FACTORS ]]; then
    split_csv "$CRYSTAL_SCALE_FACTORS"; CRYSTAL_SIZES=()
    for sf in "${VALUES[@]}"; do
        positive crystal-scale-factor "$sf"
        ((sf < 300)) || die "Crystal requires SF < 300"
        CRYSTAL_SIZES+=("sf$sf")
    done
fi
split_csv "$VARIANTS"; CONFIGS=()
for v in "${VALUES[@]}"; do
    case "$v" in
        all) CONFIGS+=(none memadvise pref both) ;;
        none|baseline) CONFIGS+=(none) ;;
        memadvise|advise) CONFIGS+=(memadvise) ;;
        pref|prefetch) CONFIGS+=(pref) ;;
        both|pref_advise) CONFIGS+=(both) ;;
        *) die "Unknown variant: $v" ;;
    esac
done
split_csv "$LLAMA_MODELS"; MODELS=("${VALUES[@]}")
split_csv "$LLAMA_VARIANTS"; LCONFIGS=("${VALUES[@]}")
for v in "${LCONFIGS[@]}"; do
    case "$v" in default|managed|prefetch|advise|all) ;; *) die "Unknown llama variant: $v" ;; esac
done
# Reject duplicates so cases cannot overwrite one another.
unique() {
    local seen='|' item
    for item in "$@"; do
        [[ $seen != *"|$item|"* ]] || die "Duplicate list entry: $item"
        seen="$seen$item|"
    done
}
unique "${CQUERIES[@]}"; unique "${BENCH_LIST[@]}"; unique "${SIZES[@]}"; unique "${CRYSTAL_SIZES[@]}"; unique "${CONFIGS[@]}"
unique "${MODELS[@]}"; unique "${LCONFIGS[@]}"
if [[ -n $GPU_RESERVE_BY_BENCHMARK ]]; then
    split_csv "$GPU_RESERVE_BY_BENCHMARK"
    GPU_RESERVE_OVERRIDES=("${VALUES[@]}")
    reservation_benchmarks=()
    for override in "${GPU_RESERVE_OVERRIDES[@]}"; do
        [[ $override = *=* ]] || die "GPU reservation must be benchmark=MiB: $override"
        benchmark=${override%%=*}
        [[ -n $benchmark && ,$SUPPORTED_BENCHMARKS, == *",$benchmark,"* ]] ||
            die "Unknown GPU reservation benchmark: $benchmark"
        nonnegative "GPU reservation for $benchmark" "${override#*=}"
        reservation_benchmarks+=("$benchmark")
    done
    unique "${reservation_benchmarks[@]}"
fi

gpu_reservation_mib() {
    local override
    for override in "${GPU_RESERVE_OVERRIDES[@]}"; do
        if [[ ${override%%=*} == "$1" ]]; then
            printf '%s\n' "${override#*=}"
            return
        fi
    done
    printf '%s\n' "$GPU_RESERVE_MIB"
}

GPU_RESERVATION_ENABLED=0
if [[ -n $LLAMA_MEMORY_RESERVE ]]; then
    [[ $LLAMA_MEMORY_RESERVE != *$'\n'* ]] || die "Invalid llama-memory-reserve list"
    split_csv "$LLAMA_MEMORY_RESERVE"
    LLAMA_RESERVATIONS=()
    for reserve in "${VALUES[@]}"; do
        [[ $reserve =~ ^[[:blank:]]*(0|[1-9][0-9]*)[[:blank:]]*$ ]] ||
            die "llama-memory-reserve entries must be nonnegative integers in MiB"
        LLAMA_RESERVATIONS+=("${BASH_REMATCH[1]}")
    done
else
    LLAMA_RESERVATIONS=("$(gpu_reservation_mib llama-bench)")
fi
for benchmark in "${BENCH_LIST[@]}"; do
    if [[ $benchmark = llama-bench ]]; then
        for reserve in "${LLAMA_RESERVATIONS[@]}"; do
            [[ $reserve = 0 ]] || GPU_RESERVATION_ENABLED=1
        done
        continue
    fi
    if [[ $(gpu_reservation_mib "$benchmark") != 0 ]]; then
        GPU_RESERVATION_ENABLED=1
        break
    fi
done

split_csv "$VLLM_BATCH_SIZES"; VLLM_BATCHES=("${VALUES[@]}")
unique "${VLLM_BATCHES[@]}"
for batch in "${VLLM_BATCHES[@]}"; do
    positive vllm-batch-size "$batch"
done
if ((!DRY_RUN)) && [[ ,$BENCHMARKS, == *,vllm,* ]]; then
    [[ -x $VLLM_DIR/.venv/bin/python && -f $VLLM_DIR/benchmarks/benchmark_uvm.py ]] ||
        die "vLLM requires .venv/bin/python and benchmarks/benchmark_uvm.py in $VLLM_DIR"
fi
[[ $OUT_DIR = /* ]] || OUT_DIR="$PWD/$OUT_DIR"
[[ -z $CRYSTAL_CACHE_DIR || $CRYSTAL_CACHE_DIR = /* ]] || CRYSTAL_CACHE_DIR="$PWD/$CRYSTAL_CACHE_DIR"
[[ $LLAMA_BIN = /* ]] || LLAMA_BIN="$PWD/$LLAMA_BIN"
if ((UVM_ABLATION)); then
    UVM_MODULE_LOADER=${UVM_MODULE_LOADER:-$BENCH_ROOT/../load_optimized_eviction_module.sh}
else
    [[ -z $BASE_UVM_MODULE_PATH ]] || die "Use --base-uvm-module with --uvm-ablation"
    UVM_MODULE_LOADER=${UVM_MODULE_LOADER:-$BENCH_ROOT/../scripts/load_sota.sh}
fi
if [[ -n $BASE_UVM_MODULE_PATH ]]; then
    [[ $BASE_UVM_MODULE_PATH = /* ]] || BASE_UVM_MODULE_PATH="$PWD/$BASE_UVM_MODULE_PATH"
    ((DRY_RUN)) || [[ -f $BASE_UVM_MODULE_PATH ]] || die "Stock UVM module missing: $BASE_UVM_MODULE_PATH"
fi
[[ $UVM_MODULE_LOADER = /* ]] || UVM_MODULE_LOADER="$PWD/$UVM_MODULE_LOADER"
UVM_MODULE_LOADER_DIR="$(dirname "$UVM_MODULE_LOADER")"
[[ -z $EMOGI_WORK_DIR || $EMOGI_WORK_DIR = /* ]] || EMOGI_WORK_DIR="$PWD/$EMOGI_WORK_DIR"
UVM_CONFIG_NAMES=()
UVM_CONFIG_ARGS=()
uvm_parameter() {
    case "$1" in
        threshold|uvm_perf_access_counter_threshold) echo uvm_perf_access_counter_threshold ;;
        prefetch_chunk_mb|uvm_cpu_preferred_prefetch_chunk_mb) echo uvm_cpu_preferred_prefetch_chunk_mb ;;
        batch_count|uvm_perf_eager_eviction_batch_count) echo uvm_perf_eager_eviction_batch_count ;;
        speculative_prefetch_limit_mb|uvm_perf_speculative_prefetch_limit_mb) echo uvm_perf_speculative_prefetch_limit_mb ;;
        speculative_prefetch_reserve_mb|uvm_perf_speculative_prefetch_reserve_mb) echo uvm_perf_speculative_prefetch_reserve_mb ;;
        vab_mode|uvm_perf_vab_mode) echo uvm_perf_vab_mode ;;
        vab_interval_ms|uvm_perf_vab_interval_ms) echo uvm_perf_vab_interval_ms ;;
        vab_min_residency_ms|uvm_perf_vab_min_residency_ms) echo uvm_perf_vab_min_residency_ms ;;
        high_watermark|uvm_perf_eager_eviction_high_watermark) echo uvm_perf_eager_eviction_high_watermark ;;
        low_watermark|uvm_perf_eager_eviction_low_watermark) echo uvm_perf_eager_eviction_low_watermark ;;
        *) die "Unknown UVM module override: $1" ;;
    esac
}
[[ -z $UVM_SWEEP_THRESHOLD ]] || UVM_SWEEPS+=("threshold=$UVM_SWEEP_THRESHOLD")
[[ -z $UVM_SWEEP_PREFETCH_CHUNK_MB ]] || UVM_SWEEPS+=("prefetch_chunk_mb=$UVM_SWEEP_PREFETCH_CHUNK_MB")
[[ -z $UVM_SWEEP_BATCH_COUNT ]] || UVM_SWEEPS+=("batch_count=$UVM_SWEEP_BATCH_COUNT")
[[ -z $UVM_SWEEP_HIGH_WATERMARK ]] || UVM_SWEEPS+=("high_watermark=$UVM_SWEEP_HIGH_WATERMARK")
[[ -z $UVM_SWEEP_LOW_WATERMARK ]] || UVM_SWEEPS+=("low_watermark=$UVM_SWEEP_LOW_WATERMARK")
[[ -z $UVM_MODULE_CONFIGS || ${#UVM_SWEEPS[@]} -eq 0 ]] ||
    die "Use either --uvm-module-configs or UVM sweep options"
case "$UVM_SWEEP_MODE" in
    cartesian|independent) ;;
    *) die "UVM sweep mode must be cartesian or independent" ;;
esac
if ((UVM_ABLATION)); then
    [[ -z $UVM_MODULE_CONFIGS && ${#UVM_SWEEPS[@]} -eq 0 ]] ||
        die "Use --uvm-ablation without named module configs or UVM sweeps"
    vab_linear_base=${uvm_perf_vab_eviction_linear_base:-}
    if [[ -z $vab_linear_base ]]; then
        ((DRY_RUN)) || die "Set uvm_perf_vab_eviction_linear_base to the verified GPU mapping"
    fi
    if [[ -n $BASE_UVM_MODULE_PATH ]]; then
        UVM_CONFIG_NAMES+=(base_uvm)
        UVM_CONFIG_ARGS+=("$(printf '%s\n' --base-uvm "$BASE_UVM_MODULE_PATH")")
    fi
    for profile in zero_copy prefetch base_eviction our_eviction; do
        prefetch_chunk_mb=${uvm_cpu_preferred_prefetch_chunk_mb:-16}
        oversubscription=0
        eager_eviction=0
        vab_mode=0
        profile_linear_base=0
        case "$profile" in
            zero_copy) prefetch_chunk_mb=0 ;;
            base_eviction) oversubscription=1 ;;
            our_eviction)
                oversubscription=1
                eager_eviction=1
                vab_mode=3
                profile_linear_base=${vab_linear_base:-0}
                ;;
        esac
        UVM_CONFIG_NAMES+=("$profile")
        UVM_CONFIG_ARGS+=("$(printf '%s\n' \
            "uvm_cpu_preferred_prefetch_chunk_mb=$prefetch_chunk_mb" \
            "uvm_global_oversubscription=$oversubscription" \
            "uvm_perf_eager_eviction_enable=$eager_eviction" \
            "uvm_perf_prefetch_replacement_enable=$eager_eviction" \
            "uvm_perf_vab_mode=$vab_mode" \
            "uvm_perf_vab_eviction_linear_base=$profile_linear_base" \
            uvm_perf_prefetch_enable=0)")
    done
fi
if [[ -n $UVM_MODULE_CONFIGS ]]; then
    [[ $UVM_MODULE_CONFIGS != ';'* && $UVM_MODULE_CONFIGS != *';' && $UVM_MODULE_CONFIGS != *';;'* ]] || die "Invalid UVM module config list"
    IFS=';' read -r -a UVM_CONFIG_SPECS <<< "$UVM_MODULE_CONFIGS"
    for spec in "${UVM_CONFIG_SPECS[@]}"; do
        [[ $spec = *:* ]] || die "UVM module config must be name:key=value,..."
        name=${spec%%:*}
        values=${spec#*:}
        [[ $name =~ ^[A-Za-z0-9_.-]+$ ]] || die "Invalid UVM module config name: $name"
        [[ -n $values && $values != ,* && $values != *, && $values != *,,* ]] || die "Invalid UVM module config: $spec"
        split_csv "$values"
        args=()
        for pair in "${VALUES[@]}"; do
            [[ $pair = *=* ]] || die "Invalid UVM module override: $pair"
            key=${pair%%=*}
            value=${pair#*=}
            nonnegative "UVM module override $key" "$value"
            key=$(uvm_parameter "$key")
            args+=("$key=$value")
        done
        UVM_CONFIG_NAMES+=("$name")
        UVM_CONFIG_ARGS+=("$(printf '%s\n' "${args[@]}")")
    done
    unique "${UVM_CONFIG_NAMES[@]}"
fi
if ((${#UVM_SWEEPS[@]})); then
    sweep_keys=()
    combinations=('')
    for axis in "${UVM_SWEEPS[@]}"; do
        [[ $axis = *=* ]] || die "UVM sweep must be KEY=LIST: $axis"
        key=$(uvm_parameter "${axis%%=*}")
        sweep_keys+=("$key")
        unique "${sweep_keys[@]}"
        split_csv "${axis#*=}"
        unique "${VALUES[@]}"
        for value in "${VALUES[@]}"; do
            nonnegative "UVM sweep $key" "$value"
        done

        if [[ $UVM_SWEEP_MODE = independent ]]; then
            for value in "${VALUES[@]}"; do
                UVM_CONFIG_NAMES+=("uvm$((${#UVM_CONFIG_NAMES[@]} + 1))")
                UVM_CONFIG_ARGS+=("$key=$value")
            done
            continue
        fi

        expanded=()
        for config in "${combinations[@]}"; do
            for value in "${VALUES[@]}"; do
                expanded+=("${config:+$config$'\n'}$key=$value")
            done
        done
        combinations=("${expanded[@]}")
    done
    if [[ $UVM_SWEEP_MODE = cartesian ]]; then
        for i in "${!combinations[@]}"; do
            UVM_CONFIG_NAMES+=("uvm$((i + 1))")
            UVM_CONFIG_ARGS+=("${combinations[$i]}")
        done
    fi
fi
TIMEOUT_BIN=''
if ((MAX_RUNTIME > 0 && !DRY_RUN)); then
    TIMEOUT_BIN=$(command -v timeout || command -v gtimeout || true)
    [[ -n $TIMEOUT_BIN ]] || die "Install GNU timeout or use --max-runtime 0"
fi
if ((!DRY_RUN)); then
    mkdir -p "$OUT_DIR"
    [[ -z $(ls -A "$OUT_DIR") ]] || die "Output directory must be empty: $OUT_DIR"
    printf 'benchmark\tvariant\tsize_or_model\trepeat\tstatus\texit_code\tlog\n' > "$OUT_DIR/summary.tsv"
    { date; hostname; declare -p BENCHMARKS SIZES CRYSTAL_SIZES CRYSTAL_SCALE_FACTORS CRYSTAL_PROFILE CONFIGS REPEATS MAX_RUNTIME MODELS LCONFIGS LLAMA_BIN JOBS KEEP_GOING EMOGI_DEGREE EMOGI_ITERATIONS EMOGI_ROOT EMOGI_TYPE EMOGI_WORK_DIR CQUERIES UVM_MODULE_LOADER UVM_CONFIG_NAMES UVM_CONFIG_ARGS
      printf 'llama_prompt=%s\nllama_gen=%s\nllama_ngl=%s\nllama_mmp=%s\n' "${P:-512}" "${N:-128}" "${NGL:-999}" "${MMP:-1}"
      printf 'gpu_reserve_mib=%s\n' "$GPU_RESERVE_MIB"
      printf 'gpu_reserve_by_benchmark=%s\n' "$GPU_RESERVE_BY_BENCHMARK"
      declare -p LLAMA_RESERVATIONS
      declare -p VLLM_BATCHES
      declare -p CRYSTAL_CACHE_DIR
      declare -p UVM_SWEEP_MODE
      env | LC_ALL=C sort | sed -n '/^\(CUDA_ARCH\|CUDA_DIR\|NVCC\|NVCCFLAGS\|NVCC_FLAGS\|NVCC_APPEND_FLAGS\|CXX\)=/p'
    } > "$OUT_DIR/config.txt"
fi
FAILED=0
CASE_NUMBER=0
SORT_ROOT="$BENCH_ROOT/final-project-bitonic-sorting"
print_command() {
    local workdir=$1; shift
    printf '  (cd %q &&' "$workdir"; printf ' %q' "$@"; printf ')\n'
}
GPU_RESERVE_BIN="$OUT_DIR/reserve_gpu_memory"
if ((GPU_RESERVATION_ENABLED)); then
    gpu_build=("${NVCC:-nvcc}" "$SCRIPT_DIR/reserve_gpu_memory.cu" -o "$GPU_RESERVE_BIN")
    print_command "$PWD" "${gpu_build[@]}"
    if ((!DRY_RUN)); then
        "${gpu_build[@]}" || die "Could not build GPU memory reservation helper"
    fi
fi

start_gpu_reservation() {
    local reserve_mib=$1 ready="$CASE_DIR/gpu_reservation.ready" deadline
    print_command "$PWD" "$GPU_RESERVE_BIN" "$reserve_mib" "$$"
    ((DRY_RUN)) && return 0
    print_command "$PWD" "$GPU_RESERVE_BIN" "$reserve_mib" "$$" >> "$LOG"
    "$GPU_RESERVE_BIN" "$reserve_mib" "$$" > "$ready" 2>> "$LOG" &
    GPU_RESERVE_PID=$!
    deadline=$((SECONDS + 60))
    while kill -0 "$GPU_RESERVE_PID" 2>/dev/null; do
        [[ ! -s $ready ]] || return 0
        ((SECONDS < deadline)) || break
        sleep 0.1
    done
    printf 'GPU memory reservation did not become ready\n' >> "$LOG"
    return 1
}

command_step() {
    local workdir=$1 phase=$2; shift 2
    print_command "$workdir" "$@"
    ((DRY_RUN)) && return 0
    print_command "$workdir" "$@" >> "$LOG"
    if [[ $phase = run && -n $TIMEOUT_BIN ]]; then
        (cd "$workdir" && "$TIMEOUT_BIN" --signal=TERM --kill-after=30s "${MAX_RUNTIME}s" "$@") >> "$LOG" 2>&1
    else
        (cd "$workdir" && "$@") >> "$LOG" 2>&1
    fi
}
crystal_cache_for_size() {
    local size=$1 cache_root=${CRYSTAL_CACHE_DIR:-$OUT_DIR/crystal_data}
    [[ $size = sf* ]] || size="${size}GiB"
    printf '%s/%s\n' "$cache_root" "$size"
}

cleanup_crystal_size() {
    local size=$1
    if ((DRY_RUN)) || [[ -n $CRYSTAL_CACHE_DIR ]]; then
        return 0
    fi
    local data_dir
    data_dir="$(crystal_cache_for_size "$size")/columnar"
    if [[ -d $data_dir ]]; then
        rm -rf -- "$data_dir"
        echo "  removed Crystal columnar data for ${size}GiB"
    fi
}
run_case() {
    local b=$1 v=$2 size=$3 rep=$4 uvm_config_name=${5:-} uvm_config_arg_string=${6:-} rc=0 status=ok option flags emogi_variant
    CASE_NUMBER=$((CASE_NUMBER + 1))
    local case_variant=$v reserve_mib=${7:-} reserve_suffix=
    [[ -z $uvm_config_name ]] || case_variant="${v}_${uvm_config_name}"
    if [[ $b = llama-bench && -n $LLAMA_MEMORY_RESERVE ]]; then
        reserve_suffix="_reserve${reserve_mib}MiB"
    fi
    CASE_DIR="$OUT_DIR/$(printf '%05d' "$CASE_NUMBER")_${b}_${case_variant}${reserve_suffix}_run${rep}"
    LOG="$CASE_DIR/run.log"
    [[ -n $reserve_mib ]] || reserve_mib=$(gpu_reservation_mib "$b")
    echo "[$b][$case_variant] size/model=$size repeat=$rep reserve_mib=$reserve_mib"
    if ((!DRY_RUN)); then mkdir -p "$CASE_DIR"; fi
    if [[ -n $uvm_config_name ]]; then
        local loader_args=()
        while IFS= read -r arg; do loader_args+=("$arg"); done <<< "$uvm_config_arg_string"
        command_step "$UVM_MODULE_LOADER_DIR" setup bash "$UVM_MODULE_LOADER" "${loader_args[@]}" || rc=$?
    fi
    local benchmark_step=$b
    if ((rc != 0)); then
        benchmark_step=reload_failed
    elif [[ $reserve_mib != 0 ]]; then
        start_gpu_reservation "$reserve_mib" || { rc=$?; benchmark_step=reservation_failed; }
    fi
    case "$benchmark_step" in
        reload_failed|reservation_failed) status=$benchmark_step ;;
        cnn|kmeans|pathfinder|gramschm)
            # The child already times individual GPU executions. It may exit
            # zero after errors, so inspect its machine-readable summary too.
            if ((rc == 0)); then
                command_step "$BENCH_ROOT/UVM_benchmark_Extended" child bash scripts/run_uvm_benchmarks.sh \
                    --benchmarks "$b" --gb-sizes "$size" --feature-configs "$v" \
                    --repeats 1 --out-dir "$CASE_DIR/uvm" --max-runtime "$MAX_RUNTIME" || rc=$?
            fi
            if ((!DRY_RUN)); then
                if [[ -f $CASE_DIR/uvm/summary.tsv ]]; then
                    local child_status
                    child_status=$(awk -F '\t' 'NR==2 {print $5}' "$CASE_DIR/uvm/summary.tsv")
                    case "$child_status" in
                        compile_failed|run_failed|timeout) status=$child_status; ((rc != 0)) || rc=1 ;;
                    esac
                fi
                if ((rc == 0)); then
                    if ! awk -F '\t' 'NR>1 {n++; if ($5 != "ok") bad=1} END {exit (n != 1 || bad)}' "$CASE_DIR/uvm/summary.tsv"; then rc=1; fi
                fi
            fi
            ;;
        bitonic_sort)
            # run_bitonic.sh's Makefile PREF/ADVISE variables are unused and
            # hybrid_gpu.cu hard-codes both macros. Fix only a build copy.
            local work="$CASE_DIR/source"
            if ((!DRY_RUN)); then
                mkdir -p "$work"
                cp -R "$SORT_ROOT/src" "$SORT_ROOT/include" "$SORT_ROOT/Makefile" "$work/" || rc=$?
                if ((rc == 0)); then
                    sed '/^[[:space:]]*#define[[:space:]][[:space:]]*ADVISE[[:space:]]*$/d; /^[[:space:]]*#define[[:space:]][[:space:]]*PREF[[:space:]]*$/d' \
                        "$SORT_ROOT/src/gpu/hybrid_gpu.cu" > "$work/src/gpu/hybrid_gpu.cu" || rc=$?
                fi
            fi
            flags='-UADVISE -UPREF'
            case "$v" in memadvise) flags="$flags -DADVISE" ;; pref) flags="$flags -DPREF" ;; both) flags="$flags -DADVISE -DPREF" ;; esac
            # Let nvcc find its own CUDA runtime; the upstream Makefile
            # hard-codes a library path that may belong to another toolkit.
            if ((rc == 0)); then
                command_step "$work" build env "NVCC_APPEND_FLAGS=${NVCC_APPEND_FLAGS:-} $flags" make -j"$JOBS" "NVCC=${NVCC:-nvcc}" LDFLAGS= || rc=$?
            fi
            if ((rc != 0)); then status=compile_failed
            else command_step "$work" run ./sort "$size" gpu unified || rc=$?; fi
            ;;
        thrust_sort)
            case "$v" in none) option=TBN ;; memadvise) option=memAdvise ;; pref) option=Prefetch ;; both) option=memAdvisePrefetch ;; esac
            local thrust_src="$CASE_DIR/thrust_baseline.cu"
            if ((!DRY_RUN)); then
                # Thrust radix sort is out-of-place, so the benchmark divides
                # requested bytes by 2*sizeof(uint32_t) before allocating input
                # elements. Report the logical requested footprint, not only
                # the input-array bytes, so logs match the selected case size.
                sed 's/sz \* sizeof(uint32_t)/sz * sizeof(uint32_t) * 2/' \
                    "$SORT_ROOT/src/tests/access_paterns/scattered_access/$option/thrust_baseline.cu" \
                    > "$thrust_src" || rc=$?
            else
                thrust_src="$SORT_ROOT/src/tests/access_paterns/scattered_access/$option/thrust_baseline.cu"
            fi
            local extra=()
            read -r -a extra <<< "${NVCC_FLAGS:-}"
            if ((rc == 0)); then
                command_step "$SORT_ROOT" build "${NVCC:-nvcc}" -O3 -std=c++14 --expt-extended-lambda \
                    "-I$SORT_ROOT/include" "-I$SORT_ROOT/src/tests/access_paterns" "${extra[@]}" \
                    "$thrust_src" -o "$CASE_DIR/thrust" || rc=$?
            fi
            if ((rc != 0)); then status=compile_failed
            else command_step "$CASE_DIR" run "$CASE_DIR/thrust" "$size" || rc=$?; fi
            ;;
        emogi)
            case "$v" in none) emogi_variant=none ;; memadvise) emogi_variant=advise ;; pref) emogi_variant=pref ;; both) emogi_variant=pref_advise ;; esac
            command_step "$CASE_DIR" run bash "$BENCH_ROOT/EMOGI/run_bfs.sh" \
                --sizes "$size" --variants "$emogi_variant" --degree "$EMOGI_DEGREE" \
                --iterations "$EMOGI_ITERATIONS" --root "$EMOGI_ROOT" --type "$EMOGI_TYPE" \
                --work-dir "${EMOGI_WORK_DIR:-$CASE_DIR}" || rc=$?
            ;;
        crystal)
            local work="$CASE_DIR/source" query
            if ((!DRY_RUN)); then CRYSTAL_CASE_WORK=$work; fi
            local crystal_size_args=(--gib "$size") crystal_cache
            crystal_cache=$(crystal_cache_for_size "$size")
            if [[ $size = sf* ]]; then
                crystal_size_args=(--scale-factor "${size#sf}")
            fi
            command_step "$BENCH_ROOT" prepare python3 "$BENCH_ROOT/scripts/prepare_crystal.py" \
                --source "$BENCH_ROOT/crystal" --cache "$crystal_cache" \
                --work "$work" "${crystal_size_args[@]}" --variant "$v" --jobs "$JOBS" || rc=$?
            if ((rc != 0)); then status=data_failed
            else
                local targets=()
                for query in "${CQUERIES[@]}"; do targets+=("bin/ssb/$query"); done
                command_step "$work" build make -j"$JOBS" "NVCC=${NVCC:-nvcc}" "${targets[@]}" || rc=$?
                if ((rc != 0)); then status=compile_failed
                else
                    local crystal_profile_args=()
                    ((CRYSTAL_PROFILE == 0)) || crystal_profile_args+=(--profile)
                    for query in "${CQUERIES[@]}"; do
                        command_step "$work" run "./bin/ssb/$query" --t=1 "${crystal_profile_args[@]}" || { rc=$?; break; }
                    done
                fi
            fi
            ;;
        vllm)
            command_step "$VLLM_DIR" run .venv/bin/python benchmarks/benchmark_uvm.py \
                --model Qwen/Qwen2.5-3B-Instruct \
                --allocator managed --kv-cache-gib 12 --require-oversubscription \
                --num-prompts 32 --batch-size "${size#batch}" \
                --input-tokens 10240 --output-tokens 256 --repeats 1 \
                --output "$CASE_DIR/result.json" || rc=$?
            if ((rc == 0 && !DRY_RUN)) && [[ ! -s $CASE_DIR/result.json ]]; then
                printf 'vLLM did not write result.json\n' >> "$LOG"
                rc=1
            fi
            ;;
        llama-bench)
            local settings=()
            case "$v" in
                managed) settings=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=1) ;;
                prefetch) settings=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_MANAGED_PREFETCH=1) ;;
                advise) settings=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_MANAGED_ADVISE=1) ;;
                all) settings=(GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 GGML_CUDA_MANAGED_PREFETCH=1 GGML_CUDA_MANAGED_ADVISE=1) ;;
            esac
            # Redirect stdout inside bash so command_step retains stderr in log.
            if ((rc == 0)); then
                command_step "$BENCH_ROOT/llama.cpp" run env -u GGML_CUDA_ENABLE_UNIFIED_MEMORY \
                    -u GGML_CUDA_MANAGED_PREFETCH -u GGML_CUDA_MANAGED_ADVISE \
                    "LLAMA_CACHE=$LLAMA_CACHE_DIR" "${settings[@]}" \
                    bash -c 'result=$1; shift; exec "$@" > "$result"' bash "$CASE_DIR/result.jsonl" \
                    "$LLAMA_BIN" -hf "$size" -ngl "${NGL:-999}" -p "${P:-512}" -n "${N:-128}" \
                    -r 1 -mmp "${MMP:-1}" --no-warmup -o jsonl || rc=$?
            fi
            ;;
    esac
    if [[ -n $GPU_RESERVE_PID ]] && ! kill -0 "$GPU_RESERVE_PID" 2>/dev/null && ((rc == 0)); then
        printf 'GPU memory reservation ended during the benchmark\n' >> "$LOG"
        status=reservation_failed
        rc=1
    fi
    if ((UVM_ABLATION && !DRY_RUN)) && [[ $uvm_config_name != base_uvm && $benchmark_step = "$b" ]]; then
        local prefetch_bytes=/sys/module/nvidia_uvm/parameters/uvm_cpu_preferred_prefetched_bytes
        if [[ -r $prefetch_bytes ]]; then
            printf 'uvm_cpu_preferred_prefetched_bytes_after_case=%s\n' "$(cat "$prefetch_bytes")" >> "$LOG"
        fi
    fi
    stop_gpu_reservation
    if ! cleanup_crystal_work; then
        printf 'Could not remove Crystal build copy: %s\n' "$CRYSTAL_CASE_WORK" >&2
        if ((rc == 0)); then
            status=cleanup_failed
            rc=1
        fi
    fi
    if ((rc != 0)); then
        FAILED=1
        [[ $status != ok ]] || status=run_failed
        if [[ $rc = 124 || $rc = 137 ]]; then status=timeout_or_killed; fi
    fi
    if ((!DRY_RUN)); then
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$b" "$case_variant" "$size" "$rep" "$status" "$rc" "$LOG" >> "$OUT_DIR/summary.tsv"
    fi
    if ((DRY_RUN)); then echo '  status=planned'; else echo "  status=$status"; fi
    if ((rc != 0 && !KEEP_GOING)); then
        [[ $b != crystal ]] || cleanup_crystal_size "$size"
        echo "Results: $OUT_DIR"
        exit 1
    fi
}
run_repeats() {
    local b=$1 v=$2 size=$3 reserve_mib=${4:-} rep i
    if ((${#UVM_CONFIG_NAMES[@]} > 0)); then
        for i in "${!UVM_CONFIG_NAMES[@]}"; do
            for ((rep=1; rep<=REPEATS; rep++)); do
                run_case "$b" "$v" "$size" "$rep" "${UVM_CONFIG_NAMES[$i]}" "${UVM_CONFIG_ARGS[$i]}" "$reserve_mib"
            done
        done
    else
        for ((rep=1; rep<=REPEATS; rep++)); do
            run_case "$b" "$v" "$size" "$rep" "" "" "$reserve_mib"
        done
    fi
}

for b in "${BENCH_LIST[@]}"; do
    if [[ $b = vllm ]]; then
        for batch in "${VLLM_BATCHES[@]}"; do
            run_repeats "$b" managed "batch$batch"
        done
    elif [[ $b = llama-bench ]]; then
        for model in "${MODELS[@]}"; do
            # Keep this model only for the duration of its variants/repeats.
            # Using OUT_DIR avoids accidentally placing a huge model in tmpfs-backed /tmp.
            if ((DRY_RUN)); then
                LLAMA_CACHE_DIR="$OUT_DIR/.llama-cache.DRYRUN"
            else
                LLAMA_CACHE_DIR=$(mktemp -d "$OUT_DIR/.llama-cache.XXXXXX")
                echo "Temporary llama cache: $LLAMA_CACHE_DIR"
            fi

            for reserve in "${LLAMA_RESERVATIONS[@]}"; do
                for v in "${LCONFIGS[@]}"; do
                    run_repeats "$b" "$v" "$model" "$reserve"
                done
            done

            cleanup_llama_cache
        done
    else
        sizes_for_b=("${SIZES[@]}")
        [[ $b != crystal ]] || sizes_for_b=("${CRYSTAL_SIZES[@]}")
        for size in "${sizes_for_b[@]}"; do
            for v in "${CONFIGS[@]}"; do
                run_repeats "$b" "$v" "$size"
            done
            [[ $b != crystal ]] || cleanup_crystal_size "$size"
        done
    fi
done
echo "Results: $OUT_DIR"
exit "$FAILED"

