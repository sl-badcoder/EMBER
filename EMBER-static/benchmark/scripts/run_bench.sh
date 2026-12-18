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
DRY_RUN=0
LLAMA_BIN=${BENCH_BIN:-$BENCH_ROOT/llama.cpp/build/bin/llama-bench}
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

# Also clean up if the script exits early or is interrupted.
trap cleanup_llama_cache EXIT

EMOGI_DEGREE=16
EMOGI_ITERATIONS=1
EMOGI_ROOT=0
EMOGI_TYPE=2
EMOGI_WORK_DIR=
CRYSTAL_QUERIES=all
CRYSTAL_PROFILE=0
CRYSTAL_SCALE_FACTORS=${CRYSTAL_SCALE_FACTORS:-}
UVM_MODULE_LOADER=${UVM_MODULE_LOADER:-$BENCH_ROOT/../scripts/load_optimized_eviction_module.sh}
UVM_MODULE_CONFIGS=${UVM_MODULE_CONFIGS:-}
UVM_SWEEP_THRESHOLD=${UVM_SWEEP_THRESHOLD:-}
UVM_SWEEP_PREFETCH_CHUNK_MB=${UVM_SWEEP_PREFETCH_CHUNK_MB:-}
UVM_SWEEP_BATCH_COUNT=${UVM_SWEEP_BATCH_COUNT:-}
UVM_SWEEP_HIGH_WATERMARK=${UVM_SWEEP_HIGH_WATERMARK:-}
UVM_SWEEP_LOW_WATERMARK=${UVM_SWEEP_LOW_WATERMARK:-}
usage() {
    cat <<'EOF'
Usage: benchmark/scripts/run_bench.sh [options]
Runs cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,crystal,llama-bench.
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
  --llama-mmp 0|1            Memory mapping (MMP env, default: 1)
  --crystal-queries LIST    all (default), or comma-separated q11..q43
  --crystal-profile         Enable per-column and per-kernel Crystal profiling
                            Crystal sizes target columnar LINEORDER GiB, rounded
                            to integer SSB scale factors; data reused per size
  --crystal-scale-factors LIST
                            Comma-separated exact SSB scale factors for Crystal.
                            Overrides --sizes for Crystal only; useful for
                            reproducing historical SF-keyed runs.
  --uvm-module-loader PATH   Loader used with --uvm-module-configs
                            Default: scripts/load_optimized_eviction_module.sh
  --uvm-module-configs LIST  Semicolon-separated UVM module configs for UVM
                            benchmarks only. Each item is name:key=value,...
                            Keys: threshold,prefetch_chunk_mb,batch_count,
                            high_watermark,low_watermark. Full module parameter
                            names are also accepted. Empty means do not reload.
  --uvm-threshold LIST       Sweep access counter threshold values
  --uvm-prefetch-chunk-mb LIST
                            Sweep CPU preferred prefetch chunk MiB values
  --uvm-batch-count LIST     Sweep eager eviction batch count values
  --uvm-high-watermark LIST  Sweep eager eviction high watermark values
  --uvm-low-watermark LIST   Sweep eager eviction low watermark values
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
        --llama-models) LLAMA_MODELS=$2 ;;
        --llama-variants) LLAMA_VARIANTS=$2 ;;
        --llama-bin) LLAMA_BIN=$2 ;;
        --llama-prompt) P=$2 ;;
        --llama-gen) N=$2 ;;
        --llama-ngl) NGL=$2 ;;
        --llama-mmp) MMP=$2 ;;
        --crystal-queries) CRYSTAL_QUERIES=$2 ;;
        --crystal-scale-factors) CRYSTAL_SCALE_FACTORS=$2 ;;
        --uvm-module-loader) UVM_MODULE_LOADER=$2 ;;
        --uvm-module-configs) UVM_MODULE_CONFIGS=$2 ;;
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
positive emogi-degree "$EMOGI_DEGREE"; positive emogi-iterations "$EMOGI_ITERATIONS"
nonnegative emogi-root "$EMOGI_ROOT"
[[ $EMOGI_TYPE =~ ^[012]$ ]] || die "Invalid EMOGI type"
[[ $KEEP_GOING =~ ^[01]$ ]] || die "KEEP_GOING must be 0 or 1"
nonnegative llama-prompt "${P:-512}"; nonnegative llama-gen "${N:-128}"
nonnegative llama-ngl "${NGL:-999}"
[[ ${MMP:-1} =~ ^[01]$ ]] || die "llama-mmp must be 0 or 1"
[[ $BENCHMARKS != all ]] || BENCHMARKS=cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,crystal,llama-bench
split_csv "$BENCHMARKS"; BENCH_LIST=("${VALUES[@]}")
for b in "${BENCH_LIST[@]}"; do
    case "$b" in cnn|kmeans|pathfinder|gramschm|bitonic_sort|thrust_sort|emogi|crystal|llama-bench) ;;
        *) die "Unknown benchmark: $b" ;; esac
done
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
[[ $OUT_DIR = /* ]] || OUT_DIR="$PWD/$OUT_DIR"
[[ $LLAMA_BIN = /* ]] || LLAMA_BIN="$PWD/$LLAMA_BIN"
[[ $UVM_MODULE_LOADER = /* ]] || UVM_MODULE_LOADER="$PWD/$UVM_MODULE_LOADER"
UVM_MODULE_LOADER_DIR="$(dirname "$UVM_MODULE_LOADER")"
[[ -z $EMOGI_WORK_DIR || $EMOGI_WORK_DIR = /* ]] || EMOGI_WORK_DIR="$PWD/$EMOGI_WORK_DIR"
UVM_CONFIG_NAMES=()
UVM_CONFIG_ARGS=()
UVM_SWEEP_ENABLED=0
[[ -z $UVM_SWEEP_THRESHOLD && -z $UVM_SWEEP_PREFETCH_CHUNK_MB && -z $UVM_SWEEP_BATCH_COUNT && -z $UVM_SWEEP_HIGH_WATERMARK && -z $UVM_SWEEP_LOW_WATERMARK ]] || UVM_SWEEP_ENABLED=1
((!UVM_SWEEP_ENABLED || ${#UVM_MODULE_CONFIGS} == 0)) || die "Use either --uvm-module-configs or UVM sweep options, not both"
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
            case "$key" in
                threshold) key=uvm_perf_access_counter_threshold ;;
                prefetch_chunk_mb) key=uvm_cpu_preferred_prefetch_chunk_mb ;;
                batch_count) key=uvm_perf_eager_eviction_batch_count ;;
                high_watermark) key=uvm_perf_eager_eviction_high_watermark ;;
                low_watermark) key=uvm_perf_eager_eviction_low_watermark ;;
            esac
            case "$key" in
                uvm_perf_access_counter_threshold|uvm_cpu_preferred_prefetch_chunk_mb|\
                uvm_perf_eager_eviction_batch_count|uvm_perf_eager_eviction_high_watermark|\
                uvm_perf_eager_eviction_low_watermark) ;;
                *) die "Unknown UVM module override: $key" ;;
            esac
            args+=("$key=$value")
        done
        UVM_CONFIG_NAMES+=("$name")
        UVM_CONFIG_ARGS+=("$(printf '%s\n' "${args[@]}")")
    done
    unique "${UVM_CONFIG_NAMES[@]}"
fi
if ((UVM_SWEEP_ENABLED)); then
    uvmt_values=('')
    uvmc_values=('')
    uvmb_values=('')
    uvmh_values=('')
    uvml_values=('')
    if [[ -n $UVM_SWEEP_THRESHOLD ]]; then split_csv "$UVM_SWEEP_THRESHOLD"; uvmt_values=("${VALUES[@]}"); fi
    if [[ -n $UVM_SWEEP_PREFETCH_CHUNK_MB ]]; then split_csv "$UVM_SWEEP_PREFETCH_CHUNK_MB"; uvmc_values=("${VALUES[@]}"); fi
    if [[ -n $UVM_SWEEP_BATCH_COUNT ]]; then split_csv "$UVM_SWEEP_BATCH_COUNT"; uvmb_values=("${VALUES[@]}"); fi
    if [[ -n $UVM_SWEEP_HIGH_WATERMARK ]]; then split_csv "$UVM_SWEEP_HIGH_WATERMARK"; uvmh_values=("${VALUES[@]}"); fi
    if [[ -n $UVM_SWEEP_LOW_WATERMARK ]]; then split_csv "$UVM_SWEEP_LOW_WATERMARK"; uvml_values=("${VALUES[@]}"); fi
    for value in "${uvmt_values[@]}"; do [[ -z $value ]] || nonnegative uvm-threshold "$value"; done
    for value in "${uvmc_values[@]}"; do [[ -z $value ]] || nonnegative uvm-prefetch-chunk-mb "$value"; done
    for value in "${uvmb_values[@]}"; do [[ -z $value ]] || nonnegative uvm-batch-count "$value"; done
    for value in "${uvmh_values[@]}"; do [[ -z $value ]] || nonnegative uvm-high-watermark "$value"; done
    for value in "${uvml_values[@]}"; do [[ -z $value ]] || nonnegative uvm-low-watermark "$value"; done
    for uvmt in "${uvmt_values[@]}"; do
        for uvmc in "${uvmc_values[@]}"; do
            for uvmb in "${uvmb_values[@]}"; do
                for uvmh in "${uvmh_values[@]}"; do
                    for uvml in "${uvml_values[@]}"; do
                        args=()
                        name_parts=()
                        if [[ -n $uvmt ]]; then args+=("uvm_perf_access_counter_threshold=$uvmt"); name_parts+=("threshold$uvmt"); fi
                        if [[ -n $uvmc ]]; then args+=("uvm_cpu_preferred_prefetch_chunk_mb=$uvmc"); name_parts+=("chunk${uvmc}mb"); fi
                        if [[ -n $uvmb ]]; then args+=("uvm_perf_eager_eviction_batch_count=$uvmb"); name_parts+=("batch$uvmb"); fi
                        if [[ -n $uvmh ]]; then args+=("uvm_perf_eager_eviction_high_watermark=$uvmh"); name_parts+=("high$uvmh"); fi
                        if [[ -n $uvml ]]; then args+=("uvm_perf_eager_eviction_low_watermark=$uvml"); name_parts+=("low$uvml"); fi
                        name=$(IFS=_; printf '%s' "${name_parts[*]}")
                        UVM_CONFIG_NAMES+=("$name")
                        UVM_CONFIG_ARGS+=("$(printf '%s\n' "${args[@]}")")
                    done
                done
            done
        done
    done
    unique "${UVM_CONFIG_NAMES[@]}"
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
cleanup_crystal_size() {
    local size=$1
    ((!DRY_RUN)) || return 0
    local data_dir="$OUT_DIR/crystal_data/${size}/columnar"
    [[ $size = sf* ]] || data_dir="$OUT_DIR/crystal_data/${size}GiB/columnar"
    if [[ -d $data_dir ]]; then
        rm -rf -- "$data_dir"
        echo "  removed Crystal columnar data for ${size}GiB"
    fi
}
run_case() {
    local b=$1 v=$2 size=$3 rep=$4 uvm_config_name=${5:-} uvm_config_arg_string=${6:-} rc=0 status=ok option flags emogi_variant
    CASE_NUMBER=$((CASE_NUMBER + 1))
    local case_variant=$v
    [[ -z $uvm_config_name ]] || case_variant="${v}_${uvm_config_name}"
    CASE_DIR="$OUT_DIR/$(printf '%05d' "$CASE_NUMBER")_${b}_${case_variant}_run${rep}"
    LOG="$CASE_DIR/run.log"
    echo "[$b][$case_variant] size/model=$size repeat=$rep"
    if ((!DRY_RUN)); then mkdir -p "$CASE_DIR"; fi
    if [[ -n $uvm_config_name ]]; then
        local loader_args=()
        while IFS= read -r arg; do loader_args+=("$arg"); done <<< "$uvm_config_arg_string"
        command_step "$UVM_MODULE_LOADER_DIR" setup bash "$UVM_MODULE_LOADER" "${loader_args[@]}" || rc=$?
    fi
    case "$b" in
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
            local crystal_size_args=(--gib "$size") crystal_cache="$OUT_DIR/crystal_data/${size}GiB"
            if [[ $size = sf* ]]; then
                crystal_size_args=(--scale-factor "${size#sf}")
                crystal_cache="$OUT_DIR/crystal_data/$size"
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
for b in "${BENCH_LIST[@]}"; do
    if [[ $b = llama-bench ]]; then
        for model in "${MODELS[@]}"; do
            # Keep this model only for the duration of its variants/repeats.
            # Using OUT_DIR avoids accidentally placing a huge model in tmpfs-backed /tmp.
            if ((DRY_RUN)); then
                LLAMA_CACHE_DIR="$OUT_DIR/.llama-cache.DRYRUN"
            else
                LLAMA_CACHE_DIR=$(mktemp -d "$OUT_DIR/.llama-cache.XXXXXX")
                echo "Temporary llama cache: $LLAMA_CACHE_DIR"
            fi

            for v in "${LCONFIGS[@]}"; do
                if ((${#UVM_CONFIG_NAMES[@]} > 0)); then
                    for i in "${!UVM_CONFIG_NAMES[@]}"; do
                        for ((rep=1; rep<=REPEATS; rep++)); do run_case "$b" "$v" "$model" "$rep" "${UVM_CONFIG_NAMES[$i]}" "${UVM_CONFIG_ARGS[$i]}"; done
                    done
                else
                    for ((rep=1; rep<=REPEATS; rep++)); do run_case "$b" "$v" "$model" "$rep"; done
                fi
            done

            cleanup_llama_cache
        done
    else
        sizes_for_b=("${SIZES[@]}")
        [[ $b != crystal ]] || sizes_for_b=("${CRYSTAL_SIZES[@]}")
        for size in "${sizes_for_b[@]}"; do
            for v in "${CONFIGS[@]}"; do
                if ((${#UVM_CONFIG_NAMES[@]} > 0)); then
                    for i in "${!UVM_CONFIG_NAMES[@]}"; do
                        for ((rep=1; rep<=REPEATS; rep++)); do run_case "$b" "$v" "$size" "$rep" "${UVM_CONFIG_NAMES[$i]}" "${UVM_CONFIG_ARGS[$i]}"; done
                    done
                else
                    for ((rep=1; rep<=REPEATS; rep++)); do run_case "$b" "$v" "$size" "$rep"; done
                fi
            done
            [[ $b != crystal ]] || cleanup_crystal_size "$size"
        done
    fi
done
echo "Results: $OUT_DIR"
exit "$FAILED"
