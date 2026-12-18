#!/usr/bin/env bash
set -euo pipefail
BENCH_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$BENCH_ROOT"
PYTHON="${PYTHON:-$BENCH_ROOT/.venv/bin/python}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-backend:native,expandable_segments:False}"
args=(
  --model "${MODEL:-Qwen/Qwen2.5-3B-Instruct}"
  --revision "${MODEL_REVISION:-main}"
  --backends "${BACKENDS:-${BACKEND:-vllm}}"
  --mode "${BENCHMARK_MODE:-performance}"
  --kv-cache-gib "${KV_CACHE_GIB:-12}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.92}"
  --cpu-offload-gib "${CPU_OFFLOAD_GIB:-12}"
  --block-size "${BLOCK_SIZE:-32}"
  --batch-sizes "${BATCH_SIZES:-1,2,4,8,16,24,32}"
  --context-lengths "${CONTEXT_LENGTHS:-4096,8192,16384,32768}"
  --output-lengths "${OUTPUT_LENGTHS:-256}"
  --needle-depths "${NEEDLE_DEPTHS:-0,10,20,30,40,50,60,70,80,90,100}"
  --num-prompts "${NUM_PROMPTS:-32}" --repeats "${REPEATS:-3}"
  --seed "${SEED:-42}" --tasks "${LONG_BENCH_TASKS:-narrativeqa,qasper,hotpotqa,gov_report,qmsum,multi_news,repobench-p,passage_retrieval_en}"
  --request-rate "${REQUEST_RATE:-inf}" --timeout "${TIMEOUT:-3600}"
  --cache-state "${CACHE_STATE:-cold}"
  --prefix-count "${PREFIX_COUNT:-0}"
  --prefix-reuse-probability "${PREFIX_REUSE_PROBABILITY:-0.8}"
  --locality "${LOCALITY:-sequential}"
)
[[ -z "${ALLOCATOR:-}" ]] || args+=(--allocator "$ALLOCATOR")
[[ -z "${ALLOCATOR_LIBRARY:-}" ]] || args+=(--library "$ALLOCATOR_LIBRARY")
[[ -z "${OUTPUT_DIR:-}" ]] || args+=(--output-dir "$OUTPUT_DIR")
[[ -z "${WORKLOAD_DIR:-}" ]] || args+=(--workload-dir "$WORKLOAD_DIR")
[[ -z "${MAX_CONCURRENCY:-}" ]] || args+=(--max-concurrency "$MAX_CONCURRENCY")
[[ -z "${HAYSTACK:-}" ]] || args+=(--haystack "$HAYSTACK")
[[ -z "${DATA_DIR:-}" ]] || args+=(--data-dir "$DATA_DIR")
[[ -z "${RULER_DATA:-}" ]] || args+=(--ruler-data "$RULER_DATA")
[[ "${LONG_BENCH_E:-0}" != 1 ]] || args+=(--extended)
[[ "${IGNORE_EOS:-1}" != 0 ]] || args+=(--no-ignore-eos)
[[ "${CHAT:-1}" != 0 ]] || args+=(--no-chat)
[[ "${PREPARE_ONLY:-0}" != 1 ]] || args+=(--prepare-only)

[[ -z "${ATTENTION_BACKEND:-}" ]] || args+=(--attention-backend "$ATTENTION_BACKEND")
[[ "${FLASHINFER_AUTOTUNE:-1}" != 0 ]] || args+=(--disable-flashinfer-autotune)
