#!/bin/bash
for batch in 24; do
  .venv/bin/python benchmarks/benchmark_uvm.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --allocator managed --kv-cache-gib 12 \
    --require-oversubscription  \
    --num-prompts 32 --batch-size "$batch" \
    --input-tokens 10240 --output-tokens 256 \
    --repeats 3 \
    --output "results/ember-adaptive/kv-ariadne-batch-${batch}.json"
done
