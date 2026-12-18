#!/bin/bash
set -euo pipefail

module_path=${UVM_MODULE_PATH:-kernel-open/nvidia-uvm.ko}

# Override these defaults through the environment or with name=value arguments.
uvm_perf_access_counter_threshold=${uvm_perf_access_counter_threshold:-256}
uvm_cpu_preferred_prefetch_chunk_mb=${uvm_cpu_preferred_prefetch_chunk_mb:-16}
uvm_perf_speculative_prefetch_limit_mb=${uvm_perf_speculative_prefetch_limit_mb:-32}
uvm_perf_speculative_prefetch_reserve_mb=${uvm_perf_speculative_prefetch_reserve_mb:-64}
uvm_perf_eager_eviction_batch_count=${uvm_perf_eager_eviction_batch_count:-8}
uvm_perf_vab_mode=${uvm_perf_vab_mode:-3}
uvm_perf_vab_interval_ms=${uvm_perf_vab_interval_ms:-400}
uvm_perf_vab_min_residency_ms=${uvm_perf_vab_min_residency_ms:-400}
uvm_global_oversubscription=${uvm_global_oversubscription:-1}
uvm_perf_eager_eviction_enable=${uvm_perf_eager_eviction_enable:-1}
uvm_perf_prefetch_replacement_enable=${uvm_perf_prefetch_replacement_enable:-1}
uvm_perf_vab_eviction_linear_base=${uvm_perf_vab_eviction_linear_base:-0}

for override in "$@"; do
    case "$override" in
        uvm_perf_access_counter_threshold=*|\
        uvm_cpu_preferred_prefetch_chunk_mb=*|\
        uvm_perf_speculative_prefetch_limit_mb=*|\
        uvm_perf_speculative_prefetch_reserve_mb=*|\
        uvm_perf_eager_eviction_batch_count=*|\
        uvm_perf_vab_mode=*|\
        uvm_perf_vab_interval_ms=*|\
        uvm_perf_vab_min_residency_ms=*|\
        uvm_global_oversubscription=*|\
        uvm_perf_eager_eviction_enable=*|\
        uvm_perf_prefetch_replacement_enable=*|\
        uvm_perf_vab_eviction_linear_base=*|\
        uvm_perf_prefetch_enable=*)
            printf -v "${override%%=*}" '%s' "${override#*=}"
            ;;
        *)
            printf 'Unknown override: %s\n' "$override" >&2
            exit 2
            ;;
    esac
done

for name in \
    uvm_perf_access_counter_threshold \
    uvm_cpu_preferred_prefetch_chunk_mb \
    uvm_perf_speculative_prefetch_limit_mb \
    uvm_perf_speculative_prefetch_reserve_mb \
    uvm_perf_eager_eviction_batch_count \
    uvm_perf_vab_mode \
    uvm_perf_vab_interval_ms \
    uvm_perf_vab_min_residency_ms
do
    if [[ ! ${!name} =~ ^[0-9]+$ ]]; then
        printf 'Invalid numeric value: %s=%s\n' "$name" "${!name}" >&2
        exit 2
    fi
done

for name in uvm_global_oversubscription uvm_perf_eager_eviction_enable uvm_perf_prefetch_replacement_enable; do
    if [[ ! ${!name} =~ ^[01]$ ]]; then
        printf 'Expected 0 or 1: %s=%s\n' "$name" "${!name}" >&2
        exit 2
    fi
done
if [[ ! $uvm_perf_vab_eviction_linear_base =~ ^([0-9]+|0[xX][0-9a-fA-F]+)$ ]]; then
    printf 'Invalid VAB linear base: %s\n' "$uvm_perf_vab_eviction_linear_base" >&2
    exit 2
fi

params=(
    uvm_cpu_preferred_blocks_enable=1
    uvm_cpu_preferred_block_promotion_enable=0
    "uvm_cpu_preferred_prefetch_chunk_mb=$uvm_cpu_preferred_prefetch_chunk_mb"
    uvm_perf_access_counter_migration_enable=1
    "uvm_perf_access_counter_threshold=$uvm_perf_access_counter_threshold"
    uvm_perf_access_counter_admission_enable=0
    "uvm_global_oversubscription=$uvm_global_oversubscription"
    "uvm_perf_vab_mode=$uvm_perf_vab_mode"
    "uvm_perf_vab_interval_ms=$uvm_perf_vab_interval_ms"
    "uvm_perf_vab_min_residency_ms=$uvm_perf_vab_min_residency_ms"
    "uvm_perf_vab_eviction_linear_base=$uvm_perf_vab_eviction_linear_base"
    # Replacement selects the request-driven branch of the reclaim worker.
    "uvm_perf_eager_eviction_enable=$uvm_perf_eager_eviction_enable"
    "uvm_perf_prefetch_replacement_enable=$uvm_perf_prefetch_replacement_enable"
    "uvm_perf_eager_eviction_batch_count=$uvm_perf_eager_eviction_batch_count"
    uvm_perf_prefetch_refault_enable=0
    "uvm_perf_speculative_prefetch_limit_mb=$uvm_perf_speculative_prefetch_limit_mb"
    "uvm_perf_speculative_prefetch_reserve_mb=$uvm_perf_speculative_prefetch_reserve_mb"
    uvm_perf_speculative_prefetch_backoff_enable=0
    uvm_perf_speculative_prefetch_recovery_enable=0
    uvm_perf_speculative_prefetch_sparse_enable=0
    uvm_perf_access_counter_indicated_pages_enable=0
    uvm_perf_access_counter_admission_eviction_enable=0
    uvm_perf_access_counter_admission_coverage_enable=0
    uvm_perf_adaptive_replacement_admission_enable=0
    uvm_perf_placement_diagnostics_enable=0
    uvm_exp_gpu_cache_sysmem=0
)
if [[ ${uvm_perf_prefetch_enable+x} ]]; then
    if [[ ! $uvm_perf_prefetch_enable =~ ^[01]$ ]]; then
        printf 'Expected 0 or 1: uvm_perf_prefetch_enable=%s\n' "$uvm_perf_prefetch_enable" >&2
        exit 2
    fi
    params+=("uvm_perf_prefetch_enable=$uvm_perf_prefetch_enable")
fi

# Validate the target module and its parameters before unloading the live one.
supported_params=$(modinfo -F parm "$module_path")
for param in "${params[@]}"; do
    name=${param%%=*}
    if ! grep -q "^${name}:" <<< "$supported_params"; then
        printf 'Module does not expose parameter: %s\n' "$name" >&2
        exit 2
    fi
done

if [[ -d /sys/module/nvidia_uvm ]]; then
    sudo rmmod nvidia_uvm
fi
sudo insmod "$module_path" "${params[@]}"

for param in "${params[@]}"; do
    name=${param%%=*}
    value=$(cat "/sys/module/nvidia_uvm/parameters/$name")
    printf '%s=%s\n' "$name" "$value"
done

