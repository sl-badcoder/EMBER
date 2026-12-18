# Bitonic Sort in Heterogeneous Systems  
### Exploring Hybrid CPU/GPU Execution and Unified Memory
Bitonic Sort is an highly parallelizable in-place sorting algorithm. While being runtime complexity-wise worse than current SOTA algorithms, due to its structure it can be highly parrallelized and be exploited by the GPU. Additionally being in-place is a nice property due to rising RAM prices.

## Research Focus
This project looks mostly at the following aspects:

### 1. Hybrid CPU/GPU Bitonic Sort
When we exceed VRAM size we sort chunk wise on the GPU and then merge these chunks later on on the CPU:
 **dynamic hybrid model**:
- CPU executes pre-processing and large merging step at the end
- GPU executes most of the work as long as it fits in VRAM

<p align="center">
  <img src="images/gpu_vs_cpu.png" width="600">
</p>

### 2. Unified Memory vs. Explicit Data Movement
A major part of the research evaluates:
- CUDA Unified Memory with and without `cudaMemPrefetchAsync`
- Memory advice (`cudaMemAdvise` - 3 types)
- Pinned (page-locked) memory
- Explicit chunk-based processing (is it better to split up the arry beforehand)
- Bitonic Sort vs. Radix Sort - especially when larger than VRAM size (Radix is out-of-place)


### 3. Memory Access Patterns & Oversubscription
We look at different access patterns like having linear, wide-range access or wide/small-range access(Bitonic-Sort):
- Which optimization method is for each access pattern the best?
- How much data should we prefetch?
- Can memAdvise help improve performance especially when oversubscribnig


---

## Current Status
- Baseline CPU and GPU Bitonic Sort implementations
- Shared-memory GPU optimizations (tile-based execution)
- Hybrid CPU/GPU bitonic Sort
- Extensive profiling of:
  - Unified Memory
  - Pinned memory
  - Oversubscription scenarios
  - Prefetching and memory advice strategies
  - access patterns like linear/wide-range


---