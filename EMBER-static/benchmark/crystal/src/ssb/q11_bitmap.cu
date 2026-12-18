// Ensure printing of CUDA runtime errors to console
#define CUB_STDERR

#include <iostream>
#include <stdio.h>
#include <curand.h>
#include <bits/stdc++.h>

#include <cuda.h>
#include <cub/util_allocator.cuh>
#include "cub/test/test_util.h"

#include "crystal/crystal.cuh"

#include "gpu_utils.h"
#include "ssb_utils.h"
#include "cpu_filter.h"

using namespace std;

/**
 * Globals, constants and typedefs
 */
bool                    g_verbose = false;  // Whether to display input/output to console
cub::CachingDeviceAllocator  g_allocator(true);  // Caching allocator for device memory

template<int BLOCK_THREADS, int ITEMS_PER_THREAD>
__global__ void QueryKernel(int* lo_discount, int* lo_extendedprice, uint32_t* bitmap,
    int lo_num_entries, unsigned long long* revenue) {
  // Load a segment of consecutive items that are blocked across threads
  int items[ITEMS_PER_THREAD];
//  constexpr int FLAGS_PER_THREAD = ITEMS_PER_THREAD/32;
 // uint32_t selection_flags[FLAGS_PER_THREAD];
  int items2[ITEMS_PER_THREAD];

  long long sum = 0;

  int tile_offset = blockIdx.x * TILE_SIZE;
  int num_tiles = (lo_num_entries + TILE_SIZE - 1) / TILE_SIZE;
  int num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = lo_num_entries - tile_offset;
  }

  //BlockLoad<uint32_t, BLOCK_THREADS, FLAGS_PER_THREAD>(bitmap + (tile_offset/32), selection_flags, (num_tile_items/32));

  BlockLoad<int, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_discount + tile_offset, items, num_tile_items);

  BlockLoad<int, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_extendedprice + tile_offset, items2, num_tile_items);

  // PRECOMPUTE values for bitmap indexing
  // number of 32-bit words per tile = TILE_SIZE / 32 = (BLOCK_THREADS * ITEMS_PER_THREAD) / 32
  // with ITEMS_PER_THREAD == 32 => TILE_SIZE/32 == BLOCK_THREADS
  // block_word_start is where this block's words begin in the global bitmap
  const int words_per_tile = TILE_SIZE / 32;            // = BLOCK_THREADS when ITEMS_PER_THREAD==32
  const int block_word_start = blockIdx.x * words_per_tile;

  // thread_word_offset is floor(threadIdx.x / 32)
  const int thread_word_offset = threadIdx.x / 32;      // divide by 32

  // bit position within each 32-bit word is constant across ITEMS:
  const int bitpos = ( (tile_offset + threadIdx.x) % 32 ); // (tile_offset + threadIdx.x) % 32

  // Now iterate items; for ITEM = k the word index = block_word_start + thread_word_offset + (words_per_tile / (ITEMS_PER_THREAD / 32)) * k
  // Simplify: when ITEMS_PER_THREAD == 32 and BLOCK_THREADS multiple of 32:
  // word_idx = block_word_start + thread_word_offset + 4 * ITEM  (since BLOCK_THREADS/32 == 4 for BLOCK_THREADS=128)
  // More generally: stride_per_item = BLOCK_THREADS / 32
  const int stride_per_item = BLOCK_THREADS / 32; // must be integer

  #pragma unroll
  for (int ITEM = 0; ITEM < ITEMS_PER_THREAD; ++ITEM)
  {
	int global_item_idx = threadIdx.x + BLOCK_THREADS * ITEM;
    if (global_item_idx < num_tile_items) {
      int word_idx = block_word_start + thread_word_offset + stride_per_item * ITEM;
      uint32_t sel_word = bitmap[word_idx];
   // if ((threadIdx.x + (BLOCK_THREADS * ITEM) < num_tile_items))
	  //if ((selection_flags[ITEM / 32] >> (ITEM % 32)) & 1) {
	  if ((sel_word >> bitpos) & 1u) {
        sum += items[ITEM] * items2[ITEM];
	  }
	}
  }

  __syncthreads();

  static __shared__ long long buffer[32];
  unsigned long long aggregate = BlockSum<long long, BLOCK_THREADS, ITEMS_PER_THREAD>(sum, (long long*)buffer);
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(revenue, aggregate);
  }
}

float runQuery(int* lo_discount, int* lo_extendedprice, uint32_t* bitmap,
    int lo_num_entries, cub::CachingDeviceAllocator&  g_allocator) {
  chrono::high_resolution_clock::time_point st, finish;
  st = chrono::high_resolution_clock::now();

  unsigned long long* d_sum = NULL;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&d_sum, sizeof(long long)));
  cudaMemset(d_sum, 0, sizeof(long long));

  // Run
  int tile_items = 128*4;
  int num_blocks = (lo_num_entries + tile_items - 1)/tile_items;
  std::cout << "num_blocks: " << num_blocks << std::endl;
  QueryKernel<128,4><<<num_blocks, 128>>>(lo_discount, lo_extendedprice, bitmap, lo_num_entries, d_sum);

  unsigned long long revenue;
  CubDebugExit(cudaMemcpy(&revenue, d_sum, sizeof(long long), cudaMemcpyDeviceToHost));

  finish = chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = finish - st;

  cout << "Revenue: " << revenue << endl;
  //cout << "Time Taken Total: " << diff.count() * 1000 << endl;

  CLEANUP(d_sum);

  return diff.count();
}

__global__ void kernel(uint32_t* bitmap, int* d, int* e) {
	long sum = 0;
	for (int i = 0; i < LO_LEN; ++i) {
        bool bit = (bitmap[i / 32] >> (i % 32)) & 1;
		if (bit)
			sum += d[i] * e[i];
	}
	printf("sum: %ld\n", sum);
}

/**
 * Main
 */
int main(int argc, char** argv)
{
  omp_set_num_threads(72);
  int num_trials          = 5;

  // Initialize command line
  CommandLineArgs args(argc, argv);
  args.GetCmdLineArgument("t", num_trials);

  // Print usage
  if (args.CheckCmdLineFlag("help"))
  {
      printf("%s "
          "[--t=<num trials>] "
          "[--v] "
          "\n", argv[0]);
      exit(0);
  }

  // Initialize device
  CubDebugExit(args.DeviceInit());

  int *h_lo_orderdate = loadColumn<int>("lo_orderdate", LO_LEN);
  int *h_lo_discount = loadColumn<int>("lo_discount", LO_LEN);
  int *h_lo_quantity = loadColumn<int>("lo_quantity", LO_LEN);
  int *h_lo_extendedprice = loadColumn<int>("lo_extendedprice", LO_LEN);

  cout << "** LOADED DATA **" << endl;
  cout << "LO_LEN " << LO_LEN << endl;

  for (int t = 0; t < num_trials; t++) {
	cudaEvent_t start, stop;
	cudaEventCreate(&start);
	cudaEventCreate(&stop);
	
	cudaEventRecord(start);

	auto filter = [](int od, int d, int q) {
	  	return od > 19930000 & od < 19940000 & q < 25
	  		& d >= 1 & d <= 3;
	};
	  		
	auto bitmap = filter_bitmap2(filter, LO_LEN, h_lo_orderdate, h_lo_discount, h_lo_quantity);
	uint32_t* d_bitmap = loadToGPU<uint32_t>(bitmap.data(), bitmap.size(), g_allocator);
	cudaEventRecord(stop); // No stream = default stream
	cudaEventSynchronize(stop);
	
	float milliseconds = 0;
	cudaEventElapsedTime(&milliseconds, start, stop);
	
	cudaEventDestroy(start);
	cudaEventDestroy(stop);


	cout << "** LOADED DATA TO GPU **" << endl;

    float total = runQuery(h_lo_discount, h_lo_extendedprice, d_bitmap, LO_LEN, g_allocator);
    cerr        << "11," 
        << total * 1000
	<< ","
	<< milliseconds
        << endl;
  }

  return 0;
}

