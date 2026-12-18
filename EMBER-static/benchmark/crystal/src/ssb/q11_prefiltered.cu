// Ensure printing of CUDA runtime errors to console
#define CUB_STDERR

#include <iostream>
#include <stdio.h>
#include <curand.h>
#include <algorithm>
#include <execution>
#include <stdlib.h>
#include <tuple>
#include <memory>
#include <cstdlib>
#include <omp.h>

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
__global__ void QueryKernel(int* lo_discount, int* lo_extendedprice,
    int lo_num_entries, unsigned long long* revenue) {
  // Load a segment of consecutive items that are blocked across threads
  int items[ITEMS_PER_THREAD];
  //int selection_flags[ITEMS_PER_THREAD];
  int items2[ITEMS_PER_THREAD];

  long long sum = 0;

  int tile_offset = blockIdx.x * TILE_SIZE;
  int num_tiles = (lo_num_entries + TILE_SIZE - 1) / TILE_SIZE;
  int num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = lo_num_entries - tile_offset;
  }

  BlockLoad<int, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_discount + tile_offset, items, num_tile_items);
  BlockLoad<int, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_extendedprice + tile_offset, items2, num_tile_items);

  #pragma unroll
  for (int ITEM = 0; ITEM < ITEMS_PER_THREAD; ++ITEM)
  {
    if ((threadIdx.x + (BLOCK_THREADS * ITEM) < num_tile_items))
        sum += items[ITEM] * items2[ITEM];
  }

  __syncthreads();

  static __shared__ long long buffer[32];
  unsigned long long aggregate = BlockSum<long long, BLOCK_THREADS, ITEMS_PER_THREAD>(sum, (long long*)buffer);
  __syncthreads();

  if (threadIdx.x == 0) {
    atomicAdd(revenue, aggregate);
  }
}

float runQuery(int* lo_discount, int* lo_extendedprice, 
    int lo_num_entries, cub::CachingDeviceAllocator&  g_allocator) {
  chrono::high_resolution_clock::time_point st, finish;
  st = chrono::high_resolution_clock::now();

  unsigned long long* d_sum = NULL;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&d_sum, sizeof(long long)));

  cudaMemset(d_sum, 0, sizeof(long long));

  // Run
  int tile_items = 128*4;
  int num_blocks = (lo_num_entries + tile_items - 1)/tile_items;
  QueryKernel<128,4><<<num_blocks, 128>>>(lo_discount, lo_extendedprice, lo_num_entries, d_sum);

  unsigned long long revenue;
  CubDebugExit(cudaMemcpy(&revenue, d_sum, sizeof(long long), cudaMemcpyDeviceToHost));
  
  finish = chrono::high_resolution_clock::now();
  std::chrono::duration<double> diff = finish - st;

  cout << "Revenue: " << revenue << endl;

  CLEANUP(d_sum);

  return diff.count();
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

  for (int t = 0; t < num_trials; t++) {
	  int *h_lo_orderdate = loadColumn<int>("lo_orderdate", LO_LEN);
	  int *h_lo_discount = loadColumn<int>("lo_discount", LO_LEN);
	  int *h_lo_quantity = loadColumn<int>("lo_quantity", LO_LEN);
	  int *h_lo_extendedprice = loadColumn<int>("lo_extendedprice", LO_LEN);

	  cout << "** LOADED DATA **" << endl;
	  cout << "LO_LEN " << LO_LEN << endl;
	  
	  cudaEvent_t start, stop;
	  cudaEventCreate(&start);
	  cudaEventCreate(&stop);
	  
	  cudaEventRecord(start);

	//  auto filter = [](int od, int d, int q) {
	//		return od >= 19930000 & od < 19940000 &
	//			   q < 25 & d >= 1 & d <= 3;
	//	};
	  auto filter = [](int od, int d, int q) {
			return 
				   q < 10;
		};
	  FilterResult r = filter_on_cpu(filter, LO_LEN, std::make_tuple(h_lo_orderdate, h_lo_discount, h_lo_quantity), 
	  		std::make_tuple(h_lo_discount, h_lo_extendedprice));
	  long sum = 0;
	  for (int i = 0; i < r.size; ++i) {
	  	sum += std::get<0>(r.columns).get()[i] * std::get<1>(r.columns).get()[i];
	  }
	  std::cout << "revenue: " << sum << std::endl;
	  exit(0);
	 // int *d_lo_discount = loadToGPU<int>(std::get<0>(r.columns).get(), r.size, g_allocator);
	 // int *d_lo_extendedprice = loadToGPU<int>(std::get<1>(r.columns).get(), r.size, g_allocator);

				
	  cudaEventRecord(stop); // No stream = default stream
	  cudaEventSynchronize(stop);
	  
	  float milliseconds = 0;
	  cudaEventElapsedTime(&milliseconds, start, stop);
	  
	  cudaEventDestroy(start);
	  cudaEventDestroy(stop);

	  cout << "** LOADED DATA TO GPU **" << endl;



    float total;
    //total = runQuery(d_lo_discount, d_lo_extendedprice, r.size, g_allocator);
    total = runQuery(std::get<0>(r.columns).get(), std::get<1>(r.columns).get(), r.size, g_allocator);
    cerr        << "11," 
        << total * 1000
	<< ","
	<< milliseconds
        << endl;
  }

  return 0;
}
