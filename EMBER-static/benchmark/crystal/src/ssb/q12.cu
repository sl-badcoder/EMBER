// Ensure prunsigneding of CUDA runtime errors to console
#define CUB_STDERR

#include <iostream>
#include <stdio.h>
#include <curand.h>

#include <cuda.h>
#include <cub/util_allocator.cuh>
#include "cub/test/test_util.h"

#include "crystal/crystal.cuh"

#include "gpu_utils.h"
#include "ssb_utils.h"

using namespace std;

/**
 * Globals, constants and typedefs
 */
bool                    g_verbose = false;  // Whether to display input/output to console
cub::CachingDeviceAllocator  g_allocator(true);  // Caching allocator for device memory

template<unsigned BLOCK_THREADS, unsigned ITEMS_PER_THREAD>
__global__ void DeviceSelectIf(unsigned* lo_orderdate, unsigned* lo_discount, unsigned* lo_quantity, unsigned* lo_extendedprice,
    unsigned lo_num_entries, unsigned long long* revenue) {
  // Load a segment of consecutive items that are blocked across threads
  unsigned items[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];
  unsigned items2[ITEMS_PER_THREAD];

  long long sum = 0;

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (lo_num_entries + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = lo_num_entries - tile_offset;
  }

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_orderdate + tile_offset, items, num_tile_items);
  BlockPredGTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 19940101, selection_flags, num_tile_items);
  BlockPredAndLTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 19940131, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_quantity + tile_offset, items, num_tile_items);
  BlockPredAndGTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 26, selection_flags, num_tile_items);
  BlockPredAndLTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 35, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_discount + tile_offset, items, num_tile_items);
  BlockPredAndGTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 4, selection_flags, num_tile_items);
  BlockPredAndLTE<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 6, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_extendedprice + tile_offset, items2, num_tile_items);


  #pragma unroll
  for (unsigned ITEM = 0; ITEM < ITEMS_PER_THREAD; ++ITEM)
  {
    if (threadIdx.x + (BLOCK_THREADS * ITEM) < num_tile_items)
      if (selection_flags[ITEM])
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

float runQuery(unsigned* lo_orderdate, unsigned* lo_discount, unsigned* lo_quantity, unsigned* lo_extendedprice, 
    unsigned lo_num_entries, cub::CachingDeviceAllocator&  g_allocator) {

  chrono::steady_clock::time_point st, finish;
  st = chrono::steady_clock::now();
  unsigned long long* d_sum = NULL;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&d_sum, sizeof(long long)));

  cudaMemset(d_sum, 0, sizeof(long long));

  // Run
  unsigned tile_items = 512*4;
  DeviceSelectIf<512,4><<<(lo_num_entries + tile_items - 1)/tile_items, 512>>>(lo_orderdate, 
          lo_discount, lo_quantity, lo_extendedprice, lo_num_entries, d_sum);

  unsigned long long revenue;
  CubDebugExit(cudaMemcpy(&revenue, d_sum, sizeof(long long), cudaMemcpyDeviceToHost));
  finish = chrono::steady_clock::now();
  std::chrono::duration<double> diff = finish - st;


  cout << "Revenue: " << revenue << endl;
  //cout << "Time Taken Total: " << diff.count() * 1000 << endl;

  CLEANUP(d_sum);

  return diff.count();
}

/**
 * Main
 */
int main(int argc, char** argv)
{
  unsigned num_trials          = 3;

  // Initialize command line
  CommandLineArgs args(argc, argv);
  args.GetCmdLineArgument("t", num_trials);

  // Prunsigned usage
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
for (unsigned t = 0; t < num_trials; t++) {

  unsigned *h_lo_orderdate = loadColumn<unsigned>("lo_orderdate", LO_LEN);
  unsigned *h_lo_discount = loadColumn<unsigned>("lo_discount", LO_LEN);
  unsigned *h_lo_quantity = loadColumn<unsigned>("lo_quantity", LO_LEN);
  unsigned *h_lo_extendedprice = loadColumn<unsigned>("lo_extendedprice", LO_LEN);

  cout << "** LOADED DATA **" << endl;

  /**unsigned *d_lo_orderdate = loadToGPU<unsigned>(h_lo_orderdate, LO_LEN, g_allocator);
  unsigned *d_lo_discount = loadToGPU<unsigned>(h_lo_discount, LO_LEN, g_allocator);
  unsigned *d_lo_quantity = loadToGPU<unsigned>(h_lo_quantity, LO_LEN, g_allocator);
  unsigned *d_lo_extendedprice = loadToGPU<unsigned>(h_lo_extendedprice, LO_LEN, g_allocator);**/
   
  unsigned *d_lo_orderdate = loadToManaged<unsigned>(h_lo_orderdate, LO_LEN, g_allocator);
  unsigned *d_lo_discount = loadToManaged<unsigned>(h_lo_discount, LO_LEN, g_allocator);
  unsigned *d_lo_quantity = loadToManaged<unsigned>(h_lo_quantity, LO_LEN, g_allocator);
  unsigned *d_lo_extendedprice = loadToManaged<unsigned>(h_lo_extendedprice, LO_LEN, g_allocator);
  
  cout << h_lo_orderdate << endl;
  cout << h_lo_discount << endl;
  cout << h_lo_quantity << endl;
  cout << h_lo_extendedprice << endl;

   // float total = runQuery(d_lo_orderdate, d_lo_discount, d_lo_quantity, d_lo_extendedprice, LO_LEN, g_allocator);
      float total = runQuery(d_lo_orderdate, d_lo_discount, d_lo_quantity, d_lo_extendedprice, LO_LEN, g_allocator);

    //float total = runQuery(h_lo_orderdate, h_lo_discount, h_lo_quantity, h_lo_extendedprice, LO_LEN, g_allocator);

//	chrono::high_resolution_clock::time_point st, finish;
//	st = chrono::high_resolution_clock::now();
//	memset(h_lo_orderdate, t, LO_LEN*sizeof(unsigned));
//	memset(h_lo_discount, t, LO_LEN*sizeof(unsigned));
//	memset(h_lo_quantity, t, LO_LEN*sizeof(unsigned));
//	memset(h_lo_extendedprice, t, LO_LEN*sizeof(unsigned));
//    loadColumn<unsigned>("lo_orderdate", LO_LEN, h_lo_orderdate);
//    loadColumn<unsigned>("lo_discount", LO_LEN, h_lo_discount);
//    loadColumn<unsigned>("lo_quantity", LO_LEN, h_lo_quantity);
//    loadColumn<unsigned>("lo_extendedprice", LO_LEN, h_lo_extendedprice);
//    finish = chrono::high_resolution_clock::now();
//    std::chrono::duration<double> diff = finish - st;
    printQueryTimingCsv("q12", total);
//  free(h_lo_orderdate);
//  free(h_lo_discount);
//  free(h_lo_quantity);
//  free(h_lo_extendedprice);
  
  cudaFree(d_lo_orderdate);
  cudaFree(d_lo_discount);
  cudaFree(d_lo_quantity);
  cudaFree(d_lo_extendedprice);
  free(h_lo_orderdate);
  free(h_lo_discount);
  free(h_lo_quantity);
  free(h_lo_extendedprice);}
  return 0;
}
