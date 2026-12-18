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
__global__ void probe(unsigned* lo_orderdate, unsigned* lo_partkey, unsigned* lo_custkey, unsigned* lo_suppkey, unsigned* lo_revenue, unsigned* lo_supplycost, unsigned lo_len,
    unsigned* ht_p, unsigned p_len,
    unsigned* ht_s, unsigned s_len,
    unsigned* ht_c, unsigned c_len,
    unsigned* ht_d, unsigned d_len,
    unsigned* res) {
  // Load a segment of consecutive items that are blocked across threads
  unsigned items[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];
  unsigned category[ITEMS_PER_THREAD];
  unsigned s_nation[ITEMS_PER_THREAD];
  unsigned year[ITEMS_PER_THREAD];
  unsigned revenue[ITEMS_PER_THREAD];

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (lo_len + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = lo_len - tile_offset;
  }

  InitFlags<BLOCK_THREADS, ITEMS_PER_THREAD>(selection_flags);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_suppkey + tile_offset, items, num_tile_items);
  BlockProbeAndPHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, s_nation, selection_flags,
      ht_s, s_len, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_custkey + tile_offset, items, num_tile_items);
  BlockProbeAndPHT_1<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, selection_flags, ht_c, c_len, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_partkey + tile_offset, items, num_tile_items);
  BlockProbeAndPHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, category, selection_flags,
      ht_p, p_len, num_tile_items);


  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_orderdate + tile_offset, items, num_tile_items);
  BlockProbeAndPHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, year, selection_flags,
      ht_d, d_len, 19920101, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_revenue + tile_offset, revenue, num_tile_items);
  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(lo_supplycost + tile_offset, items, num_tile_items);

  #pragma unroll
  for (unsigned ITEM = 0; ITEM < ITEMS_PER_THREAD; ++ITEM) {
    if (threadIdx.x + (BLOCK_THREADS * ITEM) < num_tile_items) {
      if (selection_flags[ITEM]) {
        /*unsigned hash = (category[ITEM] * 7 * 25 + s_nation[ITEM] * 7 +  (year[ITEM] - 1992)) % ((1998-1992+1) * 25 * 55);*/
        unsigned hash = ((year[ITEM] - 1992) * 25 * 25 + s_nation[ITEM] * 25 + category[ITEM]) % ((1998-1992+1) * 25 * 25);
        res[hash * 6] = year[ITEM];
        res[hash * 6 + 1] = s_nation[ITEM];
        res[hash * 6 + 2] = category[ITEM];
        atomicAdd(reinterpret_cast<unsigned long long*>(&res[hash * 6 + 4]), (long long)(revenue[ITEM] - items[ITEM]));
      }
    }
  }
}

template<unsigned BLOCK_THREADS, unsigned ITEMS_PER_THREAD>
__global__
void build_hashtable_c(unsigned *filter_col, unsigned *dim_key, unsigned num_tuples, unsigned *hash_table, unsigned num_slots) {
  unsigned items[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (num_tuples + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = num_tuples - tile_offset;
  }

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(filter_col + tile_offset, items, num_tile_items);
  BlockPredEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 1, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_key + tile_offset, items, num_tile_items);
  BlockBuildSelectivePHT_1<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, selection_flags, 
      hash_table, num_slots, num_tile_items);
}

template<unsigned BLOCK_THREADS, unsigned ITEMS_PER_THREAD>
__global__
void build_hashtable_p(unsigned *filter_col, unsigned *dim_key, unsigned* dim_val, unsigned num_tuples, unsigned *hash_table, unsigned num_slots) {
  unsigned items[ITEMS_PER_THREAD];
  unsigned items2[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (num_tuples + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = num_tuples - tile_offset;
  }

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(filter_col + tile_offset, items, num_tile_items);
  BlockPredEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 0, selection_flags, num_tile_items);
  BlockPredOrEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 1, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_key + tile_offset, items, num_tile_items);
  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_val + tile_offset, items2, num_tile_items);
  BlockBuildSelectivePHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, items2, selection_flags, 
      hash_table, num_slots, num_tile_items);
}

template<unsigned BLOCK_THREADS, unsigned ITEMS_PER_THREAD>
__global__
void build_hashtable_s(unsigned* filter_col, unsigned *dim_key, unsigned* dim_val, unsigned num_tuples, unsigned *hash_table, unsigned num_slots) {
  unsigned items[ITEMS_PER_THREAD];
  unsigned items2[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (num_tuples + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = num_tuples - tile_offset;
  }

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(filter_col + tile_offset, items, num_tile_items);
  BlockPredEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 1, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_key + tile_offset, items, num_tile_items);
  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_val + tile_offset, items2, num_tile_items);
  BlockBuildSelectivePHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, items2, selection_flags, 
      hash_table, num_slots, num_tile_items);
}

template<unsigned BLOCK_THREADS, unsigned ITEMS_PER_THREAD>
__global__
void build_hashtable_d(unsigned *dim_key, unsigned *dim_val, unsigned num_tuples, unsigned *hash_table, unsigned num_slots, unsigned val_min) {
  unsigned items[ITEMS_PER_THREAD];
  unsigned items2[ITEMS_PER_THREAD];
  unsigned selection_flags[ITEMS_PER_THREAD];

  unsigned tile_offset = blockIdx.x * TILE_SIZE;
  unsigned num_tiles = (num_tuples + TILE_SIZE - 1) / TILE_SIZE;
  unsigned num_tile_items = TILE_SIZE;

  if (blockIdx.x == num_tiles - 1) {
    num_tile_items = num_tuples - tile_offset;
  }

  InitFlags<BLOCK_THREADS, ITEMS_PER_THREAD>(selection_flags);
  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_val + tile_offset, items, num_tile_items);
  BlockPredEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 1997, selection_flags, num_tile_items);
  BlockPredOrEQ<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items, 1998, selection_flags, num_tile_items);

  BlockLoad<unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(dim_key + tile_offset, items2, num_tile_items);
  BlockBuildSelectivePHT_2<unsigned, unsigned, BLOCK_THREADS, ITEMS_PER_THREAD>(items2, items, selection_flags,
      hash_table, num_slots, val_min, num_tile_items);
}

float runQuery(unsigned* lo_orderdate, unsigned* lo_custkey, unsigned* lo_partkey, unsigned* lo_suppkey, unsigned* lo_revenue, unsigned* lo_supplycost, unsigned lo_len,
    unsigned *d_datekey, unsigned* d_year, unsigned d_len,
    unsigned *p_partkey, unsigned* p_mfgr, unsigned* p_category, unsigned p_len,
    unsigned *s_suppkey, unsigned* s_region, unsigned* s_nation, unsigned s_len,
    unsigned *c_custkey, unsigned* c_region, unsigned c_len,
    cub::CachingDeviceAllocator&  g_allocator) {
  SETUP_TIMING();

  float time_query;
  chrono::steady_clock::time_point st, finish;
  st = chrono::steady_clock::now();


  unsigned *ht_d, *ht_c, *ht_s, *ht_p;
  unsigned d_val_len = 19981230 - 19920101 + 1;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&ht_d, 2 * d_val_len * sizeof(unsigned)));
  CubDebugExit(g_allocator.DeviceAllocate((void**)&ht_s, 2 * s_len * sizeof(unsigned)));
  CubDebugExit(g_allocator.DeviceAllocate((void**)&ht_c, 2 * c_len * sizeof(unsigned)));
  CubDebugExit(g_allocator.DeviceAllocate((void**)&ht_p, 2 * p_len * sizeof(unsigned)));

  CubDebugExit(cudaMemset(ht_d, 0, 2 * d_val_len * sizeof(unsigned)));
  CubDebugExit(cudaMemset(ht_s, 0, 2 * s_len * sizeof(unsigned)));
  CubDebugExit(cudaMemset(ht_c, 0, 2 * c_len * sizeof(unsigned)));
  CubDebugExit(cudaMemset(ht_p, 0, 2 * p_len * sizeof(unsigned)));

  unsigned tile_items = 512*4;
  build_hashtable_s<512,4><<<(s_len + tile_items - 1)/tile_items, 512>>>(s_region, s_suppkey, s_nation, s_len, ht_s, s_len);
  /*CHECK_ERROR();*/

  build_hashtable_c<512,4><<<(c_len + tile_items - 1)/tile_items, 512>>>(c_region, c_custkey, c_len, ht_c, c_len);
  /*CHECK_ERROR();*/

  build_hashtable_p<512,4><<<(p_len + tile_items - 1)/tile_items, 512>>>(p_mfgr, p_partkey, p_category, p_len, ht_p, p_len);
  /*CHECK_ERROR();*/

  unsigned d_val_min = 19920101;
  build_hashtable_d<512,4><<<(d_len + tile_items - 1)/tile_items, 512>>>(d_datekey, d_year, d_len, ht_d, d_val_len, d_val_min);
  /*CHECK_ERROR();*/

  unsigned *res;
  unsigned res_size = ((1998-1992+1) * 25 * 25);
  unsigned ht_entries = 6;
  unsigned res_array_size = res_size * ht_entries;
  CubDebugExit(g_allocator.DeviceAllocate((void**)&res, res_array_size * sizeof(unsigned)));

  CubDebugExit(cudaMemset(res, 0, res_array_size * sizeof(unsigned)));

  // Run
  probe<512,4><<<(lo_len + tile_items - 1)/tile_items, 512>>>(lo_orderdate, lo_partkey,
          lo_custkey, lo_suppkey, lo_revenue, lo_supplycost, lo_len, ht_p, p_len, ht_s, s_len, ht_c, c_len, ht_d, d_val_len, res);

  unsigned* h_res = new unsigned[res_array_size];
  CubDebugExit(cudaMemcpy(h_res, res, res_array_size * sizeof(unsigned), cudaMemcpyDeviceToHost));
  finish = chrono::steady_clock::now();
  std::chrono::duration<double> diff = finish - st;

  cout << "Result:" << endl;
  unsigned res_count = 0;
  for (unsigned i=0; i<res_size; i++) {
    if (h_res[6*i] != 0) {
      cout << h_res[6*i] << " " << h_res[6*i + 1] << " " << h_res[6*i + 2] << " " << reinterpret_cast<unsigned long long*>(&h_res[6*i + 4])[0] << endl;
      res_count += 1;
    }
  }

  cout << "Res Count: " << res_count << endl;
  //cout << "Time Taken Total: " << total * 1000 << endl;

  delete[] h_res;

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
  unsigned *h_lo_suppkey = loadColumn<unsigned>("lo_suppkey", LO_LEN);
  unsigned *h_lo_custkey = loadColumn<unsigned>("lo_custkey", LO_LEN);
  unsigned *h_lo_partkey = loadColumn<unsigned>("lo_partkey", LO_LEN);
  unsigned *h_lo_revenue = loadColumn<unsigned>("lo_revenue", LO_LEN);
  unsigned *h_lo_supplycost = loadColumn<unsigned>("lo_supplycost", LO_LEN);

  unsigned *h_d_datekey = loadColumn<unsigned>("d_datekey", D_LEN);
  unsigned *h_d_year = loadColumn<unsigned>("d_year", D_LEN);
  unsigned *h_d_yearmonthnum = loadColumn<unsigned>("d_yearmonthnum", D_LEN);

  unsigned *h_s_suppkey = loadColumn<unsigned>("s_suppkey", S_LEN);
  unsigned *h_s_region = loadColumn<unsigned>("s_region", S_LEN);
  unsigned *h_s_nation = loadColumn<unsigned>("s_nation", S_LEN);

  unsigned *h_p_partkey = loadColumn<unsigned>("p_partkey", P_LEN);
  unsigned *h_p_mfgr = loadColumn<unsigned>("p_mfgr", P_LEN);
  unsigned *h_p_category = loadColumn<unsigned>("p_category", P_LEN);

  unsigned *h_c_custkey = loadColumn<unsigned>("c_custkey", C_LEN);
  unsigned *h_c_region = loadColumn<unsigned>("c_region", C_LEN);

  cout << "** LOADED DATA **" << endl;

  unsigned *d_lo_orderdate = loadToManaged<unsigned>(h_lo_orderdate, LO_LEN, g_allocator);
  unsigned *d_lo_custkey = loadToManaged<unsigned>(h_lo_custkey, LO_LEN, g_allocator);
  unsigned *d_lo_suppkey = loadToManaged<unsigned>(h_lo_suppkey, LO_LEN, g_allocator);
  unsigned *d_lo_partkey = loadToManaged<unsigned>(h_lo_partkey, LO_LEN, g_allocator);
  unsigned *d_lo_revenue = loadToManaged<unsigned>(h_lo_revenue, LO_LEN, g_allocator);
  unsigned *d_lo_supplycost = loadToManaged<unsigned>(h_lo_supplycost, LO_LEN, g_allocator);
//
  unsigned *d_d_datekey = loadToManaged<unsigned>(h_d_datekey, D_LEN, g_allocator);
  unsigned *d_d_year = loadToManaged<unsigned>(h_d_year, D_LEN, g_allocator);
//
  unsigned *d_p_partkey = loadToManaged<unsigned>(h_p_partkey, P_LEN, g_allocator);
  unsigned *d_p_mfgr = loadToManaged<unsigned>(h_p_mfgr, P_LEN, g_allocator);
  unsigned *d_p_category = loadToManaged<unsigned>(h_p_category, P_LEN, g_allocator);
//
  unsigned *d_s_suppkey = loadToManaged<unsigned>(h_s_suppkey, S_LEN, g_allocator);
  unsigned *d_s_region = loadToManaged<unsigned>(h_s_region, S_LEN, g_allocator);
  unsigned *d_s_nation = loadToManaged<unsigned>(h_s_nation, S_LEN, g_allocator);
//
  unsigned *d_c_custkey = loadToManaged<unsigned>(h_c_custkey, C_LEN, g_allocator);
  unsigned *d_c_region = loadToManaged<unsigned>(h_c_region, C_LEN, g_allocator);

  cout << "** LOADED DATA TO GPU **" << endl;

    /*float total = runQuery(
        h_lo_orderdate, h_lo_custkey, h_lo_partkey, h_lo_suppkey, h_lo_revenue, h_lo_supplycost, LO_LEN,
        h_d_datekey, h_d_year, D_LEN,
        h_p_partkey, h_p_mfgr, h_p_category, P_LEN,
        h_s_suppkey, h_s_region, h_s_nation, S_LEN,
        h_c_custkey, h_c_region, C_LEN,
        g_allocator);*/

    float total = runQuery(
        d_lo_orderdate, d_lo_custkey, d_lo_partkey, d_lo_suppkey, d_lo_revenue, d_lo_supplycost, LO_LEN,
        d_d_datekey, d_d_year, D_LEN,
        d_p_partkey, d_p_mfgr, d_p_category, P_LEN,
        d_s_suppkey, d_s_region, d_s_nation, S_LEN,
        d_c_custkey, d_c_region, C_LEN,
        g_allocator);
    printQueryTimingCsv("q42", total);


   cudaFree(d_lo_orderdate);
   cudaFree(d_lo_custkey);
   cudaFree(d_lo_partkey);
   cudaFree(d_lo_suppkey);
   cudaFree(d_lo_revenue);
   cudaFree(d_lo_supplycost);
   cudaFree(d_d_datekey);
   cudaFree(d_d_year);
   cudaFree(d_p_partkey);
   cudaFree(d_p_category);
   cudaFree(d_p_mfgr);
   cudaFree(d_s_suppkey);
   cudaFree(d_s_region);
   cudaFree(d_s_nation);
   cudaFree(d_c_custkey);
   cudaFree(d_c_region);

   free(h_lo_orderdate);
   free(h_lo_custkey);
   free(h_lo_partkey);
   free(h_lo_suppkey);
   free(h_lo_revenue);
   free(h_lo_supplycost);
   free(h_d_datekey);
   free(h_d_year);
   free(h_p_partkey);
   free(h_p_category);
   free(h_p_mfgr);
   free(h_s_suppkey);
   free(h_s_region);
   free(h_s_nation);
   free(h_c_custkey);
   free(h_c_region);
  }

  return 0;
}
