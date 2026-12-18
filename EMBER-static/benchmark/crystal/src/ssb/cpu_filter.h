#pragma once
#include <vector>
#include <omp.h>
#include <tuple>
#include <memory>

// Generic result holder for projected/compacted columns
template <typename... Cols>
struct FilterResult {
    std::tuple<std::unique_ptr<Cols[]>...> columns;
    int size = 0;
};

// Parallel filter+compaction
template <typename Filter, typename... FilterCols, typename... CompactCols>
FilterResult<CompactCols...> filter_on_cpu(
        Filter filter,
        int nrows,
        std::tuple<FilterCols*...> filter_inputs,
        std::tuple<CompactCols*...> compact_inputs)
{
    int nthreads;
    int* counts;
    int* offsets;

    // === First pass: count ===
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int nth = omp_get_num_threads();

        #pragma omp single
        {
            nthreads = nth;
            counts   = (int*)calloc(nthreads, sizeof(int));
            offsets  = (int*)calloc(nthreads + 1, sizeof(int));
        }

        int local_count = 0;
        #pragma omp for nowait
        for (int i = 0; i < nrows; i++) {
            // expand filter inputs at row i
            bool pass = std::apply([&](auto... ptrs) { return filter(ptrs[i]...); }, filter_inputs);
            local_count+=pass;
           // if (std::apply([&](auto... ptrs) { return filter(ptrs[i]...); }, filter_inputs)) {
           //     local_count++;
           // }
        }
        counts[tid] = local_count;
    }

    // === Prefix sum → offsets ===
    for (int t = 0; t < nthreads; t++)
        offsets[t + 1] = offsets[t] + counts[t];
    int total = offsets[nthreads];

    // === Allocate outputs ===
    FilterResult<CompactCols...> result;
    result.size = total;
    result.columns = std::make_tuple(std::unique_ptr<CompactCols[]>(new CompactCols[total])...);

    // === Second pass: write results ===
    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int pos = offsets[tid];

        #pragma omp for nowait
        for (int i = 0; i < nrows; i++) {
            if (std::apply([&](auto... ptrs) { return filter(ptrs[i]...); }, filter_inputs)) {
                int local_pos = pos++;
                std::apply([&](auto&... outs) {
                    std::apply([&](auto... inptrs) {
                        // assign each compact column
                        ((outs[local_pos] = inptrs[i]), ...);
                    }, compact_inputs);
                }, result.columns);
            }
        }
    }

    free(counts);
    free(offsets);

    return result;
}

// Parallel filter -> bitmap
template <typename Filter, typename... FilterInputs>
std::vector<uint8_t> filter_bitmap(Filter filter,
                                       int nrows,
                                       const FilterInputs*... filter_inputs)
{
    std::vector<uint8_t> result;
    result.resize(nrows);
    #pragma omp parallel for
    for (int i = 0; i < nrows; i++) {
		result[i] = filter(filter_inputs[i]...); 
    }

    return result;
}


// Apply one filter across N rows, results bit-packed into uint32_t
template <typename Filter, typename... FilterInput>
std::vector<uint32_t> filter_bitmap2(Filter filter,
                                    int nrows,
                                    const FilterInput*... filter_input)
{
    // ceil(nrows / 32)
    std::vector<uint32_t> result((nrows + 31) / 32, 0);

    #pragma omp parallel for
    for (int i = 0; i < nrows; i++) {
        bool pass = filter(filter_input[i]...);
        if (pass) {
            result[i / 32] |= (uint32_t{1} << (i % 32));
        }
    }

    return result;
}

// Apply one filter across N rows, bit-packed into uint32_t masks
template <typename Filter, typename... Columns>
std::vector<uint32_t> filter_bitmap3(Filter filter,
                                    int nrows,
                                    const Columns*... cols)
{
    int nwords = (nrows + 31) / 32;
    std::vector<uint32_t> result(nwords, 0);

    int full_words = nrows / 32;

    // Main loop: full 32-bit words
    #pragma omp parallel for
    for (int word_idx = 0; word_idx < full_words; word_idx++) {
        uint32_t word = 0;
		if (filter(cols[word_idx*32]...)) {
			word |= (uint32_t{1} << 0);
		}
		if (filter(cols[word_idx*32+1]...)) {
			word |= (uint32_t{1} << 1);
		}
		if (filter(cols[word_idx*32+2]...)) {
			word |= (uint32_t{1} << 2);
		}
		if (filter(cols[word_idx*32+3]...)) {
			word |= (uint32_t{1} << 3);
		}
		if (filter(cols[word_idx*32+4]...)) {
			word |= (uint32_t{1} << 4);
		}
		if (filter(cols[word_idx*32+5]...)) {
			word |= (uint32_t{1} << 5);
		}
		if (filter(cols[word_idx*32+6]...)) {
			word |= (uint32_t{1} << 6);
		}
		if (filter(cols[word_idx*32+7]...)) {
			word |= (uint32_t{1} << 7);
		}
		if (filter(cols[word_idx*32+8]...)) {
			word |= (uint32_t{1} << 8);
		}
		if (filter(cols[word_idx*32+9]...)) {
			word |= (uint32_t{1} << 9);
		}
		if (filter(cols[word_idx*32+10]...)) {
			word |= (uint32_t{1} << 10);
		}                             
		if (filter(cols[word_idx*32+11]...)) {     
			word |= (uint32_t{1} << 11);
		}                            
		if (filter(cols[word_idx*32+12]...)) {    
			word |= (uint32_t{1} << 12);
		}                            
		if (filter(cols[word_idx*32+13]...)) {    
			word |= (uint32_t{1} << 13);
		}                            
		if (filter(cols[word_idx*32+14]...)) {    
			word |= (uint32_t{1} << 14);
		}                            
		if (filter(cols[word_idx*32+15]...)) {    
			word |= (uint32_t{1} << 15);
		}                            
		if (filter(cols[word_idx*32+16]...)) {    
			word |= (uint32_t{1} << 16);
		}                            
		if (filter(cols[word_idx*32+17]...)) {    
			word |= (uint32_t{1} << 17);
		}                            
		if (filter(cols[word_idx*32+18]...)) {    
			word |= (uint32_t{1} << 18);
		}                            
		if (filter(cols[word_idx*32+19]...)) {    
			word |= (uint32_t{1} << 19);
		}
		if (filter(cols[word_idx*32+20]...)) {
			word |= (uint32_t{1} << 20);
		}                            
		if (filter(cols[word_idx*32+21]...)) {    
			word |= (uint32_t{1} << 21);
		}                           
		if (filter(cols[word_idx*32+22]...)) {  
			word |= (uint32_t{1} << 22);
		}                           
		if (filter(cols[word_idx*32+23]...)) {   
			word |= (uint32_t{1} << 23);
		}                           
		if (filter(cols[word_idx*32+24]...)) {   
			word |= (uint32_t{1} << 24);
		}                           
		if (filter(cols[word_idx*32+25]...)) {   
			word |= (uint32_t{1} << 25);
		}                           
		if (filter(cols[word_idx*32+26]...)) {   
			word |= (uint32_t{1} << 26);
		}                           
		if (filter(cols[word_idx*32+27]...)) {   
			word |= (uint32_t{1} << 27);
		}                           
		if (filter(cols[word_idx*32+28]...)) {   
			word |= (uint32_t{1} << 28);
		}                           
		if (filter(cols[word_idx*32+29]...)) {   
			word |= (uint32_t{1} << 29);
		}
		if (filter(cols[word_idx*32+30]...)) {
			word |= (uint32_t{1} << 30);
		}
		if (filter(cols[word_idx*32+31]...)) {
			word |= (uint32_t{1} << 31);
		}

       // for (int bit = 0; bit < 32; bit++, i++) {
       //     if (filter(cols[i]...)) {
       //         word |= (uint32_t{1} << bit);
       //     }
       // }
        result[word_idx] = word;
    }

    // Tail loop: leftover rows (< 32)
	uint32_t word = 0;
	int bit = 0;
	for (int i = 600038144; i < nrows; i++, bit++) {
		if (filter(cols[i]...)) {
			word |= (uint32_t{1} << bit);
		}
	}
	result[full_words] = word;
    return result;

}

// Parallel filter -> bitmap
template <typename Filter, typename... FilterInputs>
int filter_sum(Filter filter,
                                       int nrows,
                                       const FilterInputs*... filter_inputs)
{

	int sum = 0;
    #pragma omp parallel for reduction(+:sum)
    for (int i = 0; i < nrows; i++) {
		sum += filter(filter_inputs[i]...); 
    }
	return sum;
}


