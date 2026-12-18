#!/bin/bash

# List of queries
queries=(q11 q12 q13 q21 q22 q23 q31 q32 q33 q34 q41 q42 q43)

# Loop through each query and execute the command
for query in "${queries[@]}"; do
    echo "Running ncu for ${query}..."
    TMPDIR=/tmp/ge93cad2/ ncu -f --csv \
        --metrics ctc__tx_bytes.sum,ctc__rx_bytes.sum,sm__sass_thread_inst_executed_op_integer_pred_on.sum.peak_sustained,gpu__time_duration.sum,dram__bytes.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum.per_cycle_elapsed,gpu__cycles_elapsed.sum,smsp__sass_thread_inst_executed_op_integer_pred_on.sum \
        ./bin/ssb/${query} --t=1 > results/sf100_${query}.csv
    # Strip everything up to and including the line starting with "==PROF== Disconnected from process"
    sed -i '1,/^==PROF== Disconnected from process/d' results/sf100_${query}.csv
done



echo "All queries processed."

