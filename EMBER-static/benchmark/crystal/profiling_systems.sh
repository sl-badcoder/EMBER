#!/bin/bash

# List of queries
queries=(q11 q12 q13 q21 q22 q23 q31 q32 q33 q34 q41 q42 q43)

# Loop through each query and execute the command
for query in "${queries[@]}"; do
    echo "Running nsys for ${query}..."
    nsys profile --output ${query} --force-overwrite true ./bin/ssb/${query} --t=1
    nsys stats --force-overwrite true --output ${query} --report cuda_gpu_mem_size_sum --format csv ${query}.nsys-rep
done



echo "All queries processed."

