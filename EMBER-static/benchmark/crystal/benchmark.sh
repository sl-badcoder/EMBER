#!/bin/bash

# List of queries
queries=(q11 q12 q13 q21 q22 q23 q31 q32 q33 q34 q41 q42 q43)

# Loop through each query and execute the command
for query in "${queries[@]}"; do
	echo "query: ${query}"
	#for i in $(seq 1 5 ); do
		./bin/ssb/${query} --t=3 2>> unified/test_tbn_SF100.csv
	#done
done

echo "All queries processed."
