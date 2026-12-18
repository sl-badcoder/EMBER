#!/usr/bin/env bash
exec > output_unified_small.txt 2>&1

echo "-----2-------"
./sort 2 gpu unified
echo "-----4-------"
./sort 4 gpu unified
echo "-----6-------"
./sort 6 gpu unified
echo "-----8-------"
./sort 8 gpu unified
echo "-----10-------"
./sort 10 gpu unified
echo "-----12-------"
./sort 12 gpu unified
echo "-----14------"
./sort 14 gpu unified