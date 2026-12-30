#!/bin/bash
set -eu
mkdir -p build
optix=${OPTIX_INCLUDE:-tmp/optix/include}
nvcc --optix-ir -arch=sm_100 -std=c++17 -O3 -I"$optix" -Isrc src/rays.cu -o build/rays.new.optixir
nvcc -arch=sm_121 -std=c++17 -O3 -shared -Xcompiler -fPIC -I"$optix" -Isrc src/sky.cu -ldl -o build/sky.new.so
mv build/rays.new.optixir build/rays.optixir
mv build/sky.new.so build/sky.so
