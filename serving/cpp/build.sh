#!/usr/bin/env bash
# Build the C++ online inference library and benchmark against the libtorch that
# ships with the installed PyTorch. Requires g++ and CUDA_HOME (CUDA headers and
# libcudart), see serving/setup_cuda_home.sh.
#
# Usage: bash serving/cpp/build.sh        -> serving/cpp/build/benchmark
set -euo pipefail

SRC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SRC_DIR}/build"
PYTHON="${PYTHON:-python}"
: "${CUDA_HOME:?CUDA_HOME is not set; see serving/setup_cuda_home.sh}"

TORCH_DIR="$("${PYTHON}" -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
CXX11_ABI="$("${PYTHON}" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
mkdir -p "${BUILD_DIR}"

g++ -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI="${CXX11_ABI}" \
    "${SRC_DIR}/ranking_model.cpp" "${SRC_DIR}/benchmark.cpp" \
    -I"${TORCH_DIR}/include" -I"${TORCH_DIR}/include/torch/csrc/api/include" -I"${CUDA_HOME}/include" \
    -L"${TORCH_DIR}/lib" -Wl,-rpath,"${TORCH_DIR}/lib" \
    -L"${CUDA_HOME}/lib64" -Wl,-rpath,"${CUDA_HOME}/lib64" \
    -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcudart \
    -o "${BUILD_DIR}/benchmark"
echo "Built ${BUILD_DIR}/benchmark"
