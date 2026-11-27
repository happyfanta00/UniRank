#!/usr/bin/env bash
# Assemble a CUDA_HOME directory from NVIDIA pip packages, for machines without a
# system CUDA toolkit. AOTInductor compilation (serving/export_model.py) and the
# C++ server build (serving/cpp/build.sh) both need CUDA headers and libraries.
#
# If a CUDA toolkit matching torch.version.cuda is installed, skip this script and
# set CUDA_HOME to it instead.
#
# Usage:
#   bash serving/setup_cuda_home.sh [target_dir]      (default: serving_artifacts/cuda_home)
#   source <target_dir>/env.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-${REPO_ROOT}/serving_artifacts/cuda_home}"
PYTHON="${PYTHON:-python}"

SITE_PACKAGES="$("${PYTHON}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
CUDA_MM="$("${PYTHON}" -c 'import torch; print(torch.version.cuda)')"   # e.g. 12.8
CUDA_MAJOR="${CUDA_MM%%.*}"
echo "torch is built with CUDA ${CUDA_MM}; site-packages: ${SITE_PACKAGES}"

# nvcc package: provides crt/*.h; cccl package: provides nv/target and libcu++ headers.
PKG_DIR="${TARGET}/pip_packages"
mkdir -p "${PKG_DIR}"
PACKAGES=("nvidia-cuda-nvcc-cu${CUDA_MAJOR}==${CUDA_MM}.*" "nvidia-cuda-cccl-cu${CUDA_MAJOR}==${CUDA_MM}.*")
if command -v uv >/dev/null 2>&1; then
  uv pip install --quiet --no-deps --target "${PKG_DIR}" --python "${PYTHON}" "${PACKAGES[@]}"
else
  "${PYTHON}" -m pip install --quiet --no-deps --target "${PKG_DIR}" "${PACKAGES[@]}"
fi

mkdir -p "${TARGET}/include" "${TARGET}/lib64"
for include_dir in "${SITE_PACKAGES}"/nvidia/*/include "${PKG_DIR}"/nvidia/*/include; do
  for entry in "${include_dir}"/*; do
    ln -sfn "${entry}" "${TARGET}/include/"
  done
done
for lib_dir in "${SITE_PACKAGES}"/nvidia/*/lib; do
  for entry in "${lib_dir}"/*.so*; do
    ln -sfn "${entry}" "${TARGET}/lib64/"
  done
done
ln -sfn "${TARGET}/lib64/libcudart.so.${CUDA_MAJOR}" "${TARGET}/lib64/libcudart.so"

cat > "${TARGET}/env.sh" <<EOF
export CUDA_HOME="${TARGET}"
export LIBRARY_PATH="${TARGET}/lib64:\${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${TARGET}/lib64:\${LD_LIBRARY_PATH:-}"
EOF
echo "CUDA_HOME assembled at ${TARGET}"
echo "Run: source ${TARGET}/env.sh"
