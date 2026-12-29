# GPU toolchain for the ML pipeline (CUDA + a matching torch build).
# The toolchain lives in .gpu-env/ at the repository root (not in git).
# Usage, from the repository root:  source ml/env.sh
ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.gpu-env"
export CUDA_HOME="$ENV_DIR/cuda"
export PATH="$ENV_DIR/cuda/bin:$ENV_DIR/pytorch/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.6
export PYTHONPATH="$(cd "$ENV_DIR/.." && pwd):$ENV_DIR/pylib:$ENV_DIR/pytorch:$ENV_DIR/yolo${PYTHONPATH:+:$PYTHONPATH}"
export MAX_JOBS=8
export TORCH_EXTENSIONS_DIR="$ENV_DIR/torch_ext"
export CC=gcc-11 CXX=g++-11
export NVCC_PREPEND_FLAGS="-ccbin /usr/bin/g++-11"
# extra pure-python packages ultralytics needs here (matplotlib, …); RF-DETR's packages are added only on request
[ -d "$ENV_DIR/pyextra" ] && export PYTHONPATH="$PYTHONPATH:$ENV_DIR/pyextra"
