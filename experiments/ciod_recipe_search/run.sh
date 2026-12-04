#!/usr/bin/env bash
set -euo pipefail
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
source /opt/conda/etc/profile.d/conda.sh
conda activate /data/conda_envs/minhao/dflash_specforge_20261022
source /data/sources/minhao/EAGLE_SPEC/setup/a800/a800_env.sh
export CUDA_HOME=/usr/local/cuda
export CUDA_PATH="$CUDA_HOME"
export PATH="$CUDA_HOME/bin:/data/conda_envs/minhao/dflash_specforge_20261022/bin:/data/conda_envs/minhao/dflash_tree_qualification_v2/bin:$PATH"
export CC=/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/x86_64-conda-linux-gnu-gcc
export CXX=/data/conda_envs/minhao/dflash_tree_qualification_v2/bin/x86_64-conda-linux-gnu-g++
# NVCC does not inherit the host compiler from CC/CXX.
export NVCC_CCBIN="$CXX"
# SGLang's newer JIT cache is separate from its general cache.
export SGLANG_JIT_CACHE_DIR=/data/sources/minhao/.cache/sglang/jit
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
CIOD_SOURCE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
export PYTHONPATH="$CIOD_SOURCE/src:$CIOD_SOURCE:/data/sources/minhao/DFlash-Research/training"
export CIOD_EXECUTION_COMMIT=$(cat "$CIOD_SOURCE/EXECUTION_COMMIT")
cd "$CIOD_SOURCE"
exec /data/conda_envs/minhao/dflash_specforge_20261022/bin/python "$@"
