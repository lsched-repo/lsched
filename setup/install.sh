#!/usr/bin/env bash
# Build the LSched environment in this repository:
#   src/vllm     upstream vLLM at b8b302cde + patches/vllm-b8b302cde.patch
#   src/lmcache  upstream LMCache v0.3.12  + patches/lmcache-v0.3.12.patch
#   .venv        Python environment with both, plus src/dsched (the LSched scheduler)
#
# Requires git, uv, a CUDA toolkit (CUDA_HOME) and an NVIDIA GPU. vLLM is installed with
# VLLM_USE_PRECOMPILED=1 (its CUDA kernels come from the upstream wheel of the same commit);
# set VLLM_USE_PRECOMPILED=0 to build them from source.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
PYTHON_VERSION=${PYTHON_VERSION:-3.12}
VLLM_USE_PRECOMPILED=${VLLM_USE_PRECOMPILED:-1}

VLLM_COMMIT=b8b302cde434df8c9289a2b465406b47ebab1c2d   # vLLM main, 2025-10-10 (shortly after v0.11.0)
LMCACHE_TAG=v0.3.12

clone() {  # clone <url> <ref> <dir> <patch>
  local url=$1 ref=$2 dir=$3 patch=$4
  if [ -e "$dir" ]; then echo "error: $dir already exists" >&2; exit 1; fi
  git clone "$url" "$dir"
  git -C "$dir" checkout --detach "$ref"
  git -C "$dir" apply --check "$patch"
  git -C "$dir" apply "$patch"
  echo "applied $(basename "$patch") to $dir"
}

clone https://github.com/vllm-project/vllm "$VLLM_COMMIT" "$ROOT/src/vllm" "$ROOT/patches/vllm-b8b302cde.patch"
clone https://github.com/LMCache/LMCache "$LMCACHE_TAG" "$ROOT/src/lmcache" "$ROOT/patches/lmcache-v0.3.12.patch"

uv venv --python "$PYTHON_VERSION" "$ROOT/.venv"
export VIRTUAL_ENV=$ROOT/.venv PATH=$ROOT/.venv/bin:$PATH
(cd "$ROOT/src/vllm" && uv pip install -r requirements/build.txt &&
   MAX_JOBS=${MAX_JOBS:-8} VLLM_USE_PRECOMPILED=$VLLM_USE_PRECOMPILED uv pip install --no-build-isolation -e ".[bench]")
(cd "$ROOT/src/lmcache" && MAX_JOBS=${MAX_JOBS:-64} uv pip install --no-build-isolation -e .)
uv pip install -e "$ROOT/src/dsched"
python -c "import vllm, lmcache, dsched.dsched_vllm; print('ok: vllm', vllm.__version__)"
