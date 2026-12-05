#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="$ROOT/.venvs/visual_tracking"
BASE_PYTHON="${BASE_PYTHON:-python}"
"$BASE_PYTHON" -m venv --system-site-packages "$VENV"
PY="$VENV/bin/python"
"$PY" -m pip install --index-url https://pypi.org/simple lmdb==1.7.5 transformers==4.37.2
# This workspace supplies torch 2.6.0+cu124, torchvision 0.21.0, timm 0.6.13,
# einops, easydict, numpy, opencv, Pillow, PyYAML, and ninja in the base env.
"$PY" -c 'import torch, torchvision, timm, einops, easydict, cv2, yaml, ninja; assert torch.cuda.is_available()'
VIM="$ROOT/models/dependencies/Vim"
if [[ ! -d "$VIM/.git" ]]; then
  git clone https://github.com/hustvl/Vim.git "$VIM"
  git -C "$VIM" checkout dd0358ad1e42701f22afbefa0717cc8825cf9f45
fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.4}"
export MAX_JOBS="${MAX_JOBS:-8}"
CAUSAL_CONV1D_FORCE_BUILD=TRUE "$PY" -m pip install --no-build-isolation --no-deps "$VIM/causal-conv1d"
MAMBA_FORCE_BUILD=TRUE "$PY" -m pip install --no-build-isolation --no-deps "$VIM/mamba-1p1p1"
"$PY" -c 'from mamba_ssm.modules.mamba_simple import Mamba; import inspect; assert all(key in inspect.signature(Mamba).parameters for key in ("bimamba_type", "if_divide_out"))'
MAMBALCT="$ROOT/models/01_visual/MambaLCT"
PATCH="$ROOT/patches/MambaLCT/package_compatibility.patch"
if ! git -C "$MAMBALCT" apply --reverse --check "$PATCH" 2>/dev/null; then
  git -C "$MAMBALCT" apply --check "$PATCH"
  git -C "$MAMBALCT" apply "$PATCH"
fi
