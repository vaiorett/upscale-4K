#!/bin/sh
# Set up the local Python 3.12 CUDA runtime and download all official models.
set -eu
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/temporal"
if ! command -v uv >/dev/null; then
    echo '需要 uv 才能安裝運行環境。請參閱 README.md。' >&2
    exit 1
fi
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
export UV_HTTP_TIMEOUT=300
uv python install --no-bin 3.12
uv sync --managed-python --python 3.12 --locked --no-install-project --no-dev
.venv/bin/python -B "$ROOT/download_models.py"
.venv/bin/python -E -s -B -c 'import torch, triton, cv2, diffusers, av; print(torch.__version__, torch.cuda.get_device_name())'
echo '環境與官方模型安裝完成。'
