#!/usr/bin/env bash
# Compile a LibTorch C++ submission with cached include/library/ABI flags.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 <source.cpp> [output_binary]" >&2
    exit 2
fi

SOURCE="$1"
OUTPUT="${2:-a.out}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_PY="${ROOT_DIR}/.venv/bin/python"
CACHE_FILE="/tmp/ahcrl_libtorch_flags_$(id -u).env"

if [[ -x "${VENV_PY}" ]]; then
    PYTHON_CMD=("${VENV_PY}")
else
    PYTHON_CMD=(uv run python3)
fi

if [[ ! -f "${CACHE_FILE}" ]] || [[ "${ROOT_DIR}/uv.lock" -nt "${CACHE_FILE}" ]]; then
    TORCH_FLAGS="$("${PYTHON_CMD[@]}" -c 'import torch; from torch.utils.cpp_extension import include_paths, library_paths; print(" ".join(["-I"+p for p in include_paths()] + ["-L"+p for p in library_paths()] + ["-Wl,-rpath,"+p for p in library_paths()]))')"
    TORCH_ABI="$("${PYTHON_CMD[@]}" -c 'import torch; print(1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0)')"
    {
        printf 'TORCH_FLAGS=%q\n' "${TORCH_FLAGS}"
        printf 'TORCH_ABI=%q\n' "${TORCH_ABI}"
    } > "${CACHE_FILE}.tmp"
    mv "${CACHE_FILE}.tmp" "${CACHE_FILE}"
fi

# shellcheck disable=SC1090
source "${CACHE_FILE}"

# shellcheck disable=SC2086
g++ -std=c++20 -O2 -D_GLIBCXX_USE_CXX11_ABI="${TORCH_ABI}" ${TORCH_FLAGS} \
    "${SOURCE}" -ltorch -ltorch_cpu -lc10 -o "${OUTPUT}"
