#!/usr/bin/env bash
# Copyright 2026 The RUAInfer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Idempotently apply (or check/reverse) RUAInfer patches for the installed vLLM version.
set -euo pipefail

MODE="apply"
if [[ "${1:-}" == "--check" || "${1:-}" == "--reverse" ]]; then
    MODE="${1#--}"
    shift
fi

PYTHON_BIN="${1:-python3}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"

read -r VLLM_VERSION VLLM_ROOT < <(
    "$PYTHON_BIN" -c "
import pathlib, re, vllm
ver = re.match(r'[0-9]+\.[0-9]+\.[0-9]+', vllm.__version__)
print(ver.group(0) if ver else vllm.__version__, pathlib.Path(vllm.__file__).resolve().parents[1])
"
)

PATCH_DIR="$REPO_ROOT/patches/vllm/$VLLM_VERSION"
if [[ ! -d "$PATCH_DIR" ]]; then
    echo "[apply_vllm_patches] No patches for vLLM $VLLM_VERSION under $PATCH_DIR; skipping."
    exit 0
fi

shopt -s nullglob
PATCHES=("$PATCH_DIR"/*.patch)
if [[ ${#PATCHES[@]} -eq 0 ]]; then
    echo "[apply_vllm_patches] No .patch files in $PATCH_DIR; skipping."
    exit 0
fi

for patch_file in "${PATCHES[@]}"; do
    name="$(basename "$patch_file")"
    if patch -p1 -d "$VLLM_ROOT" -R --dry-run -s -f < "$patch_file" >/dev/null 2>&1; then
        if [[ "$MODE" == "reverse" ]]; then
            patch -p1 -d "$VLLM_ROOT" -R -s -f < "$patch_file"
            echo "[apply_vllm_patches] Reversed $name (vLLM $VLLM_VERSION)"
        else
            echo "[apply_vllm_patches] Already applied: $name (vLLM $VLLM_VERSION)"
        fi
    elif patch -p1 -d "$VLLM_ROOT" --dry-run -s -f < "$patch_file" >/dev/null 2>&1; then
        if [[ "$MODE" == "check" ]]; then
            echo "[apply_vllm_patches] Applicable: $name (vLLM $VLLM_VERSION)"
        elif [[ "$MODE" == "reverse" ]]; then
            echo "[apply_vllm_patches] Not applied (nothing to reverse): $name"
        else
            patch -p1 -d "$VLLM_ROOT" -s -f < "$patch_file"
            echo "[apply_vllm_patches] Applied $name (vLLM $VLLM_VERSION)"
        fi
    else
        echo "ERROR: Patch $name does not apply cleanly to $VLLM_ROOT (vLLM $VLLM_VERSION)." >&2
        exit 1
    fi
done
