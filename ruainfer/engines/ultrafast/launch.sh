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

# Use the external checkout's interpreter and GPU dependencies only in the child.
set -eo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
ue="${ULTRAFAST_LENTO_ROOT:-}"
if [[ -z "$ue" || ! -s "$ue/.vla/config.sh" || ! -s "$ue/.vla/current/x07.json" ]]; then
    echo "Set ULTRAFAST_LENTO_ROOT to RUA/Lento-1.0 prepared with scripts/run.sh --check" >&2
    exit 2
fi
devices="${CUDA_VISIBLE_DEVICES:?Missing TP8 devices}"
threads="${OMP_NUM_THREADS:-4}"
unset VLA_CONFIG_FILE
source "$ue/scripts/env.sh"
build=$(realpath "$VLA_STATE/current")
export CUDA_VISIBLE_DEVICES="$devices" OMP_NUM_THREADS="$threads"
export LENTO_RUN_CONFIG="$build/x07.json" LENTO_A800_LIB="$build/a800"
# Avoid fragmenting the shared Molmo and Qwen device during graph capture.
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:True
export U="$build/ultra" RUN_OUTPUT="$build/cu13"
export PYTHONPATH="$ROOT/runtime/engine:$VLA_CLIENT/$VLA_SITE:$ROOT/runtime/RUAInfer:$ROOT/8x-A800-80GB/kernels"
exec "$VLA_SERVER/bin/python" -u -B "$here/worker.py" "$@"
