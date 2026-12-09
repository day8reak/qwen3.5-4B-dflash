#!/usr/bin/env bash
set -eo pipefail
if [[ $# -eq 0 || $1 == -h || $1 == --help ]]; then
    echo 'Usage: bash build.sh OUTPUT_DIR [--verify [--ordinary-baseline RUNNER_INDEX]]'
    echo 'Set TARGET_DIR, DRAFT_W8A16_DIR and RECEIVER_AIR_MANIFEST. MODEL_PYTHON uses CPU PyTorch. DFLASH_PYTHON builds the CANN packages.'
    [[ $# -gt 0 ]] && exit 0
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
export CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.0.0}"
export MODEL_PYTHON="${MODEL_PYTHON:-$(command -v python3)}"
receiver_opp=${ASCEND_CUSTOM_OPP_PATH:-}
source "$CANN_ROOT/set_env.sh"
export ASCEND_CUSTOM_OPP_PATH="${receiver_opp}${receiver_opp:+:}${ASCEND_CUSTOM_OPP_PATH:-}"
export PYTHONPATH="$repo/framework/python:$repo:$repo/tools${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2
python_bin="${DFLASH_PYTHON:-$MODEL_PYTHON}"
export PATH="$(dirname "$python_bin"):$PATH"
exec "$python_bin" -B -u "$here/build.py" "$@"
