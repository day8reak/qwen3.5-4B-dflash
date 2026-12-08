#!/usr/bin/env bash
set -eo pipefail
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
    echo 'Usage: bash verify.sh /absolute/path/to/runs/draft-head-down-RUN [--rebuild] [--reuse-packages PRIOR_RUN] [--ordinary-baseline RUNNER_INDEX]'
    [[ $# -eq 1 && ( "$1" == --help || "$1" == -h ) ]] && exit 0
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd -P)
archive=$(cd "$1" && pwd -P)
workspace=$(cd "$archive/../.." && pwd -P)
export CANN_ROOT="${CANN_ROOT:-/usr/local/Ascend/cann-9.0.0}"
unset PYTHONHOME PYTHONPATH
source "$CANN_ROOT/set_env.sh"
python_bin="${DFLASH_PYTHON:-$workspace/envs/gate310p/bin/python}"
export PATH="$(dirname "$python_bin"):$PATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=2
export PYTHONNOUSERSITE=1
shift
exec "$python_bin" -B -u "$here/verify.py" "$archive" "$@"
