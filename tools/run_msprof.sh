#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_msprof.sh --label NAME --output-dir DIR [options] -- COMMAND [ARG ...]

Required:
  --label NAME              Stable case label.
  --output-dir DIR          Evidence root outside this copied source tree.

Options:
  --python PATH             Python used for controller/manifest (default: python3).
  --msprof-bin PATH         msprof executable (default: MSPROF_BIN or msprof).
  --aic-metrics NAME        AI Core metrics (default: PipeUtilization).
  --task-time LEVEL         msprof task-time value (default: on).
  --profile-stage STAGE     Collect one stage, or all stages separately (one model load).
                           prefill, feature-project, draft, verify-input, verify,
                           target-top1, accept-commit, draft-verify, decode-round, all.
  --profile-mode MODE       dflash (default) or ordinary; ordinary stages: prefill, decode, all.
  --profile-backend NAME    python (default) or cpp; C++ DFlash stages: prefill, draft, verify, all.
  --profile-warmup N        Unprofiled fresh-state warmups for a stage (default: 1).
  --profile-timeout SEC     Deadline per stage-control transition (default: 600).
  --msprof-arg ARG          Append one safe msprof option; repeat as needed.
  --msproftx                Opt in to msproftx and benchmark MSTX ranges.
  --no-msproftx             Keep MSTX disabled (default; compatibility option).
  -h, --help                Show this help.

Python requires a real torch_npu device; C++ initializes the device through AscendCL.
Both require npu-smi and reject CPU/operator fallback. No pyACL profiling API is used.
Profile data, logs, and the invocation manifest are written below --output-dir.
Stage captures also produce LABEL-operator-types.csv, LABEL-operator-tasks.csv
and LABEL-hotspots.txt, grouped separately by stage, export and tensor dtype.
EOF
}

fail() {
  printf 'run_msprof.sh: %s\n' "$*" >&2
  exit 2
}

label=""
output_dir=""
python_bin="${PYTHON_BIN:-python3}"
msprof_bin="${MSPROF_BIN:-msprof}"
aic_metrics="PipeUtilization"
task_time="on"
profile_stage=""
profile_mode="dflash"
profile_backend="python"
profile_warmup=1
profile_warmup_set="false"
profile_timeout=600
profile_timeout_set="false"
stage_report=""
msproftx="off"
extra_msprof_args=()

while (($#)); do
  case "$1" in
    --label)
      (($# >= 2)) || fail "--label requires a value"
      label="$2"
      shift 2
      ;;
    --output-dir)
      (($# >= 2)) || fail "--output-dir requires a value"
      output_dir="$2"
      shift 2
      ;;
    --python)
      (($# >= 2)) || fail "--python requires a value"
      python_bin="$2"
      shift 2
      ;;
    --msprof-bin)
      (($# >= 2)) || fail "--msprof-bin requires a value"
      msprof_bin="$2"
      shift 2
      ;;
    --aic-metrics)
      (($# >= 2)) || fail "--aic-metrics requires a value"
      aic_metrics="$2"
      shift 2
      ;;
    --task-time)
      (($# >= 2)) || fail "--task-time requires a value"
      task_time="$2"
      shift 2
      ;;
    --profile-stage)
      (($# >= 2)) || fail "--profile-stage requires a stage name or all"
      profile_stage="$2"
      case "$profile_stage" in
        prefill|decode|feature-project|draft|verify-input|verify|target-top1|accept-commit|draft-verify|decode-round|all) ;;
        *) fail "invalid --profile-stage; see --help for stages and all" ;;
      esac
      shift 2
      ;;
    --profile-mode)
      (($# >= 2)) || fail "--profile-mode requires ordinary or dflash"
      case "$2" in ordinary|dflash) profile_mode="$2" ;; *) fail "invalid --profile-mode" ;; esac
      shift 2
      ;;
    --profile-backend)
      (($# >= 2)) || fail "--profile-backend requires python or cpp"
      case "$2" in python|cpp) profile_backend="$2" ;; *) fail "invalid --profile-backend" ;; esac
      shift 2
      ;;
    --profile-warmup)
      (($# >= 2)) || fail "--profile-warmup requires a count"
      [[ "$2" =~ ^[0-9]+$ ]] || fail "--profile-warmup must be non-negative"
      profile_warmup="$2"
      profile_warmup_set="true"
      shift 2
      ;;
    --profile-timeout)
      (($# >= 2)) || fail "--profile-timeout requires seconds"
      [[ "$2" =~ ^[0-9]+([.][0-9]+)?$ && "$2" =~ [1-9] ]] || \
        fail "--profile-timeout must be positive seconds"
      profile_timeout="$2"
      profile_timeout_set="true"
      shift 2
      ;;
    --msprof-arg)
      (($# >= 2)) || fail "--msprof-arg requires a value"
      case "$2" in
        --output*|--application*|--pid*|--dynamic*)
          fail "--msprof-arg may not override process/output ownership: $2"
          ;;
      esac
      extra_msprof_args+=("$2")
      shift 2
      ;;
    --msproftx)
      msproftx="on"
      shift
      ;;
    --no-msproftx)
      msproftx="off"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    *)
      fail "unknown option: $1"
      ;;
  esac
done

[[ -n "$label" ]] || fail "--label is required"
[[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fail "invalid label: $label"
[[ -n "$output_dir" ]] || fail "--output-dir is required"
(($# > 0)) || fail "a target command is required after --"
[[ "${ASCEND310P_SIMULATION_ONLY:-0}" != "1" ]] || \
  fail "simulation-only target profiles cannot produce msprof evidence"

application=("$@")
stage_runner="false"
for ((index=0; index<${#application[@]}; index++)); do
  case "${application[index]}" in
    --profile-stage|--profile-stage=*|--profile-mode|--profile-mode=*|--profile-backend|--profile-backend=*|--profile-output|--profile-output=*|--profile-warmup|--profile-warmup=*|--profile-aic-metrics|--profile-aic-metrics=*)
      fail "put --profile-stage/--profile-warmup on run_msprof.sh before --"
      ;;
    -m)
      case "${application[index+1]:-}" in
        models.dflash_v1.run_npu|models.dflash_v1.run_rollback) stage_runner="true" ;;
      esac
      ;;
    --report) stage_report="${application[index+1]:-}" ;;
    --report=*) stage_report="${application[index]#--report=}" ;;
    --output) if [[ "$profile_backend" == "cpp" ]]; then stage_report="${application[index+1]:-}"; fi ;;
    --output=*) if [[ "$profile_backend" == "cpp" ]]; then stage_report="${application[index]#--output=}"; fi ;;
    --model-kind) if [[ "$profile_backend" == "cpp" && "${application[index+1]:-}" == "chunk" ]]; then stage_runner="true"; fi ;;
    --model-kind=chunk) if [[ "$profile_backend" == "cpp" ]]; then stage_runner="true"; fi ;;
  esac
done
if [[ -n "$profile_stage" ]]; then
  [[ "$stage_runner" == "true" ]] || \
    fail "--profile-stage requires run_npu/run_rollback, or --profile-backend cpp with --model-kind chunk"
  if [[ "$profile_mode" == "ordinary" ]]; then
    case "$profile_stage" in prefill|decode|all) ;; *) fail "ordinary stages: prefill, decode, all" ;; esac
  elif [[ "$profile_backend" == "cpp" ]]; then
    case "$profile_stage" in prefill|draft|verify|all) ;; *) fail "C++ DFlash stages: prefill, draft, verify, all" ;; esac
  elif [[ "$profile_stage" == "decode" ]]; then
    fail "decode requires --profile-mode ordinary"
  fi
  [[ "$msproftx" == "off" ]] || fail "dynamic stage capture does not use --msproftx"
  [[ "$task_time" == "on" ]] || fail "dynamic stage capture requires --task-time on"
  ((${#extra_msprof_args[@]} == 0)) || fail "dynamic stage capture does not accept --msprof-arg"
  case "$aic_metrics" in
    PipeUtilization|Memory|MemoryUB) ;;
    *) fail "stage metrics must be PipeUtilization, Memory or MemoryUB" ;;
  esac
elif [[ "$profile_warmup_set" == "true" || "$profile_timeout_set" == "true" || "$profile_mode" != "dflash" || "$profile_backend" != "python" ]]; then
  fail "--profile-warmup/--profile-timeout requires --profile-stage"
fi
expect_device_value="false"
requested_device="npu:0"
for argument in "${application[@]}"; do
  if [[ "$expect_device_value" == "true" ]]; then
    [[ "$argument" == npu || "$argument" == npu:* ]] || \
      fail "explicit non-NPU device is forbidden: $argument"
    requested_device="$argument"
    expect_device_value="false"
    continue
  fi
  case "$argument" in
    --allow-op-fallback)
      fail "--allow-op-fallback is forbidden for target profiling"
      ;;
    --device)
      expect_device_value="true"
      ;;
    --device=*)
      device_value="${argument#--device=}"
      [[ "$device_value" == npu || "$device_value" == npu:* ]] || \
        fail "explicit non-NPU device is forbidden: $device_value"
      requested_device="$device_value"
      ;;
  esac
done
[[ "$expect_device_value" == "false" ]] || fail "--device requires a value"
if [[ "$profile_backend" == "cpp" ]]; then
  for ((index=0; index<${#application[@]}; index++)); do
    case "${application[index]}" in
      --device-id) requested_device="npu:${application[index+1]:-}" ;;
      --device-id=*) requested_device="npu:${application[index]#--device-id=}" ;;
    esac
  done
fi

if [[ "$python_bin" == */* ]]; then
  [[ -x "$python_bin" ]] || fail "Python is not executable: $python_bin"
else
  python_bin="$(command -v "$python_bin")" || fail "Python was not found"
fi
if [[ "$msprof_bin" == */* ]]; then
  [[ -x "$msprof_bin" ]] || fail "msprof is not executable: $msprof_bin"
else
  msprof_bin="$(command -v "$msprof_bin")" || fail "msprof was not found in PATH"
fi
command -v npu-smi >/dev/null 2>&1 || fail "npu-smi was not found in PATH"

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
source_root="$(cd -- "$script_dir/.." && pwd -P)"
output_root="$($python_bin -B -c \
  'from pathlib import Path; import sys; print(Path(sys.argv[1]).expanduser().resolve())' \
  "$output_dir")"
if [[ "$output_root" == "$source_root" || "$output_root" == "$source_root/"* ]]; then
  fail "--output-dir must be outside the copied source tree: $source_root"
fi

profile_dir="$output_root/profile/msprof/$label"
log_dir="$output_root/log"
manifest_dir="$output_root/manifest"
manifest_path="$manifest_dir/$label.json"
control_report="$manifest_dir/$label-control.json"
summary_report="$output_root/$label-stage-summary.csv"
runtime_log="$log_dir/msprof-$label.log"
preflight_log="$log_dir/preflight-$label.log"
device_log="$log_dir/device-$label.log"

[[ ! -e "$profile_dir" ]] || fail "profile output already exists: $profile_dir"
[[ ! -e "$manifest_path" ]] || fail "manifest already exists: $manifest_path"
[[ ! -e "$control_report" && ! -L "$control_report" ]] || fail "control report already exists: $control_report"
if [[ -n "$profile_stage" ]]; then
  [[ ! -e "$summary_report" && ! -L "$summary_report" ]] || fail "summary already exists: $summary_report"
  for suffix in operator-types.csv operator-tasks.csv hotspots.txt; do
    [[ ! -e "$output_root/$label-$suffix" && ! -L "$output_root/$label-$suffix" ]] || \
      fail "operator summary already exists: $output_root/$label-$suffix"
  done
fi
mkdir -p "$output_root/profile/msprof" "$log_dir" "$manifest_dir"

collect_stages=("$profile_stage")
if [[ "$profile_stage" == "all" ]]; then
  if [[ "$profile_mode" == "ordinary" ]]; then
    collect_stages=(prefill decode)
  elif [[ "$profile_backend" == "cpp" ]]; then
    collect_stages=(prefill draft verify)
  else
    collect_stages=(prefill feature-project draft verify-input verify target-top1 accept-commit draft-verify decode-round)
  fi
fi
if [[ -n "$profile_stage" ]]; then
  unset DFLASH_MSPROF_PROCESS_CAPTURE || true
  application+=(
    --profile-stage "$profile_stage" --profile-output "$profile_dir"
    --profile-mode "$profile_mode"
    --profile-warmup "$profile_warmup" --profile-aic-metrics "$aic_metrics"
  )
  if [[ -z "$stage_report" ]]; then
    stage_report="$output_root/$label-stage-report.json"
    if [[ "$profile_backend" == "cpp" ]]; then application+=(--output "$stage_report")
    else application+=(--report "$stage_report"); fi
  fi
else
  export DFLASH_MSPROF_PROCESS_CAPTURE=1
fi

if [[ "$msproftx" == "on" ]]; then
  export DFLASH_BENCHMARK_MSTX=1
else
  unset DFLASH_BENCHMARK_MSTX || true
fi
export DFLASH_MSPROF_DEVICE="$requested_device"

set +e
if [[ "$profile_backend" == "cpp" ]]; then
  "$python_bin" -B - "$stage_report" "$profile_dir" "$source_root" >"$preflight_log" 2>&1 <<'PY'
from pathlib import Path
import json
import sys
report, raw, source = (Path(p).expanduser().resolve() for p in sys.argv[1:])
if report.exists() or Path(sys.argv[1]).is_symlink():
    raise SystemExit("C++ stage report must be a new file")
if report.is_relative_to(source) or report.is_relative_to(raw) or raw.is_relative_to(report):
    raise SystemExit("C++ report must be outside source and raw profile directories")
print(json.dumps({"status": "PENDING_APPLICATION_ACL_INIT", "runtime": "AscendCL",
                  "note": "runner must initialize the device and synchronize before ready"}))
PY
else
"$python_bin" -B - >"$preflight_log" 2>&1 <<'PY'
import json
import os
import torch

try:
    import torch_npu
except ImportError as error:
    raise SystemExit(f"torch_npu import failed: {error}")

npu = getattr(torch, "npu", None)
if npu is None or not callable(getattr(npu, "is_available", None)):
    raise SystemExit("torch.npu.is_available is unavailable")
if not npu.is_available():
    raise SystemExit("no NPU device is available")
requested = os.environ.get("DFLASH_MSPROF_DEVICE", "npu:0")
npu.set_device(requested)
current = int(npu.current_device())
if os.environ.get("DFLASH_BENCHMARK_MSTX") == "1":
    try:
        import mstx  # noqa: F401
    except ImportError as error:
        raise SystemExit(f"mstx import failed: {error}")
print(json.dumps({
    "status": "PASS",
    "torch_version": torch.__version__,
    "torch_npu_version": getattr(torch_npu, "__version__", None),
    "requested_device": requested,
    "device_index": current,
    "device_name": str(npu.get_device_name(current)),
}, sort_keys=True))
PY
fi
preflight_status=$?
set -e
if ((preflight_status != 0)); then
  printf 'NPU preflight failed; see %s\n' "$preflight_log" >&2
  exit "$preflight_status"
fi

npu-smi info >"$device_log" 2>&1 || {
  status=$?
  printf 'npu-smi info failed; see %s\n' "$device_log" >&2
  exit "$status"
}

msprof_version="$($msprof_bin --version 2>&1 || true)"
started_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

msprof_args=(
  "--output=$profile_dir"
  "--ascendcl=on"
  "--runtime-api=on"
  "--task-time=$task_time"
  "--aicpu=on"
  "--ai-core=on"
  "--aic-mode=task-based"
  "--aic-metrics=$aic_metrics"
)
if [[ "$msproftx" == "on" ]]; then
  msprof_args+=("--msproftx=on")
fi
if ((${#extra_msprof_args[@]})); then
  msprof_args+=("${extra_msprof_args[@]}")
fi
if [[ -n "$profile_stage" ]]; then
  # The actual child PID and attach command are recorded by the controller.
  msprof_args=("--dynamic=on" "${msprof_args[@]}")
fi

write_manifest() {
  local run_status="$1"
  local exit_code="$2"
  local finished_at="$3"
  "$python_bin" -B - \
    "$manifest_path" "$run_status" "$exit_code" "$started_at" "$finished_at" \
    "$label" "$profile_dir" "$runtime_log" "$preflight_log" "$device_log" \
    "$msprof_bin" "$msprof_version" "$source_root" "$aic_metrics" "$task_time" \
    "$msproftx" "$requested_device" "$profile_stage" "$profile_warmup" "$stage_report" \
    "$profile_timeout" "$control_report" "$profile_mode" "$profile_backend" \
    "${#msprof_args[@]}" "${msprof_args[@]}" \
    "${#application[@]}" "${application[@]}" "${collect_stages[@]}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

values = sys.argv[1:]
(
    manifest_path, run_status, exit_code, started_at, finished_at, label,
    profile_dir, runtime_log, preflight_log, device_log, msprof_bin,
    msprof_version, source_root, aic_metrics, task_time, msproftx,
    requested_device, profile_stage, profile_warmup, stage_report,
    profile_timeout, control_report, profile_mode, profile_backend,
) = values[:24]
cursor = 24
msprof_count = int(values[cursor])
cursor += 1
msprof_args = values[cursor:cursor + msprof_count]
cursor += msprof_count
application_count = int(values[cursor])
cursor += 1
application = values[cursor:cursor + application_count]
stages = values[cursor + application_count:]

redacted_application = list(application)
for index, argument in enumerate(redacted_application[:-1]):
    if argument == "--prompt":
        redacted_application[index + 1] = "<redacted-inline-prompt>"
for index, argument in enumerate(redacted_application):
    if argument.startswith("--prompt="):
        redacted_application[index] = "--prompt=<redacted-inline-prompt>"

root = Path(source_root)
source_hasher = hashlib.sha256()
source_files = 0
source_paths = [
    root / "framework",
    root / "models" / "dflash_v1",
    root / "models" / "internal_dflash_bridge.py",
    root / "models" / "modeling_qwen3_5_hiai_nd_dflash_rollback.py",
    root / "models" / "export_model_wrapper_qwen3_5_dflash_rollback.py",
    root / "tools" / "run_msprof.sh",
    root / "tools" / "profile_om.py",
    root / "tools" / "profile_verify_om.py",
    root / "models" / "modeling_qwen3_5_hiai_nd.py",
    root / "docs" / "USAGE.md",
    root / "docs" / "ARCHITECTURE.md",
    root / "config" / "npu_benchmark_v1.json",
    root / "config" / "gdr_chunk_air_om_factory.example.json",
]
expanded = []
for source in source_paths:
    if source.is_dir():
        expanded.extend(path for path in source.rglob("*") if path.is_file())
    elif source.is_file():
        expanded.append(source)
for path in sorted(set(expanded)):
    relative = path.relative_to(root)
    if "__pycache__" in relative.parts or path.suffix == ".pyc":
        continue
    source_hasher.update(str(relative).encode("utf-8"))
    source_hasher.update(b"\0")
    source_hasher.update(hashlib.sha256(path.read_bytes()).digest())
    source_files += 1

payload = {
    "schema_version": 7,
    "status": run_status,
    "exit_code": int(exit_code),
    "label": label,
    "started_at": started_at,
    "finished_at": finished_at or None,
    "source": {
        "source_root": source_root,
        "identity_method": "content_hash_without_vcs_metadata",
        "source_tree_sha256": source_hasher.hexdigest(),
        "source_files": source_files,
    },
    "target": {
        "device_required": "Ascend NPU",
        "requested_device": requested_device,
        "cpu_fallback_allowed": False,
        "preflight_log": preflight_log,
        "device_log": device_log,
    },
    "msprof": {
        "executable": msprof_bin,
        "version": msprof_version,
        "arguments": msprof_args,
        "aic_metrics": aic_metrics,
        "task_time": task_time,
        "msproftx": msproftx,
        "collector": "msprof dynamic CLI" if profile_stage else "msprof process",
        "profile_stage": profile_stage or None,
        "profile_mode": profile_mode if profile_stage else None,
        "profile_backend": profile_backend if profile_stage else None,
        "stages": stages if profile_stage else None,
        "profile_warmup": int(profile_warmup) if profile_stage else None,
        "profile_timeout_seconds": float(profile_timeout) if profile_stage else None,
        "actual_attach_arguments_in": control_report if profile_stage else None,
        "export_arguments": (
            [["--export=on", "--output=" + str(Path(profile_dir) / stage), "--summary-format=csv"]
             for stage in stages] if profile_stage == "all" else
            ["--export=on", "--output=" + profile_dir, "--summary-format=csv"] if profile_stage else None
        ),
    },
    "application": redacted_application,
    "artifacts": {
        "profile_dir": profile_dir, "runtime_log": runtime_log,
        "iteration_trace": profile_dir + ".iterations.jsonl" if profile_stage and profile_backend == "cpp" else None,
        "stage_report": stage_report if profile_stage else None,
        "control_report": control_report if profile_stage else None,
        "stage_summary": str(Path(manifest_path).parent.parent / (label + "-stage-summary.csv")) if profile_stage else None,
        "operator_types": str(Path(manifest_path).parent.parent / (label + "-operator-types.csv")) if profile_stage else None,
        "operator_tasks": str(Path(manifest_path).parent.parent / (label + "-operator-tasks.csv")) if profile_stage else None,
        "hotspots": str(Path(manifest_path).parent.parent / (label + "-hotspots.txt")) if profile_stage else None,
    },
    "claim_boundary": (
        "msprof is diagnostic evidence, not the latency baseline; retain "
        "separate unprofiled 3-warmup/10-measurement ordinary and DFlash runs"
    ),
}
if profile_backend == "cpp":
    import shutil
    executable = Path(shutil.which(application[0]) or application[0]).resolve()
    payload["application_executable"] = {
        "path": str(executable), "bytes": executable.stat().st_size,
        "sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
    }
Path(manifest_path).write_text(
    json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY
}

write_manifest "RUNNING" 0 ""
set +e
if [[ -n "$profile_stage" ]]; then
  "$python_bin" -B "$source_root/models/dflash_v1/msprof_cli.py" \
    --msprof-bin "$msprof_bin" --output "$profile_dir" \
    --stage "$profile_stage" --metrics "$aic_metrics" \
    --mode "$profile_mode" --backend "$profile_backend" \
    --timeout "$profile_timeout" --control-report "$control_report" \
    -- "${application[@]}" 2>&1 | tee "$runtime_log"
  msprof_status=${PIPESTATUS[0]}
  if ((msprof_status == 0)); then
    for collected_stage in "${collect_stages[@]}"; do
      export_dir="$profile_dir"
      if [[ "$profile_stage" == "all" ]]; then
        export_dir="$profile_dir/$collected_stage"
      fi
      "$msprof_bin" --export=on "--output=$export_dir" --summary-format=csv 2>&1 | tee -a "$runtime_log"
      msprof_status=${PIPESTATUS[0]}
      ((msprof_status == 0)) || break
    done
  fi
  if ((msprof_status == 0)); then
    "$python_bin" -B - "$profile_dir" "$stage_report" "$profile_stage" "$control_report" \
      "$summary_report" "$profile_mode" "$profile_backend" "${collect_stages[@]}" <<'PY' 2>&1 | tee -a "$runtime_log"
import csv
import json
import math
from pathlib import Path
import sys

root, report_path, stage, control_path, summary_path = sys.argv[1:6]
mode, backend = sys.argv[6:8]
stages = sys.argv[8:]
report = json.loads(Path(report_path).read_text(encoding="utf-8"))
control = json.loads(Path(control_path).read_text(encoding="utf-8"))
if (control.get("status") != "PASS_CONTROL"
        or control.get("collector") != "msprof dynamic CLI"
        or control.get("profile_stage") != stage
        or Path(control.get("profile_output", "")).resolve() != Path(root).resolve()
        or any(control.get(key) is not True for key in (
            "start_acknowledged", "stop_acknowledged", "quit_acknowledged", "capture_completed"))
        or any(control.get(key) != 0 for key in ("application_exit_code", "msprof_exit_code"))):
    raise SystemExit("control report does not prove successful msprof start/stop/quit")
if (report.get("status") != "PASS_CAPTURE"
        or report.get("collector") != "msprof dynamic CLI"
        or report.get("profile_stage") != stage
        or report.get("capture_windows") != len(stages)
        or report.get("operator_fallback_enabled") is not False
        or Path(report.get("profile_output", "")).resolve() != Path(root).resolve()):
    raise SystemExit("stage report does not prove the requested capture windows")
if (control.get("profile_mode", "dflash") != mode or control.get("profile_backend", "python") != backend
        or report.get("profile_mode", "dflash") != mode or report.get("profile_backend", "python") != backend):
    raise SystemExit("profile mode/backend does not match the requested route")
reports = report.get("captures", []) if stage == "all" else [report]
controls = control.get("captures", []) if stage == "all" else [control]
if stage == "all" and (report.get("stages") != stages or control.get("stages") != stages):
    raise SystemExit("all-stage order does not match the requested stages")
if len(reports) != len(stages) or len(controls) != len(stages):
    raise SystemExit("missing or extra stage reports")
summary = []
for selected, capture, handshake in zip(stages, reports, controls):
    destination = Path(root) / selected if stage == "all" else Path(root)
    expected = {
        "prefill": int(selected == "prefill"),
        "draft": int(selected in {"draft", "draft-verify", "decode-round"}),
        "target_verify": int(selected in {"verify", "draft-verify", "decode-round"}),
    }
    if mode == "ordinary":
        expected["target_decode"] = int(selected == "decode")
    if (capture.get("status") != "PASS_CAPTURE"
            or capture.get("collector") != "msprof dynamic CLI"
            or capture.get("profile_stage") != selected
            or capture.get("capture_windows") != 1
            or capture.get("captured_calls") != expected
            or capture.get("operator_rows_required") is not True
            or Path(capture.get("profile_output", "")).resolve() != destination.resolve()):
        raise SystemExit(f"{selected}: invalid stage capture report")
    gdr_calls = capture.get("captured_gdr_layer_calls")
    expected_gdr = {
        "verify": selected in {"verify", "draft-verify", "decode-round"},
        "commit": selected in {"accept-commit", "decode-round"},
    }
    if backend == "cpp":
        graph = "draft" if selected == "draft" else "target_" + selected
        graph_count = (report["prompt_tokens"] + 63) // 64 if selected == "prefill" else 1
        calls = capture.get("captured_graph_calls", {})
        expected_graphs = {graph: graph_count}
        if selected == "prefill" and capture.get("split_target_prefill_head") is True:
            expected_graphs = {"target_prefill_head": 1}
            pages = graph_count
            for name, width in (("target_prefill512", 8), ("target_prefill256", 4), ("target_prefill128", 2)):
                if name in calls:
                    count, pages = divmod(pages, width)
                    if count:
                        expected_graphs[name] = count
            if pages:
                expected_graphs[graph] = pages
        if calls != expected_graphs or report.get("runtime") != "AscendCL":
            raise SystemExit(f"{selected}: captured OM calls do not match the window")
        # The fused graph includes both GDR passes; no Python layer counters.
        gdr_calls = {"verify": None, "commit": None}
    elif (capture.get("gdr_backend") != "npu_chunk_gated_delta_rule_two_pass"
            or not isinstance(gdr_calls, dict) or set(gdr_calls) != set(expected_gdr)
            or any(isinstance(count, bool) or not isinstance(count, int)
                   or count < 0 or (count > 0) != expected_gdr[key]
                   for key, count in gdr_calls.items())):
        raise SystemExit(f"{selected}: chunk-GDR verify/commit counts do not match the window")
    if (handshake.get("profile_stage") != selected
            or Path(handshake.get("profile_output", "")).resolve() != destination.resolve()
            or handshake.get("msprof_exit_code") != 0
            or any(handshake.get(key) is not True for key in (
                "start_acknowledged", "stop_acknowledged", "quit_acknowledged", "capture_completed"))):
        raise SystemExit(f"{selected}: incomplete control handshake")
    rows = 0
    for path in destination.rglob("op_summary*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows += sum(1 for row in csv.DictReader(stream) if any(row.values()))
    if not rows:
        raise SystemExit(f"{selected}: msprof export produced no operator rows; inspect the raw PROF_* data")
    elapsed = capture.get("profiled_elapsed_ms")
    if (isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
            or not math.isfinite(elapsed) or elapsed < 0):
        raise SystemExit(f"{selected}: missing or invalid synchronized stage time")
    summary.append({
        "stage": selected, "profiled_elapsed_ms": elapsed,
        "profile_mode": mode, "profile_backend": backend,
        "stage_scope": capture.get("stage_scope", ""),
        "operator_rows": rows,
        "gdr_verify_layer_calls": gdr_calls["verify"],
        "gdr_commit_layer_calls": gdr_calls["commit"],
        "profile_output": str(destination),
    })
    print(f"PASS: one {selected} capture, {rows} exported operator rows")
with Path(summary_path).open("x", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
print(f"Stage timing summary: {summary_path}")
PY
    msprof_status=${PIPESTATUS[0]}
  fi
  if ((msprof_status == 0)); then
    "$python_bin" -B "$source_root/models/dflash_v1/msprof_summary.py" \
      --stage-summary "$summary_report" --output-dir "$output_root" --prefix "$label" \
      2>&1 | tee -a "$runtime_log"
    msprof_status=${PIPESTATUS[0]}
  fi
else
  "$msprof_bin" "${msprof_args[@]}" "${application[@]}" 2>&1 | tee "$runtime_log"
  msprof_status=${PIPESTATUS[0]}
fi
set -e
finished_at="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
if ((msprof_status == 0)); then
  write_manifest "PASS" "$msprof_status" "$finished_at"
else
  write_manifest "FAIL" "$msprof_status" "$finished_at"
fi
exit "$msprof_status"
