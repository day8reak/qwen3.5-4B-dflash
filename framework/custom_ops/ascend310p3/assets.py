"""Read the receiver's public artifact manifests and reproduce the measured CANN environment."""

import hashlib
import json
import os
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "release.json").read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def checked(ref):
    p = Path(ref["path"])
    require(
        p.is_absolute() and p.stat().st_size == ref["bytes"] and sha(p) == ref["sha256"],
        f"artifact size or SHA-256 differs: {p}",
    )
    return p


def stage(folder, name):
    item = read(checked(read(folder / "stages.json")[name]))
    require(item["name"] == name and item["status"] == "PASS", f"incomplete stage {name}")
    return item


def dynamic_environment(original, dynamic):
    env = dict(os.environ, ASCEND_CUSTOM_OPP_PATH=os.pathsep.join(original))
    libs = [str(Path(p) / "op_api/lib") for p in original if (Path(p) / "op_api/lib").is_dir()]
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        dict.fromkeys(libs + env.get("LD_LIBRARY_PATH", "").split(os.pathsep))
    )
    # Apply the installed package's public environment script in a child shell.
    keys = ("ASCEND_CUSTOM_OPP_PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "PATH", "ASCEND_OPP_PATH")
    code = 'source "$1" >&2 || exit $?; shift; for k; do printf "%s=%s\\0" "$k" "${!k-}"; done'
    data = subprocess.check_output(
        ["bash", "--noprofile", "--norc", "-c", code, "env", dynamic, *keys], env=env
    )
    env.update(v.split("=", 1) for v in os.fsdecode(data).split("\0") if v)
    return env


def receiver_env(manifest):
    """Bind the native providers for this receiver without consulting a run directory."""
    explicit = os.getenv("DFLASH_TARGET_OPP_PATH")
    paths = list(
        dict.fromkeys(
            Path(v).resolve(strict=True)
            for v in (explicit or os.environ.get("ASCEND_CUSTOM_OPP_PATH", "")).split(os.pathsep)
            if v
        )
    )
    if not explicit:
        # The receiver records the public prototypes used for its seven-input GDR and ADN.
        # The shared server also installs a six-input GDR under a different root.
        shared = {"customize_dynamic", "customize_scatter", "customize_quantMatmul"}
        paths = [p for p in paths if p.name in shared]
        require(
            {p.name for p in paths} == shared,
            "source the DynamicQuant, tensor CacheUpdate and quant matmul packages",
        )
        prototypes = (manifest.get("operator_preflight") or {}).get("ge_prototypes", [])
        require(
            prototypes, "missing receiver prototypes; set DFLASH_TARGET_OPP_PATH to the native package roots"
        )
        for item in prototypes:
            header = Path(item["prototype_path"]).resolve(strict=True)
            require(sha(header) == item["prototype_sha256"], "different receiver prototype: " + str(header))
            paths.append(header.parents[2])
    paths = list(dict.fromkeys(paths))
    (dynamic,) = (p for p in paths if p.name == "customize_dynamic")
    providers = [str(p) for p in paths if p != dynamic]
    env = dynamic_environment(providers, dynamic / "bin/set_env.bash")
    env["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join([str(dynamic), *providers])
    return env


def bindings(archive):
    trial = read(archive / "result.json")
    require(trial["status"] == "MEASURED_COMBINED_EXACT", "expected the completed combined trial")
    down = read(checked(trial["sources"]["down"]))
    four = read(checked(down["baseline"]))
    wide = checked(four["baseline"]).parent
    previous = checked(read(wide / "result.json")["baseline"]).parent
    narrow = checked(read(previous / "result.json")["baseline"]).parent
    packages = [stage(root, "atc")["contract"]["inputs"] for root in (wide, previous, narrow)]
    native = packages[0][2]
    require(native == packages[1][2], "different native providers for the wide graphs")
    dynamic = checked(native["script"])
    original = [str(Path(p)) for p in native["order"] if Path(p) != dynamic.parents[1]]
    env = dynamic_environment(original, dynamic)
    roots = [down["package"]["root"], *(p[-1] for p in packages), *native["order"]]
    require(all(Path(p).is_dir() for p in roots), "missing measured CANN operator package")
    env["ASCEND_CUSTOM_OPP_PATH"] = os.pathsep.join(roots)
    return trial, env
