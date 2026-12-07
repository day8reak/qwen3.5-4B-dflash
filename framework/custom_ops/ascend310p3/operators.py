"""Build a private C16 Draft, C64 Draft or Target package from the selected first-party sources."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from assets import HERE, read, require


STEMS = {
    "down": "DownPanel",
    "gate_up": "GatePanel",
    "q": "QPanel",
    "o": "OPanel",
    "kv": "KvPanel",
    "fc": "FcPanel",
}
INCLUDE = re.compile(rb'^\s*#\s*include\s*"([^"]+)"', re.M)


def draft_modules(gear):
    require(gear in (16, 64), "expected a C16 or C64 Draft")
    for role, suffix in STEMS.items():
        variant = role + str(gear) if role in ("fc", "kv") else role
        suffix = "FcPackedPanel" if variant == "fc64" else suffix
        stem = "d_flash_" + re.sub(r"(?<!^)([A-Z])", r"_\1", suffix).lower()
        yield role, HERE / "draft" / variant, "DFlash" + suffix, stem


def headers(file):
    refs = {}
    pending = [file]
    while pending:
        for name in INCLUDE.findall(pending.pop().read_bytes()):
            name = name.decode()
            local = file.parent / name
            if not local.is_file():
                local = HERE / "draft/common" / name
            if local.is_file() and name not in refs:
                refs[name] = local
                pending.append(local)
    return refs


def install_sources(project, gear):
    if gear == "target":
        for part in ("op_host", "op_kernel"):
            for file in (HERE / "target" / part).iterdir():
                shutil.copyfile(file, project / part / file.name)
        return
    seen = {}
    for _, folder, _, stem in draft_modules(int(gear)):
        for part, source in (("op_host", "host.cpp"), ("op_kernel", "kernel.cpp")):
            path = folder / source
            content = path.read_bytes()
            renamed_scheduler = False
            for name, header in headers(path).items():
                target = name
                if name == "transfer_spec.h":
                    target = stem + "_transfer_spec.h"
                    if part == "op_host":
                        content = f"#define transfer_panel {stem}_geometry\n".encode() + content
                if name == "scheduler_evidence.h" and part == "op_host":
                    target = stem + "_scheduler.h"
                    renamed_scheduler = True
                if target != name:
                    content = content.replace(f'#include "{name}"'.encode(), f'#include "{target}"'.encode())
                dest = project / part / target
                data = header.read_bytes()
                require(seen.setdefault(dest, data) == data, f"conflicting include {target}")
                dest.write_bytes(data)
            if renamed_scheduler:
                content = f"#define dflash_scheduler {stem}_scheduler\n".encode() + content
            (project / part / (stem + ".cpp")).write_bytes(content)


def build(gear, out, cann):
    out.mkdir(parents=True, exist_ok=False)
    schema = (
        [op for f in sorted((HERE / "target").glob("*.json")) for op in read(f)]
        if gear == "target"
        else [dict(read(HERE / "draft/schema.json"), op=op) for _, _, op, _ in draft_modules(int(gear))]
    )
    spec = out / "operators.json"
    spec.write_text(json.dumps(schema))
    project = out / "CustomOp"
    tool = shutil.which("msopgen")
    require(tool, "source the CANN environment before building")
    with open(tool, "rb") as f:
        interpreter = f.readline(256)
    generator = (
        [sys.executable, tool] if interpreter.startswith(b"#!") and b"python" in interpreter else [tool]
    )
    for i, op in enumerate(schema):
        subprocess.run(
            [
                *generator,
                "gen",
                "-i",
                spec,
                "-c",
                "ai_core-Ascend310P3",
                "-lan",
                "cpp",
                "-out",
                project,
                "-op",
                op["op"],
                *(["-m", "1"] if i else []),
            ],
            check=True,
        )
    install_sources(project, gear)
    preset = project / "CMakePresets.json"
    data = read(preset)
    (default,) = (v for v in data["configurePresets"] if v["name"] == "default")
    cache = default["cacheVariables"]
    for k, v in dict(
        ASCEND_CANN_PACKAGE_PATH=str(cann),
        ASCEND_COMPUTE_UNIT="ascend310p",
        ASCEND_PYTHON_EXECUTABLE=sys.executable,
        ENABLE_BINARY_PACKAGE="True",
        ENABLE_SOURCE_PACKAGE="True",
        ENABLE_CROSS_COMPILE="False",
        ASCEND_PACK_SHARED_LIBRARY="False",
    ).items():
        cache[k]["value"] = v
    preset.write_text(json.dumps(data))
    opts = []
    for k, rec in cache.items():
        value = rec.get("value") if isinstance(rec, dict) else rec
        if isinstance(value, str):
            value = value.replace("${sourceDir}", str(project))
        opts.append(f"-D{k}={value}")
    build_dir = out / "build"
    subprocess.run(
        [
            "cmake",
            "-S",
            project,
            "-B",
            build_dir,
            "-G",
            default["generator"],
            *opts,
            "-DCMAKE_INSTALL_PREFIX=" + str(project / "build_out"),
        ],
        check=True,
    )
    for target in ("binary", "package"):
        subprocess.run(["cmake", "--build", build_dir, "--target", target, "--parallel", "2"], check=True)
    (installer,) = (project / "build_out").glob("custom_opp_*.run")
    dest = out / "opp"
    dest.mkdir()
    subprocess.run(["bash", installer, "--install-path=" + str(dest)], check=True)
    print("OPP", dest / "vendors/customize")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gear", choices=("16", "64", "target"))
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.gear, a.output.resolve(), Path(os.environ["CANN_ROOT"]).resolve(strict=True))
