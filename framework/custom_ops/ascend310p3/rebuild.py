"""Compile the four rewritten graphs, retaining the other five receiver OMs and their bindings."""

import json
import mmap
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from assets import HERE, LOCK, checked, read, require, sha
from ge import file_path, model_type
from operators import draft_modules, install_sources


def execute(argv, folder, env, log):
    with (folder / log).open("x") as output:
        result = subprocess.run(argv, cwd=folder, env=env, stdout=output, stderr=subprocess.STDOUT)
    if result.returncode:
        with (folder / log).open(errors="replace") as output:
            detail = next((s.strip()[:700] for s in output if re.search(r"E[0-9]{5}|Error:|error:", s)), "")
        raise RuntimeError(f"{argv[0]} exited {result.returncode}; {detail} (see {folder / log})")


def draft_tiling_env(folder):
    # The measured host tilers append their plan via O_NOFOLLOW without O_CREAT.
    paths = {
        k: folder / name
        for k, name in (
            ("DFLASH_PLATFORM_DIAG_PATH", "platform.jsonl"),
            ("DFLASH_SCHEDULER_EVIDENCE_PATH", "schedule.jsonl"),
        )
    }
    for path in paths.values():
        path.touch(exist_ok=False)
    return dict(
        AI_RUN_DIR=str(folder),
        DFLASH_PLATFORM_DIAG_ROUTE="ATC",
        **{k: str(path) for k, path in paths.items()},
    )


def reusable_package(prior, gear, scratch, cann):
    old = prior / ("package-" + gear)
    project = old / "CustomOp"
    installed = old / "opp/vendors/customize"
    try:
        (preset,) = (
            p for p in read(project / "CMakePresets.json")["configurePresets"] if p["name"] == "default"
        )
        cache = preset["cacheVariables"]
        require(
            Path(cache["ASCEND_CANN_PACKAGE_PATH"]["value"]).resolve() == cann.resolve()
            and cache["ASCEND_COMPUTE_UNIT"]["value"] == "ascend310p",
            "different SDK or SoC",
        )
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            expected = Path(tmp)
            for part in ("op_host", "op_kernel"):
                (expected / part).mkdir()
            install_sources(expected, gear)
            for f in expected.rglob("*"):
                if f.is_file():
                    require(
                        f.read_bytes() == (project / f.relative_to(expected)).read_bytes(),
                        "source changed: " + f.name,
                    )
        stems = (
            [p.stem for p in (HERE / "target/op_kernel").glob("*.cpp")]
            if gear == "target"
            else [s for *_, s in draft_modules(int(gear))]
        )
        for stem in stems:
            objects = list((installed / "op_impl/ai_core/tbe/kernel/ascend310p" / stem).glob("*.o"))
            require(
                objects and all(sha(f) == read(f.with_suffix(".json"))["sha256"] for f in objects),
                "missing or changed compiled kernel: " + stem,
            )
        return installed
    except (ValueError, KeyError, OSError) as exc:
        print(f"Rebuilding package {gear}: {exc}", flush=True)
        return None


def externalize(model, folder, memo):
    aliases = folder / "payloads"
    aliases.mkdir()
    declared = {}
    for node in model.graph[0].op:
        if node.type != "FileConstant":
            continue
        src = file_path(node).resolve(strict=True)
        if src not in memo:
            memo[src] = sha(src)
        name = "q35w_" + memo[src]
        link = aliases / name
        if name not in declared:
            link.symlink_to(src)
            declared[name] = (src, memo[src], src.stat().st_size)
        node.attr["file_path"].s = os.fsencode(link)
    require(declared, "missing external weights")
    return declared


def compiled_weights(folder, declared):
    result = {}
    for root in (folder / "weight", folder / "model/weight"):
        for p in root.rglob("*"):
            if p.is_file() and p.stat().st_size:
                v = (p, sha(p), p.stat().st_size)
                require(
                    p.name not in result or result[p.name][1:] == v[1:], "ambiguous emitted weight " + p.name
                )
                result[p.name] = v
    with (
        (folder / "compiled.json").open("rb") as f,
        mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        names = {v[0].decode() for v in re.finditer(rb"q35w_[0-9a-f]{64}", data)}
    for name in names & declared.keys():
        require(
            name not in result or result[name][1:] == declared[name][1:], "changed external alias " + name
        )
        result[name] = declared[name]
    require(result, "ATC produced no external weights")
    return result


def build_packages(out, env, reuse=None):
    packages = {}
    for gear in ("16", "64", "target"):
        found = reusable_package(reuse, gear, out, Path(env["CANN_ROOT"])) if reuse else None
        if found:
            packages[gear] = str(found)
            print("Reusing verified CANN package", gear, flush=True)
            continue
        print("Building CANN package", gear, flush=True)
        dest = out / ("package-" + gear)
        execute(
            [sys.executable, "-B", HERE / "operators.py", gear, dest], out, env, "package-" + gear + ".log"
        )
        packages[gear] = str(dest / "opp/vendors/customize")
    return packages


def compile_graph(role, gear, path, *, external, out, env, packages, cls, memo):
    atc = Path(env["CANN_ROOT"]) / "bin/atc"
    folder = out / role
    folder.mkdir()
    cache = folder / "cache"
    cache.mkdir()
    active = dict(
        env,
        ASCEND_CUSTOM_OPP_PATH=os.pathsep.join(
            filter(None, (packages[gear], env.get("ASCEND_CUSTOM_OPP_PATH")))
        ),
        ASCEND_CACHE_PATH=str(cache),
        ASCEND_WORK_PATH=str(folder),
    )
    if gear != "target":
        active.update(draft_tiling_env(folder))
    if external:
        model = cls.FromString(path.read_bytes())
        declared = externalize(model, folder, memo)
        path = folder / "external.air"
        path.write_bytes(model.SerializeToString(deterministic=True))
        del model
    print("Compiling OM", role, flush=True)
    prefix = folder / "model"
    argv = [
        atc,
        "--mode=0",
        "--framework=1",
        "--model=" + str(path),
        "--output=" + str(prefix),
        "--soc_version=Ascend310P3",
        "--precision_mode=must_keep_origin_dtype",
        *(["--external_weight=1"] if external else ["--deterministic=0"] if gear != "target" else []),
    ]
    execute(argv, folder, active, "atc.log")
    if gear != "target":
        schedules = [json.loads(s) for s in (folder / "schedule.jsonl").read_text().splitlines() if s]
        require(
            schedules and all(s["route"] == "ATC" and s["selected_block_dim"] == 8 for s in schedules),
            "unexpected native Draft tiling for " + role,
        )
    om = prefix.with_suffix(".om")
    weights = {}
    if external:
        execute(
            [atc, "--mode=1", "--om=" + str(om), "--json=" + str(folder / "compiled.json")],
            folder,
            active,
            "inspect.log",
        )
        weights = compiled_weights(folder, declared)
    return om, weights


def rebuild(trial, archived, air, out, env, reuse=None):
    if reuse:
        require(
            reuse.parent == out.parent and reuse != out and reuse.name.startswith("best310p3-"),
            "expected a previous build under the same runs directory",
        )
        prev = read(reuse / "result.json")
        require(
            prev["rebuilt"] and prev["reference_plan_sha256"] == LOCK["plan_sha256"], "different prior build"
        )
    packages = build_packages(out, env, reuse)
    base = read(checked(read(checked(trial["sources"]["down"]))["baseline"]))
    cls = model_type(checked(base["baseline"]).parent / "cann-ge.desc")
    lines = archived.read_text().splitlines()
    memo = {}
    for role, gear, source in (
        ("draft", "16", "top16-c16"),
        ("draft_static64", "64", "top16-c64"),
        ("target_prefill128", "target", "down-m128"),
        ("target_prefill512", "target", "down-m512"),
    ):
        om, weights = compile_graph(
            role,
            gear,
            air / (source + ".air"),
            external=gear == "target",
            out=out,
            env=env,
            packages=packages,
            cls=cls,
            memo=memo,
        )
        tag = ["static_gear64"] if role == "draft_static64" else ["graph", role]
        (i,) = (i for i, line in enumerate(lines) if shlex.split(line)[: len(tag)] == tag)
        lines[i] = " ".join([*tag, json.dumps(str(om)), sha(om)])
        if gear == "target":
            end = lines.index("end", i)
            first = next(j for j in range(i + 1, end) if lines[j].startswith("W "))
            lines[first:end] = [
                "W " + json.dumps(n) + " " + json.dumps(str(p)) + f" {digest} {size}"
                for n, (p, digest, size) in sorted(weights.items())
            ]
    plan = out / "rebuilt.plan"
    plan.write_text("\n".join(lines) + "\n")
    return plan
