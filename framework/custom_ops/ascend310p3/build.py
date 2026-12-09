"""Build the fixed nine-OM 310P3 plan in a new directory from the receiver and model checkpoints."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from assets import HERE, LOCK, read, receiver_env, require, sha
from cold_target import target_sources
from down import apply_down
from gate import K, N, fuse, pairs
from ge import file_path, model_type
from prefill import widen
from rebuild import build_packages, compile_graph
from verify import build_runner, verify_plan


PREFILL = {64: "target_prefill", **{m: f"target_prefill{m}" for m in (128, 256, 512)}}


def export_gate_panels(graph, folder, width, panels=None):
    """The receiver supplies K32-major B tiles. Group N tiles for one output panel at a time."""
    nodes = {n.name: n for n in graph.op}
    if panels is None:
        folder.mkdir()
        panels = {}
    for i, entry in pairs(graph).items():
        weights = [file_path(nodes[entry[name]["weight"]]) for name in ("gate", "up")]
        signature = (width, *(sha(src) for src in weights))
        if str(i) in panels:
            require(
                panels[str(i)]["signature"] == signature, f"Prefill and Verify Gate/Up differ at layer {i}"
            )
            continue
        path = folder / f"gate_up_{i}.i8"
        with path.open("xb") as f:
            for src in weights:
                data = np.memmap(src, np.int8, "r", shape=(K // 32, N // width, width // 16, 16, 32))
                data.transpose(1, 0, 2, 3, 4).copy().tofile(f)
        panels[str(i)] = {"path": str(path), "signature": signature}
    return panels


def target_graphs(cls, manifest, root, air):
    result = {}
    panels = None
    for role, model, abi in target_sources(cls, manifest, root, air):
        if role in ("target_prefill", "target_verify"):
            panels = export_gate_panels(model.graph[0], air / "panels128", 128, panels)
            layers = fuse(model, abi, panels, m64_width=128)
            if role == "target_prefill":
                body_layers = layers
        (air / (role + ".air")).write_bytes(model.SerializeToString(deterministic=True))
        result[role] = abi
        print("Prepared AIR", role, flush=True)
    for width in (128, 256, 512):
        model = cls.FromString((air / "target_prefill.air").read_bytes())
        abi, ops = widen(model, result["target_prefill"], body_layers, panels, pages=width // 64)
        gate = {128: "TargetGateUpPanel", 256: "TargetGateUpQuad", 512: "TargetGateUpStream"}[width]
        require(
            ops[gate] == 32
            and ops["ChunkGatedDeltaRule"] == 24 * (width // 64)
            and ops["CacheUpdate"] == 16 * (width // 64),
            f"incomplete M{width} Prefill",
        )
        if width != 256:
            apply_down(model, width, "nz-nk")
        role = PREFILL[width]
        (air / (role + ".air")).write_bytes(model.SerializeToString(deterministic=True))
        result[role] = abi
        print("Prepared AIR", role, flush=True)
    return result


def write_plan(out, models, abis):
    require(set(models) == set(abis) == set(LOCK["graphs"]), "incomplete optimized model set")
    # The C++ plan declares the maximum feature extent. It binds 16 or 64 for the selected static Draft OM.
    small, large = abis["draft"], abis["draft_static64"]
    require(
        small["inputs"][0]["shape"] == [1, 16, 28160]
        and large["inputs"][0]["shape"] == [1, 64, 28160]
        and small["inputs"][1:] == large["inputs"][1:]
        and small["outputs"] == large["outputs"],
        "incompatible static Draft ABIs",
    )
    lines = [
        "qwen35-dflash-chunk-v4",
        "capacity 2048 248320",
        "draft_prefill_policy static_draft16_64_oms",
        "prefill_residency all",
    ]
    for role in (
        "target_prefill",
        "target_verify",
        "draft",
        "draft_context64",
        "target_prefill_head",
        "target_prefill128",
        "target_prefill256",
        "target_prefill512",
    ):
        om, weights = models[role]
        require(
            bool(weights) == (role in PREFILL.values()), "unexpected external weight bindings for " + role
        )
        lines.append(f"graph {role} {json.dumps(str(om), ensure_ascii=False)} {sha(om)}")
        abi = abis[role]
        if role == "draft":
            alt, _ = models["draft_static64"]
            lines.append(f"static_gear64 {json.dumps(str(alt), ensure_ascii=False)} {sha(alt)}")
            abi = large
        for marker, side in (("I", "inputs"), ("O", "outputs")):
            for v in abi[side]:
                lines.append(
                    " ".join(map(str, [marker, v["name"], v["dtype"], len(v["shape"]), *v["shape"]]))
                )
        for n, (p, h, size) in sorted(weights.items()):
            lines.append(f"W {json.dumps(n)} {json.dumps(str(p), ensure_ascii=False)} {h} {size}")
        lines.append("end")
    plan = out / "combined.plan"
    tmp = out / "combined.plan.tmp"
    tmp.write_text("\n".join([*lines, "done", ""]))
    tmp.replace(plan)
    return plan


def descriptor(out, cann):
    schema = cann / "include/proto/ge_ir.proto"
    path = out / "cann-ge.desc"
    protoc = shutil.which("protoc")
    if not protoc:
        import importlib.util

        torch = importlib.util.find_spec("torch")
        bundled = Path(torch.origin).parent / "bin/protoc" if torch and torch.origin else None
        protoc = str(bundled) if bundled and bundled.is_file() else None
    cmd = [protoc] if protoc else [sys.executable, "-m", "grpc_tools.protoc"]
    subprocess.run(
        [
            *cmd,
            "-I" + str(schema.parent),
            "--include_imports",
            "--descriptor_set_out=" + str(path),
            str(schema),
        ],
        check=True,
    )
    return path


def build(out, verify, ordinary_baseline=None):
    cann = Path(os.environ["CANN_ROOT"]).resolve(strict=True)
    model_python = os.environ.get("MODEL_PYTHON", sys.executable)
    for name in ("TARGET_DIR", "DRAFT_W8A16_DIR", "RECEIVER_AIR_MANIFEST"):
        require(os.environ.get(name), "missing build input " + name)
        os.environ[name] = str(Path(os.environ[name]).resolve(strict=True))
    require(
        not out.exists() or out.is_dir() and not any(out.iterdir()), "expected a new or empty build directory"
    )
    out.mkdir(parents=True, exist_ok=True)
    print("BUILD", out, flush=True)
    air = out / "air"
    air.mkdir()
    os.environ.update(AI_RUN_DIR=str(out), ASCEND_WORK_PATH=str(out), ASCEND_CACHE_PATH=str(out / "cache"))
    desc = descriptor(out, cann)
    cls = model_type(desc)
    source = Path(os.environ["RECEIVER_AIR_MANIFEST"])
    manifest = read(source)
    env = receiver_env(manifest)
    print("Receiver", source, "\nOPP", env["ASCEND_CUSTOM_OPP_PATH"], flush=True)
    abis = target_graphs(cls, manifest, source.parent, air)
    for gear in (16, 64):
        subprocess.run([model_python, "-B", "-u", HERE / "cold_draft.py", air, desc, str(gear)], check=True)
        draft = read(air / f"draft{gear}.json")
        abis.update(draft)
        print("Prepared AIR", ", ".join(draft), flush=True)
    require(set(abis) == set(LOCK["graphs"]), "missing generated AIR")
    packages = build_packages(out, env)
    models, memo = {}, {}
    for role in abis:
        gear = (
            "16" if role == "draft" else "64" if role in ("draft_static64", "draft_context64") else "target"
        )
        models[role] = compile_graph(
            role,
            gear,
            air / (role + ".air"),
            external=role in PREFILL.values(),
            out=out,
            env=env,
            packages=packages,
            cls=cls,
            memo=memo,
        )
    runner = build_runner(out, env)
    plan = write_plan(out, models, abis)
    print("BUILT_310P3", plan, flush=True)
    if verify:
        batch = out / "prompts.txt"
        subprocess.run([model_python, "-B", HERE / "cold_draft.py", "--prompt-batch", batch], check=True)
        state = {}
        verify_plan(runner, plan, batch, out, env, state, ordinary_baseline)
        (out / "verification.json").write_text(json.dumps(state, indent=2))
        print("VERIFIED_310P3", out / "verification.json", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="new or empty build directory")
    p.add_argument("--verify", action="store_true", help="also verify the frozen 20-prompt protocol")
    p.add_argument(
        "--ordinary-baseline",
        type=Path,
        metavar="RUNNER_INDEX",
        help="read the ordinary timings from a saved batch during verification",
    )
    args = p.parse_args()
    if args.ordinary_baseline and not args.verify:
        p.error("--ordinary-baseline requires --verify")
    baseline = args.ordinary_baseline.resolve(strict=True) if args.ordinary_baseline else None
    with tempfile.TemporaryDirectory(prefix="q35-", dir="/tmp") as scratch:
        os.environ.update(TMPDIR=scratch, TMP=scratch, TEMP=scratch)
        build(args.out.resolve(), args.verify, baseline)
