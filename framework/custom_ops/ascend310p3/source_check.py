"""Reproduce the final graph edits and check the source files selected by the receiver's compiler."""

import argparse
import hashlib
from pathlib import Path
import tempfile

from assets import HERE, LOCK, canonical, checked, read, require, sha, stage
from down import apply_down
from gate import fuse
from ge import model_type
from head import build_top16, head_inputs, native_template, pack_head
from operators import draft_modules, headers
from prefill import widen


def check_draft_sources(gear):
    sources = {}
    for role, source, _, _ in draft_modules(gear):
        sources[role] = {}
        for kind, path in (("host", source / "host.cpp"), ("device", source / "kernel.cpp")):
            sources[role][kind] = {"cpp": sha(path), "headers": {k: sha(v) for k, v in headers(path).items()}}
    require(
        hashlib.sha256(canonical(sources)).hexdigest() == LOCK["draft_sources_sha256"][str(gear)],
        f"C{gear} Draft compiler inputs differ from the verified release",
    )


def check_target_sources(files):
    for entry in files:
        if not isinstance(entry, dict) or "path" not in entry:
            continue
        name = Path(entry["path"])
        relative = (
            Path(name.parent.name) / name.name
            if name.parent.name in ("op_host", "op_kernel")
            else Path(name.name)
        )
        require(sha(HERE / "target" / relative) == entry["sha256"], "Target source differs: " + str(relative))


def check_air(model, ref, label, output=None):
    data = model.SerializeToString(deterministic=True)
    require(hashlib.sha256(data).hexdigest() == ref["sha256"], "AIR differs: " + label)
    if output is not None:
        (output / (label + ".air")).write_bytes(data)
    print("AIR", label, "identical", ref["sha256"][:12], flush=True)


def check_sources(trial, temp_parent, output=None):
    heads_file = checked(trial["sources"]["heads"])
    down_file = checked(trial["sources"]["down"])
    four = read(checked(read(down_file)["baseline"]))
    m512 = checked(four["baseline"]).parent
    m256 = checked(read(m512 / "result.json")["baseline"]).parent
    m128 = checked(read(m256 / "result.json")["baseline"]).parent
    cls = model_type(m512 / "cann-ge.desc")

    def load(ref):
        return cls.FromString(checked(ref).read_bytes())

    for root, package in ((m128, "panel-package"), (m256, "quad-package"), (m512, "quad-package")):
        check_target_sources(stage(root, package)["contract"]["inputs"])
    check_target_sources(stage(down_file.parent, "down-operator")["contract"]["inputs"][0])
    gate_root = checked(read(m128 / "result.json")["baseline"]).parent
    for role in ("body", "verify"):
        rec = stage(gate_root, "air-" + role)
        original, _, panels = rec["contract"]["inputs"][:3]
        model = load(original)
        fused = rec["result"]
        layers = fuse(model, fused["abi"], panels)
        require(layers == fused["layers"], "Gate/Up layer map differs")
        check_air(model, fused["air"], "gate-" + role, output)
    body = stage(gate_root, "air-body")["result"]
    panels = stage(gate_root, "panels-verify")["result"]
    for width, root, gate in (
        (128, m128, "TargetGateUpPanel"),
        (256, m256, "TargetGateUpQuad"),
        (512, m512, "TargetGateUpStream"),
    ):
        model = load(body["air"])
        abi, counts = widen(model, body["abi"], body["layers"], panels, pages=width // 64)
        expected = stage(root, "air")["result"]
        require(
            abi == expected["abi"]
            and all(
                counts[k] == want
                for k, want in {
                    gate: 32,
                    "QuantBatchMatmulV4444": 184,
                    "CacheUpdate": 16 * (width // 64),
                    "ChunkGatedDeltaRule": 24 * (width // 64),
                    "AdnFusedInferAttention": 8 * (width // 64),
                }.items()
            ),
            f"different M{width} public graph contract",
        )
        if output is not None:
            (output / f"prefill-m{width}.air").write_bytes(model.SerializeToString(deterministic=True))
        print(f"PREFILL M{width} ABI, 32 Gate/Up, ordered page writes and GDR PASS", flush=True)
    template = native_template(load(stage(gate_root, "air-verify")["result"]["air"]), 2560, 248320)
    packed_hashes = None
    for gear in (16, 64):
        name = "c" + str(gear)
        formal = stage(heads_file.parent, "draft16-" + name)
        check_draft_sources(gear)
        model = load(formal["contract"]["inputs"][0])
        embedding, files = head_inputs(model)
        if packed_hashes is None:
            with tempfile.TemporaryDirectory(dir=temp_parent) as scratch:
                packed = pack_head(embedding, Path(scratch) / "packed")
                packed_hashes = {k: sha(v) for k, v in packed.items()}
        require(
            {k: sha(v) for k, v in files.items()} == packed_hashes, f"Head weight packing differs for C{gear}"
        )
        build_top16(model, template, files)
        check_air(model, formal["result"]["air"], "top16-" + name, output)
    for width, mode in ((128, "packed64x32"), (512, "packed32x64")):
        record = stage(down_file.parent, f"m{width}-full-{mode}-air")
        original, layout = record["contract"]["inputs"][:2]
        model = load(original)
        apply_down(model, width, layout["layout"])
        check_air(model, record["result"]["air"], "down-m" + str(width), output)
    print(
        "SOURCE PASS: Draft C16/C64, Target Gate/Up and Down, native INT8 panels and final AIRs", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new directory for the four final graph rewrites")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    check_sources(read(args.archive / "result.json"), args.output, args.output)
