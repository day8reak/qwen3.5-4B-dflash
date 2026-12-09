"""Cold-build regressions for B layout and for the nine-graph C++ plan."""

import json
from pathlib import Path
import shlex
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework/custom_ops/ascend310p3"))
import build as builder
from assets import LOCK, sha
from gate import pack_matrix


def test_fresh_gate_up_panels_match_logical_matrix(tmp_path, monkeypatch):
    k, n, width = 64, 128, 32
    monkeypatch.setattr(builder, "K", k)
    monkeypatch.setattr(builder, "N", n)
    rng = np.random.default_rng(841)
    tables, nodes, expected = {}, [], []
    for name in ("gate", "up"):
        logical = rng.integers(-127, 128, (k, n), dtype=np.int8)
        path = tmp_path / name
        logical.T.reshape(n // 16, 16, k // 32, 32).transpose(2, 0, 1, 3).tofile(path)
        expected.append(pack_matrix(logical, width).tobytes())
        nodes.append(
            SimpleNamespace(
                name=name, type="FileConstant", attr={"file_path": SimpleNamespace(s=bytes(path))}
            )
        )
        tables[name] = {"weight": name}
    monkeypatch.setattr(builder, "pairs", lambda graph: {0: tables})
    graph = SimpleNamespace(op=nodes)
    panels = builder.export_gate_panels(graph, tmp_path / "panels", width)
    assert Path(panels["0"]["path"]).read_bytes() == b"".join(expected)
    assert builder.export_gate_panels(graph, tmp_path / "panels", width, panels) is panels
    with (tmp_path / "gate").open("r+b") as changed:
        first = changed.read(1)[0]
        changed.seek(0)
        changed.write(bytes([first ^ 1]))
    with pytest.raises(ValueError, match="Gate/Up differ at layer 0"):
        builder.export_gate_panels(graph, tmp_path / "panels", width, panels)


def test_cold_m64_and_wide_graphs_use_the_same_n128_panels(tmp_path, monkeypatch):
    from unittest.mock import Mock

    model = Mock()
    model.graph = [object()]
    model.SerializeToString.return_value = b"graph"
    abi = {"inputs": []}
    roles = ("target_verify", "target_prefill_head", "target_prefill")
    monkeypatch.setattr(builder, "target_sources", lambda *args: ((role, model, abi) for role in roles))
    panels = {"0": {"path": "shared"}}
    packed = Mock(return_value=panels)
    fused = Mock(return_value={"0": {"fused": "mlp"}})
    monkeypatch.setattr(builder, "export_gate_panels", packed)
    monkeypatch.setattr(builder, "fuse", fused)

    def wide(graph, inputs, layers, weights, *, pages):
        assert weights is panels
        return abi, {
            **dict.fromkeys(("TargetGateUpPanel", "TargetGateUpQuad", "TargetGateUpStream"), 32),
            "ChunkGatedDeltaRule": 24 * pages,
            "CacheUpdate": 16 * pages,
        }

    monkeypatch.setattr(builder, "widen", wide)
    monkeypatch.setattr(builder, "apply_down", lambda *args: None)
    builder.target_graphs(SimpleNamespace(FromString=lambda buf: model), {}, tmp_path, tmp_path)
    assert [c.args[1:] for c in packed.call_args_list] == [
        (tmp_path / "panels128", 128, None),
        (tmp_path / "panels128", 128, panels),
    ]
    assert len(fused.call_args_list) == 2
    assert all(c.args[2] is panels and c.kwargs == {"m64_width": 128} for c in fused.call_args_list)


def test_build_without_run_archives(tmp_path, monkeypatch):
    # Stand in for model export, the three CANN packages and ATC. Exercise orchestration, paths and real plan writing.
    for name in ("TARGET_DIR", "DRAFT_W8A16_DIR", "CANN_ROOT"):
        monkeypatch.setenv(name, str(tmp_path))
    manifest = tmp_path / "air-manifest.json"
    manifest.write_text("{}")
    monkeypatch.setenv("RECEIVER_AIR_MANIFEST", str(manifest))
    monkeypatch.setattr(builder, "receiver_env", lambda manifest: {"ASCEND_CUSTOM_OPP_PATH": "fixture"})
    monkeypatch.setenv("AI_RUN_DIR", str(tmp_path / "absent-old-workspace"))

    def abi(rows):
        return {
            "inputs": [dict(name="features", dtype="float16", shape=[1, rows, 28160])],
            "outputs": [dict(name="draft_top1", dtype="int64", shape=[1, 15])],
        }

    abis = {role: abi(16 if role == "draft" else 64) for role in LOCK["graphs"]}
    out = tmp_path / "fresh build"

    def export(argv, *, check):
        assert check
        assert Path(argv[3]).name == "cold_draft.py"
        gear = int(argv[-1])
        roles = ("draft",) if gear == 16 else ("draft_static64", "draft_context64")
        (Path(argv[4]) / f"draft{gear}.json").write_text(json.dumps({k: abis[k] for k in roles}))
        for k in roles:
            (Path(argv[4]) / (k + ".air")).write_text(k)

    monkeypatch.setattr(builder.subprocess, "run", export)
    monkeypatch.setattr(builder, "descriptor", lambda *a: None)
    monkeypatch.setattr(builder, "model_type", lambda desc: None)

    def targets(cls, exported, root, air):
        result = {k: v for k, v in abis.items() if k.startswith("target_")}
        for k in result:
            (air / (k + ".air")).write_text(k)
        return result

    monkeypatch.setattr(builder, "target_graphs", targets)
    monkeypatch.setattr(builder, "build_packages", lambda *_: {k: k for k in ("16", "64", "target")})

    def compile_graph(role, gear, path, *, external, packages, **kw):
        assert path.read_text() == role and kw["out"] == out and gear in packages
        assert gear == ("16" if role == "draft" else "64" if role.startswith("draft_") else "target")
        model = out / (role + ".om")
        model.write_bytes(role.encode())
        return model, {"weight": (model, sha(model), model.stat().st_size)} if external else {}

    monkeypatch.setattr(builder, "compile_graph", compile_graph)
    monkeypatch.setattr(builder, "build_runner", lambda *a: out / "runner")
    builder.build(out, False)
    rows = [shlex.split(s) for s in (out / "combined.plan").read_text().splitlines()]
    assert len([r for r in rows if r[0] == "W"]) == 4
    assert {r[1] for r in rows if r[0] == "graph"} == set(LOCK["graphs"]) - {"draft_static64"}
    static = next(i for i, row in enumerate(rows) if row[0] == "static_gear64")
    assert rows[static + 1] == ["I", "features", "float16", "3", "1", "64", "28160"]
    assert rows[-1] == ["done"]
    for row in rows:
        if row[0] in ("static_gear64", "graph"):
            assert Path(row[-2]).parent == out and sha(row[-2]) == row[-1]
    with pytest.raises(ValueError, match="empty build directory"):
        builder.build(out, False)


def test_cpu_receiver_uses_declared_providers_only(tmp_path, monkeypatch):
    from assets import receiver_env

    host = tmp_path / "shared"
    base = tmp_path / "receiver"

    def provider(root, name):
        path = root / name
        (path / "op_api/lib").mkdir(parents=True)
        return path

    dynamic = provider(host, "customize_dynamic")
    quant = provider(host, "customize_quantMatmul")
    scatter = provider(host, "customize_scatter")
    stale = provider(host, "customize_linearAttention")
    headers = []
    for name in ("customize_linear_attention", "customize_adn"):
        path = provider(base, name) / "op_proto/inc/op_proto.h"
        path.parent.mkdir(parents=True)
        path.write_text(name)
        headers.append(dict(prototype_path=str(path), prototype_sha256=sha(path)))
    (dynamic / "bin").mkdir()
    (dynamic / "bin/set_env.bash").write_text('export ASCEND_CUSTOM_OPP_PATH="bad:$ASCEND_CUSTOM_OPP_PATH"\n')
    monkeypatch.delenv("DFLASH_TARGET_OPP_PATH", raising=False)
    monkeypatch.setenv(
        "ASCEND_CUSTOM_OPP_PATH", ":".join(map(str, [scatter, stale, dynamic, quant, stale, scatter]))
    )
    options = {"operator_preflight": {"ge_prototypes": headers}}
    paths = receiver_env(options)["ASCEND_CUSTOM_OPP_PATH"].split(":")
    assert paths == [
        str(v) for v in (dynamic, scatter, quant, base / "customize_linear_attention", base / "customize_adn")
    ]
    Path(headers[0]["prototype_path"]).write_text("changed")
    with pytest.raises(ValueError, match="different receiver prototype"):
        receiver_env(options)


def test_receiver_only_reads_bound_model_files(tmp_path):
    from cold_target import asset, expanded_abi

    root = tmp_path / "receiver"
    root.mkdir()
    f = root / "weight"
    f.write_bytes(b"q8")
    ref = dict(path=f.name, bytes=2, sha256=sha(f))
    assert asset(root, ref) == f
    f.write_bytes(b"no")
    with pytest.raises(ValueError, match="does not match"):
        asset(root, ref)
    outside = tmp_path / "old-run"
    outside.write_bytes(b"q8")
    (root / "alias").symlink_to(outside)
    with pytest.raises(ValueError, match="does not match"):
        asset(root, dict(ref, path="alias"))
    specs = [
        dict(name="t2_recurrent", dtype="float16", shape=[1, 2]),
        dict(name="t3_key", dtype="float16", shape=[9, 64, 64, 16]),
        dict(name="features", dtype="float16", shape=[1, 64, 20480]),
        dict(name="verify_discard_t2_recurrent", dtype="float32", shape=[1, 2]),
    ]
    out = expanded_abi({"inputs": specs[:2], "outputs": specs})["outputs"]
    assert out == [
        dict(specs[0], dtype="float32"),
        dict(specs[1], shape=[33, 64, 64, 16]),
        dict(specs[2], shape=[1, 64, 28160]),
        specs[3],
    ]


def test_checkpoint_panels_round_trip_all_eight_tilers():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from cold_draft import PANELS, Panel
    from models.dflash_v1.draft_quantization import GroupQuantLinear

    rng = np.random.default_rng(310)
    for key, (op, columns, panel_k) in PANELS.items():
        n, k = 2 * columns, 2 * panel_k
        q = rng.integers(-128, 128, (n, k), dtype=np.int8)
        scales = rng.uniform(0.001, 0.3, (n, k // 128)).astype("<f2")
        linear = GroupQuantLinear(
            torch.from_numpy(q), torch.from_numpy(scales), bits=8, in_features=k, ops=None
        )
        kind = key.rstrip("0123456789")
        gear = 64 if key.endswith("64") else 16
        panel = Panel("projection", kind, linear, gear)
        assert panel.op == op and panel.pack_a == (key == "fc64")
        packed = np.frombuffer(panel.weight, np.int8).reshape(
            n // columns, k // panel_k, columns // 16, panel_k, 16
        )
        restored = packed.transpose(0, 2, 4, 1, 3).reshape(n, k)
        np.testing.assert_array_equal(restored, q)
        np.testing.assert_array_equal(
            np.frombuffer(panel.scale, "<f2").reshape(panel.sshape).transpose(0, 2, 1).reshape(n, -1), scales
        )
