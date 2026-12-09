"""Fast checks for release packaging, external names and the independent device-test oracle."""

import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework/custom_ops/ascend310p3"))
from assets import LOCK, sha
from operators import draft_modules, install_sources
from rebuild import compiled_weights, draft_tiling_env, externalize, reusable_package
from verify import canonical, shared_pool, summarize


def test_joint_project_has_six_complete_units_per_gear(tmp_path):
    for gear in (16, 64):
        project = tmp_path / str(gear)
        for sub in ("op_host", "op_kernel"):
            (project / sub).mkdir(parents=True)
        install_sources(project, str(gear))
        for _, _, _, stem in draft_modules(gear):
            host = (project / "op_host" / (stem + ".cpp")).read_text()
            assert (project / "op_kernel" / (stem + ".cpp")).is_file()
            assert stem + "_scheduler.h" in host and '#include "scheduler_evidence.h"' not in host
        assert len(list((project / "op_kernel").glob("*.cpp"))) == 6
    assert (tmp_path / "16/op_kernel/d_flash_kv_panel.cpp").read_bytes() != (
        tmp_path / "64/op_kernel/d_flash_kv_panel.cpp"
    ).read_bytes()


def test_four_gears_charge_shared_bytes_once(tmp_path, monkeypatch):
    plan = tmp_path / "model.plan"
    roles = ["target_prefill", "target_prefill128", "target_prefill256", "target_prefill512"]
    plan.write_text("".join(f'graph {g} model om\nW "table" "file" hash 100\nend\n' for g in roles))
    rows = [
        f"prefill-weights graph={g} names=1 new_bytes={100 if i == 0 else 0} "
        "pool_bytes=100 allocated_bytes=512 unique_payloads=1"
        for i, g in enumerate(roles)
    ]
    assert shared_pool(plan, "\n".join(rows)) == 100
    with pytest.raises(ValueError, match="shared Prefill uploads"):
        shared_pool(plan, "\n".join(rows).replace("new_bytes=0", "new_bytes=100", 1))
    monkeypatch.setitem(LOCK, "max_shared_prefill_bytes", 99)
    with pytest.raises(ValueError, match="exceed the verified 99 bytes"):
        shared_pool(plan, "\n".join(rows))


def test_draft_tiling_can_append_and_stale_packages_are_rebuilt(tmp_path):
    env = draft_tiling_env(tmp_path)
    assert env["DFLASH_PLATFORM_DIAG_ROUTE"] == "ATC"
    for key in ("DFLASH_PLATFORM_DIAG_PATH", "DFLASH_SCHEDULER_EVIDENCE_PATH"):
        log = Path(env[key])
        assert log.is_file() and not log.is_symlink() and not log.read_bytes()
        with log.open("a") as f:
            f.write("{}\n")
    assert reusable_package(tmp_path / "missing", "16", tmp_path, tmp_path) is None


def test_external_names_share_data_and_keep_distinct_same_basename(tmp_path):
    nodes = []
    for name, data in (("a", b"abc"), ("b", b"xyz"), ("c", b"abc")):
        f = tmp_path / name / "weight"
        f.parent.mkdir()
        f.write_bytes(data)
        nodes.append(SimpleNamespace(type="FileConstant", attr={"file_path": SimpleNamespace(s=bytes(f))}))
    model = SimpleNamespace(graph=[SimpleNamespace(op=nodes)])
    declared = externalize(model, tmp_path, {})
    assert len(declared) == 2
    assert nodes[0].attr["file_path"].s == nodes[2].attr["file_path"].s
    (tmp_path / "compiled.json").write_text(" ".join(declared))
    assert compiled_weights(tmp_path, declared) == declared
    (tmp_path / "weight").mkdir()
    (tmp_path / "weight" / next(iter(declared))).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed external alias"):
        compiled_weights(tmp_path, declared)


def test_frozen_oracle_detects_rejected_proposals_even_with_same_output(tmp_path, monkeypatch, capsys):
    import runpy
    import verify

    idx = tmp_path / "combined.json"
    cases = tmp_path / "combined.json.cases"
    cases.mkdir()
    probe = {"rows": 897, "result": {"sha256": {}}}
    monkeypatch.setitem(LOCK, "prefix_897_sha256", hashlib.sha256(canonical(probe)).hexdigest())
    rows = []
    expected = hashlib.sha256()
    for i in range(20):
        name = ("long_" if i >= 8 else "short_") + str(i)
        f = cases / (name + ".json")
        rows.append(dict(id=name, report=str(f)))
        m = dict(
            generated_token_ids=[2, 3],
            stop_reason="eos",
            rounds=[
                dict(proposed_token_ids=[], accepted_draft_token_ids=[], emitted_token_ids=[2]),
                dict(proposed_token_ids=[5], accepted_draft_token_ids=[], emitted_token_ids=[3]),
            ],
            counters=dict(drafted_tokens=1, accepted_draft_tokens=0),
            latency_ms=dict(model_total=30, prefill=10, decode=20),
            stage_ms=dict(target_prefill=[10], draft=[4], target_verify=[16]),
        )
        f.write_text(
            json.dumps(
                dict(
                    device_id=0,
                    cpu_fallback=False,
                    model={"sha256": "om"},
                    prompt_token_ids=[1],
                    limits=dict(max_new_tokens=128, max_draft_tokens=15),
                    protocol=dict(warmup=1, repetitions=3, round_trace_enabled=True),
                    dflash=dict(measurements=[m] * 3),
                )
            )
        )
        expected.update(canonical([name, [1], [[[2, 3], "eos", m["rounds"]]] * 3]) + b"\n")

    def index(fake):
        idx.write_text(
            json.dumps(
                dict(
                    status="PASS",
                    fake_acl=fake,
                    low_memory=True,
                    models_reused_across_prompts=True,
                    model_sha256="om",
                    prompt_batch_sha256=LOCK["batch_sha256"],
                    prefill_check=probe,
                    cases=rows,
                )
            )
        )

    log = tmp_path / "combined.log"
    log.write_text(
        "cleanup_end released_models=9 allocated_device_bytes=42 freed_device_bytes=42 errors=0\n"
        "device-memory phase=before_models graph=all pool=HBM query_status=0 free_bytes=100\n"
        "device-memory phase=after_load_and_io graph=target_verify pool=HBM query_status=0 free_bytes=10\n"
    )
    index(True)
    with pytest.raises(ValueError, match="hardware protocol"):
        summarize(idx, "om", log)
    index(False)
    assert summarize(idx, "om", log)["outputs_sha256"] == expected.hexdigest()
    monkeypatch.setitem(LOCK, "expected_outputs_sha256", expected.hexdigest())
    with monkeypatch.context() as scoped:
        scoped.setattr(sys, "argv", [verify.__file__, str(tmp_path), "--report-only"])
        scoped.setattr(
            verify.subprocess, "run", lambda *a, **k: pytest.fail("offline reporting ran a process")
        )
        with pytest.raises(SystemExit) as done:
            runpy.run_path(verify.__file__, run_name="__main__")
        assert done.value.code == 0 and "Generation tok/s" in capsys.readouterr().out
    f = Path(rows[-1]["report"])
    r = json.loads(f.read_text())
    r["dflash"]["measurements"][0]["rounds"][1]["proposed_token_ids"] = [6]
    f.write_text(json.dumps(r))
    assert summarize(idx, "om", log)["outputs_sha256"] != expected.hexdigest()


@pytest.mark.parametrize("rebuild_models, matches", [(False, True), (True, True), (False, False)])
def test_single_plan_uses_frozen_output_oracle(tmp_path, monkeypatch, rebuild_models, matches):
    import rebuild
    import source_check
    import verify

    def identity(path):
        return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}

    plan = tmp_path / "plan"
    graph_lines = [
        f"static_gear64 model {v}" if k == "draft_static64" else f"graph {k} model {v}"
        for k, v in LOCK["graphs"].items()
    ]
    plan.write_text("\n".join(graph_lines))
    batch = tmp_path / "batch.txt"
    batch.write_text("frozen")
    command = tmp_path / "command.json"
    command.write_text(json.dumps(["runner", "--prompt-batch", str(batch)]))
    trial = {"plans": {"combined": identity(plan)}, "captures": {"combined": {"command": identity(command)}}}
    monkeypatch.setitem(LOCK, "plan_sha256", sha(plan))
    monkeypatch.setitem(LOCK, "batch_sha256", sha(batch))
    monkeypatch.setenv("CANN_ROOT", str(tmp_path))
    monkeypatch.setattr(verify, "bindings", lambda archive: (trial, {}))
    monkeypatch.setattr(source_check, "check_sources", lambda *a: None)
    rebuilt = tmp_path / "rebuilt.plan"
    rebuilt.write_text(plan.read_text() + "\ndone\n")
    monkeypatch.setattr(rebuild, "rebuild", lambda *a: rebuilt)
    runs = []

    def run(cmd, **kwargs):
        if cmd[0] == "cmake":
            folder = tmp_path / "build"
            folder.mkdir(exist_ok=True)
            (folder / "qwen35_dflash_acl_runner").write_bytes(b"runner")
        else:
            runs.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(verify.subprocess, "run", run)
    digest = LOCK["expected_outputs_sha256"] if matches else "wrong"
    monkeypatch.setattr(
        verify, "summarize", lambda *a: {"outputs_sha256": digest, "ready_hbm_mib": 12, "groups": {}}
    )
    monkeypatch.setattr(verify, "shared_pool", lambda *a: 42)
    monkeypatch.setattr(verify, "markdown", lambda result: "metrics")
    state = {}
    if matches:
        verify.verify(tmp_path, tmp_path, state, rebuild_models)
    else:
        with pytest.raises(ValueError, match="trace digest differs"):
            verify.verify(tmp_path, tmp_path, state, rebuild_models)
    (cmd,) = runs
    chosen = rebuilt if rebuild_models else plan
    assert cmd[cmd.index("--model") + 1] == chosen and cmd[cmd.index("--model-sha256") + 1] == sha(chosen)
    assert set(state) == {"runner_sha256", "combined"}


def test_rebuilds_int8_projection_and_top16_from_native_body(tmp_path, monkeypatch):
    from ge import model_type, tensor_node
    from head import Top16Head, build_top16, head_inputs

    desc = os.getenv("DFLASH_GE_DESCRIPTOR")
    if not desc:
        pytest.skip("set DFLASH_GE_DESCRIPTOR to the CANN GE descriptor set")
    m = model_type(Path(desc))(name="native-body")
    g = m.graph.add(name="draft")
    cls = type(g.op.add())
    del g.op[:]
    r, k, n = 15, 2560, 248320
    input_node = tensor_node(cls, "hidden", "Data", [], [("y", 2, [r, k])])
    g.op.add().CopyFrom(input_node)
    b = Top16Head(cls, "hidden:0", r, k, n)
    embed = tmp_path / "embedding"
    embed.write_bytes(b"shared table")
    monkeypatch.setitem(LOCK, "embedding_sha256", sha(embed))
    b.file("embed", embed, 2, [n, k])
    w = b.nodes.pop()
    w.name = "target_embedding"
    g.op.add().CopyFrom(w)
    dq = tensor_node(cls, "template_dq", "DynamicQuant", [], [("q", 3, [1, 16, k]), ("s", 1, [1, 16])])
    mm = tensor_node(cls, "template_mm", "QuantBatchMatmulV4444", [], [("y", 2, [1, 16, n])])
    files = {key: tmp_path / key for key in ("native", "ratio", "scalar")}
    b.logits(files, (dq, mm))
    b.nodes[-1].name = "logits"
    g.op.extend(b.nodes)
    for v in (
        tensor_node(cls, "view", "Reshape", [("logits:0", "x", 2, [r, n])], [("y", 2, [1, r, n])]),
        tensor_node(cls, "ids", "ArgMaxV2", [("view:0", "x", 2, [1, r, n])], [("y", 7, [1, r])]),
        tensor_node(cls, "mask", "Identity", [("ids:0", "x", 7, [1, r])], [("y", 7, [1, r])]),
    ):
        g.op.add().CopyFrom(v)
    g.output.append("mask:0")
    assert head_inputs(m) == (embed, files)
    assert not any(v.type in {"MatMul", "MatMulV2"} for v in g.op)
    stale = next(v for v in g.op if v.name == "draft_head_quant_native_projection")
    stale.attr["stale"].b = True
    build_top16(m, (dq, mm), files)
    tab = {v.name: v for v in g.op}
    assert "stale" not in tab["draft_head_quant_native_projection"].attr
    assert tab["draft_head_quant_rr_weight_rows"].input[0] == "target_embedding:0"
    assert list(tab["draft_head_quant_rr_weight_rows"].output_desc[0].shape.dim) == [15, 16, 2560]
    assert (
        tab["ids"].type == "Reshape" and list(g.output) == ["mask:0"] and list(tab["mask"].input) == ["ids:0"]
    )
