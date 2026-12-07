"""Compatibility between the optional 310P3 plan and the upstream report/runner entry points."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework/python"))
from test_prompt_analysis import saved_report
from qwen35_dflash.ascend310p.cpp_runtime import validate_cpp_runner_report
from qwen35_dflash.ascend310p.utils import sha256_file


@pytest.mark.parametrize(
    "wide,graphs,resident,reused,valid",
    [
        ((False, False, False), 6, 6, False, True),  # context-only Draft and split head
        ((True, True, True), 9, 9, False, True),
        ((True, True, True), 9, 6, True, True),  # a DFlash-only batch using M64
        ((True, True, True), 9, 6, False, False),
        ((True, True, True), 9, 5, True, False),
        ((True, True, True), 8, 9, False, False),
        ((True, False, True), 8, 8, False, False),
        ((1, False, False), 7, 7, False, False),
    ],
)
def test_optional_graphs_in_paired_report(wide, graphs, resident, reused, valid):
    report = saved_report()
    report["abi"].update(
        graph_count=graphs,
        draft_context_rows=16,
        draft_context_gears=[16, 64],
        draft_prefill_policy="static_draft16_64_oms",
        context_only_prefill=True,
        split_target_prefill_head=True,
        **dict(zip(("target_prefill128", "target_prefill256", "target_prefill512"), wide)),
    )
    report["protocol"].update(
        low_memory=True,
        max_resident_models=resident,
        ordinary_baseline_reused=reused,
        order="saved ordinary baseline then DFlash"
        if reused
        else "ordinary then DFlash with model unload between modes",
    )
    args = dict(
        prompt_token_ids=[4, 5],
        om_sha256="plan-hash",
        device_id=0,
        max_new_tokens=8,
        max_draft_tokens=15,
        low_memory=True,
        chunk_abi=True,
        allow_output_differences=True,
    )
    if valid:
        validate_cpp_runner_report(report, **args)
    else:
        with pytest.raises(RuntimeError, match="Prefill graph|graph count|low-memory protocol"):
            validate_cpp_runner_report(report, **args)


def _fixture_plan(folder, policy):
    """Use small fake-ACL state buffers in the real text plan format."""
    folder.mkdir()
    state = "t0_recurrent float32 4 1 1 1 1"
    features = "features float16 3 1 64 32"
    hidden = "prefill_head_input float16 3 1 1 32"
    top1 = "target_top1 int64 2 1 1"
    controls = ["start_position int64 1 1", "valid_rows int16 1 1"]
    kv = [f"d{i}_{kind} float16 4 1 1 1088 16" for i in range(5) for kind in ("key", "value")]
    lines = ["qwen35-dflash-chunk-v4", "capacity 1024 64", "draft_prefill_policy static_draft16_64_oms"]
    if policy:
        lines.append("prefill_residency " + policy)
    weight = folder / "payload"
    weight.write_bytes(bytes(range(32)))

    def om(name, role, inputs, outputs, weight_name=None):
        ports = ["I " + p for p in inputs] + ["O " + p for p in outputs]
        file = folder / (name + ".om")
        file.write_text(
            "\n".join(["FAKE_CHUNK " + role, *ports] + ([f"WEIGHT {weight_name} 32"] if weight_name else []))
            + "\n"
        )
        return f'"{file}" {sha256_file(file)}'

    def graph(role, inputs, outputs, weight_name=None):
        sig = ["I " + p for p in inputs] + ["O " + p for p in outputs]
        physical = ["features float16 3 1 16 32", *inputs[1:]] if role == "draft" else inputs
        lines.append(f"graph {role} " + om(role, role, physical, outputs, weight_name))
        if role == "draft":
            lines.append("static_gear64 " + om("draft64", role, inputs, outputs))
        lines.extend(sig)
        if weight_name:
            lines.append(f'W "{weight_name}" "{weight}" {sha256_file(weight)} 32')
        lines.append("end")

    for m in (64, 128, 256, 512) if policy else (64,):
        role = "target_prefill" if m == 64 else f"target_prefill{m}"
        pages = [features.replace("features ", f"features_next{i} ") for i in range(64, m, 64)]
        graph(
            role,
            [f"input_ids int64 2 1 {m}", *controls, state],
            [hidden if policy else top1, features, state, *pages],
            f"weights_{m}" if policy else None,
        )
    if policy:
        graph("target_prefill_head", [hidden], [top1])
        graph("draft_context64", [features, *controls, *kv], kv)
    graph(
        "target_verify",
        ["input_ids int64 2 1 16", *controls, state],
        ["target_top1 int64 2 1 16", "accepted_count int64 1 1", features, state, "verify_discard_" + state],
    )
    graph(
        "draft",
        [features, *controls, "anchor int64 1 1", "proposal_count int16 1 1", *kv],
        ["draft_top1 int64 2 1 15", *kv],
    )
    plan = folder / "model.plan"
    plan.write_text("\n".join([*lines, "done", ""]))
    return plan


def test_stock_and_shared_prefill_on_fake_acl(tmp_path):
    exe = os.getenv("QWEN35_CPP_TEST_RUNNER")
    if not exe:
        pytest.skip("set QWEN35_CPP_TEST_RUNNER to the fake ACL runner")
    batch = tmp_path / "prompts.txt"
    batch.write_text(
        "QWEN35_PROMPT_BATCH_V1\n"
        + "".join(f'p{n} "' + ",".join(str(i % 40) for i in range(n)) + '"\n' for n in (17, 978))
    )
    outputs, prefixes = [], []
    for policy in (None, "all", "used"):
        plan = _fixture_plan(tmp_path / (policy or "stock"), policy)
        index = plan.parent / "batch.json"
        proc = subprocess.run(
            [
                exe,
                "--model-kind",
                "chunk",
                "--mode",
                "dflash",
                "--model",
                str(plan),
                "--model-sha256",
                sha256_file(plan),
                "--prompt-batch",
                str(batch),
                "--prompt-batch-sha256",
                sha256_file(batch),
                "--device-id",
                "0",
                "--eos-token-ids",
                "63",
                "--max-new-tokens",
                "24",
                "--warmup",
                "0",
                "--repetitions",
                "1",
                "--low-memory",
                "--trace-rounds",
                "--check-prefill-prefix",
                "897",
                "--output",
                str(index),
            ],
            text=True,
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(index.read_bytes())
        assert data["fake_acl"] and data["status"] == "PASS"
        traces = []
        for case in data["cases"]:
            (m,) = json.loads(Path(case["report"]).read_bytes())["dflash"]["measurements"]
            traces.append([m[k] for k in ("generated_token_ids", "stop_reason", "rounds")])
        outputs.append(traces)
        if not policy:
            assert "workspace_page_request=normal_only" in proc.stderr
            assert "prefill-weights graph=" not in proc.stderr
            continue
        assert "workspace_page_request=huge_first" in proc.stderr
        assert proc.stderr.count(" new_bytes=32 ") == 1
        assert f"loaded_models={9 if policy == 'all' else 7} " in proc.stderr
        prefix = data["prefill_check"]["result"]
        assert prefix["gears"] == ([512, 256, 128, 64] if policy == "all" else [512] + [64] * 7)
        prefixes.append((prefix["anchor"], prefix["sha256"]))
    assert outputs[0] == outputs[1] == outputs[2]
    assert prefixes[0] == prefixes[1]
