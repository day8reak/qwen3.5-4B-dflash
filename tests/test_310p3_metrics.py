"""The release reporter uses the same denominators as docs/RESULTS.md."""

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "framework/custom_ops/ascend310p3"))
from assets import sha
from metrics import markdown, mode_metrics, summarize_groups


def cases(tmp_path):
    idx = tmp_path / "runner-batch.json"
    folder = tmp_path / "runner-batch.json.cases"
    folder.mkdir()
    current, index_cases = {}, []
    for name, prompt, offered, accepted, dec, old_dec in [
        ("long_b", [4, 5], [1, 2, 3], [1, 2], 30, 60),
        ("a", [3], [8], [], 10, 40),
    ]:
        tokens = [7, *accepted, 9]
        prefill_round = dict(proposed_token_ids=[], accepted_draft_token_ids=[], emitted_token_ids=[7])
        proposal = dict(
            proposed_token_ids=offered, accepted_draft_token_ids=accepted, emitted_token_ids=tokens[1:]
        )
        m = dict(
            generated_token_ids=tokens,
            stop_reason="eos",
            counters=dict(accepted_draft_tokens=len(accepted), drafted_tokens=len(offered)),
            rounds=[prefill_round, proposal],
            stage_ms=dict(draft=[2], target_verify=[5]),
            latency_ms=dict(model_total=dec + 20, prefill=20, decode=dec),
        )
        # Different ordinary outputs and lengths are valid for a performance comparison.
        o = dict(
            generated_token_ids=[7, 9],
            stop_reason="eos",
            stage_ms=dict(target_decode=[old_dec]),
            latency_ms=dict(model_total=old_dec + 5, prefill=5, decode=old_dec),
        )
        meta = dict(
            device_id=0,
            cpu_fallback=False,
            limits=dict(max_new_tokens=128, max_draft_tokens=15),
            prompt_token_ids=prompt,
            eos_token_ids=[42],
            abi=dict(id="chunk", sequence_length=2048),
            protocol=dict(repetitions=3, warmup=1, low_memory=True, round_trace_enabled=True),
        )
        current[name] = dict(meta, dflash=dict(measurements=[dict(m, repetition=i) for i in range(3)]))
        ref = dict(
            meta,
            status="FAIL",
            failure_stage="ordinary_dflash_parity",
            model=dict(sha256="base"),
            ordinary=dict(
                generation_mode="ordinary-greedy",
                status="PASS",
                measurements=[dict(o, repetition=i) for i in range(3)],
            ),
        )
        path = folder / (name + ".json")
        path.write_text(json.dumps(ref))
        index_cases.insert(0, dict(id=name, status=ref["status"], report=str(path)))
    idx.write_text(
        json.dumps(
            dict(
                fake_acl=False,
                models_reused_across_prompts=True,
                low_memory=True,
                model_sha256="base",
                prompt_batch_sha256="old-order",
                cases=index_cases,
            )
        )
    )
    return current, idx


def test_docs_metrics_pair_by_id_and_weight_by_work(tmp_path):
    current, idx = cases(tmp_path)
    result = summarize_groups(current, idx)
    s = result["groups"]["all"]
    assert (s["tokens"], s["requests"], s["prompts"]) == (18, 6, 2)
    assert (s["accepted"], s["proposed"], s["rounds"], s["emitted_in_rounds"]) == (6, 12, 6, 12)
    assert s["acceptance_rate"] == 0.5 and s["tokens_per_round"] == 2
    assert (s["mean_ms"], s["p95_ms"], s["prefill_ms"], s["decode_ms"]) == (40, 50, 20, 20)
    assert s["tok_s"] == 75 and s["ordinary"]["tok_s"] == pytest.approx(12000 / 330)
    assert s["decode_speedup"] == 2.5 and s["matches_ordinary"] == 3
    assert result["groups"]["short"]["decode_speedup"] == 4
    assert result["groups"]["long"]["decode_speedup"] == 2
    assert s["om"]["draft"] == dict(calls=6, total_ms=12, mean_ms=2, ms_per_request=2)
    assert result["ordinary_baseline"]["index_sha256"] == sha(idx)
    assert "2.50×" in markdown(result)


def test_unmeasured_ratios_and_unused_gears(tmp_path):
    current, _ = cases(tmp_path)
    summary = summarize_groups(current)
    assert summary["ordinary_baseline"] is None and summary["groups"]["all"]["decode_speedup"] is None
    m = dict(
        generated_token_ids=[7],
        stop_reason="eos",
        counters=dict(drafted_tokens=0, accepted_draft_tokens=0),
        rounds=[dict(proposed_token_ids=[])],
        stage_ms=dict(target_prefill=[1], target_prefill128=[]),
        latency_ms=dict(prefill=1, decode=0, model_total=1),
    )
    s = mode_metrics([m], speculative=True)
    assert s["acceptance_rate"] is None and s["tokens_per_round"] is None
    assert s["om"]["target_prefill128"]["mean_ms"] is None


@pytest.mark.parametrize("fault", ["tokens", "missing", "fake", "warmup", "time", "mode", "incomplete"])
def test_incompatible_ordinary_is_not_a_denominator(tmp_path, fault):
    current, idx = cases(tmp_path)
    path = Path(str(idx) + ".cases") / "a.json"
    row = json.loads(path.read_bytes())
    if fault == "tokens":
        row["prompt_token_ids"] = [1234]
    if fault == "warmup":
        row["protocol"]["warmup"] = 0
    if fault == "incomplete":
        row["ordinary"]["measurements"].pop()
    if fault == "mode":
        row["ordinary"]["generation_mode"] = "dflash-strict-greedy"
    if fault == "time":
        row["ordinary"]["measurements"][0]["stage_ms"]["target_decode"] = [float("nan")]
    path.write_text(json.dumps(row))
    header = json.loads(idx.read_bytes())
    if fault == "missing":
        header["cases"].pop()
    if fault == "fake":
        header["fake_acl"] = True
    idx.write_text(json.dumps(header))
    with pytest.raises(ValueError):
        summarize_groups(current, idx)
