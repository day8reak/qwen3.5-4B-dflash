"""RESULTS.md metrics for the frozen 310P3 suite. Read only timed repetitions."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

from assets import HERE, require

# The CANN build Python does not need torch or the full benchmark frontend.
sys.path.insert(0, str(HERE.parents[1] / "python"))
from qwen35_dflash.decode_metrics import time_ratio


def ordinary_cases(index_path, candidates):
    """Bind a saved ordinary arm by prompt ID. An old batch may use a different order."""
    path = Path(index_path).resolve(strict=True)
    data = path.read_bytes()
    index = json.loads(data)
    ids = [c["id"] for c in index["cases"]]
    require(
        index["fake_acl"] is False
        and index["low_memory"]
        and index["models_reused_across_prompts"]
        and len(ids) == len(candidates)
        and set(ids) == set(candidates),
        "ordinary baseline must contain the same complete hardware prompt suite",
    )
    reference = dict(
        index=str(path),
        index_sha256=hashlib.sha256(data).hexdigest(),
        cases_sha256={},
        model_sha256=index["model_sha256"],
        prompt_batch_sha256=index["prompt_batch_sha256"],
    )
    cases = {}
    for item in index["cases"]:
        name = item["id"]
        filename = name + ".json"
        require(Path(item["report"]).name == filename, "wrong archived case name: " + name)
        data = (Path(str(path) + ".cases") / filename).read_bytes()
        saved = json.loads(data)
        current = candidates[name]
        # Pairwise token drift can mark the archived pair FAIL even when its ordinary arm completed.
        require(
            saved["status"] == item["status"]
            and saved["cpu_fallback"] is False
            and saved["device_id"] == current["device_id"]
            and saved["model"]["sha256"] == index["model_sha256"]
            and all(saved[k] == current[k] for k in ("prompt_token_ids", "limits", "eos_token_ids"))
            and all(saved["abi"][k] == current["abi"][k] for k in ("id", "sequence_length"))
            and all(
                saved["protocol"][k] == current["protocol"][k]
                for k in ("warmup", "repetitions", "low_memory", "round_trace_enabled")
            ),
            "ordinary inputs or protocol differ: " + name,
        )
        bench = saved["ordinary"]
        ms = bench["measurements"]
        repetitions = list(range(current["protocol"]["repetitions"]))
        require(
            bench["generation_mode"] == "ordinary-greedy"
            and bench["status"] in ("PASS", "PASS_WITH_OBSERVATIONS")
            and [m["repetition"] for m in ms] == repetitions
            and [m["repetition"] for m in current["dflash"]["measurements"]] == repetitions,
            "incomplete ordinary measurements: " + name,
        )
        cases[name] = ms
        reference["cases_sha256"][name] = hashlib.sha256(data).hexdigest()
    return cases, reference


def mode_metrics(runs, *, speculative):
    n = len(runs)
    stage_times = defaultdict(list)
    accepted = proposed = rounds = emitted = tokens = 0
    phases = {k: [] for k in ("model_total", "prefill", "decode")}
    for m in runs:
        count = len(m["generated_token_ids"])
        require(count > 0, "empty generation in measured group")
        tokens += count
        for key, samples in phases.items():
            v = m["latency_ms"][key]
            require(
                type(v) in (int, float) and math.isfinite(v) and (v >= 0 if key == "decode" else v > 0),
                "invalid latency: " + key,
            )
            samples.append(v)
        require(
            math.isclose(
                phases["model_total"][-1],
                phases["prefill"][-1] + phases["decode"][-1],
                rel_tol=1e-5,
                abs_tol=1e-5,
            ),
            "inconsistent model time",
        )
        stages = m["stage_ms"]
        for key, samples in stages.items():
            require(
                isinstance(samples, list)
                and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in samples),
                "invalid OM timings: " + key,
            )
            stage_times[key].extend(samples)
        if speculative:
            rows = [r for r in m["rounds"] if r["proposed_token_ids"]]
            a = sum(len(r["accepted_draft_token_ids"]) for r in rows)
            p = sum(len(r["proposed_token_ids"]) for r in rows)
            require(
                (a, p) == (m["counters"]["accepted_draft_tokens"], m["counters"]["drafted_tokens"])
                and 0 <= a <= p
                and len(stages.get("draft", [])) == len(rows) == len(stages.get("target_verify", [])),
                "proposal trace, counters or timed calls disagree",
            )
            accepted += a
            proposed += p
            rounds += len(rows)
            emitted += sum(len(r["emitted_token_ids"]) for r in rows)
        else:
            require(
                not stages.get("draft")
                and not stages.get("target_verify")
                and len(stages.get("target_decode", [])) == count - 1,
                "incomplete ordinary Decode timing",
            )
    totals = sorted(phases["model_total"])
    total = math.fsum(totals)
    require(n and total > 0, "empty measured group")
    decode = math.fsum(phases["decode"])
    result = dict(
        requests=n,
        tokens=tokens,
        tok_s=1000 * tokens / total,
        mean_ms=total / n,
        p95_ms=totals[math.ceil(0.95 * n) - 1],
        prefill_ms=math.fsum(phases["prefill"]) / n,
        decode_ms=decode / n,
        decode_total_ms=decode,
        stops=dict(Counter(m["stop_reason"] for m in runs)),
        om={},
    )
    for key, samples in sorted(stage_times.items()):
        duration = math.fsum(samples)
        result["om"][key] = dict(
            calls=len(samples),
            total_ms=duration,
            mean_ms=duration / len(samples) if samples else None,
            ms_per_request=duration / n,
        )
    if speculative:
        result.update(
            accepted=accepted,
            proposed=proposed,
            rounds=rounds,
            emitted_in_rounds=emitted,
            acceptance_rate=accepted / proposed if proposed else None,
            tokens_per_round=emitted / rounds if rounds else None,
        )
    return result


def summarize_groups(cases, ordinary_index=None):
    ordinary, reference = ordinary_cases(ordinary_index, cases) if ordinary_index is not None else ({}, None)

    def metrics_for(names):
        runs = [m for name in names for m in cases[name]["dflash"]["measurements"]]
        measured = mode_metrics(runs, speculative=True)
        measured.update(prompts=len(names), ordinary=None, decode_speedup=None)
        if ordinary:
            baseline = [m for name in names for m in ordinary[name]]
            old = measured["ordinary"] = mode_metrics(baseline, speculative=False)
            measured["decode_speedup"] = time_ratio(old["decode_total_ms"], measured["decode_total_ms"])
            measured["matches_ordinary"] = sum(
                x["generated_token_ids"] == y["generated_token_ids"] and x["stop_reason"] == y["stop_reason"]
                for x, y in zip(runs, baseline, strict=True)
            )
        return measured

    groups = {"all": metrics_for(cases)}
    for group in ("short", "long"):
        groups[group] = metrics_for([name for name in cases if name.startswith("long_") == (group == "long")])
    prompts = {
        name: dict(input_tokens=len(case["prompt_token_ids"]), **metrics_for([name]))
        for name, case in cases.items()
    }
    return dict(groups=groups, prompts=prompts, ordinary_baseline=reference)


def markdown(summary):
    def number(v, digits=2):
        return "—" if v is None else f"{v:.{digits}f}"

    lines = [
        "## 20 题设备测量",
        "",
        "| 分组 | 模式 | 实测次数 | 生成 token | 接受 / 提议 | 接受率 | token/轮 | Generation tok/s | Decode 加速比 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    phase = [
        "",
        "| 分组 | 模式 | Prefill ms/次 | Decode ms/次 | 平均总时延 ms | 请求 P95 ms |",
        "|---|---|---:|---:|---:|---:|",
    ]
    ops = [
        "",
        "| 分组 | 模式 | OM | 调用数 | 平均 ms/call | 累计 ms/次生成 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for group, label in (("all", "全部"), ("short", "短题"), ("long", "长题")):
        s = summary["groups"][group]
        for mode, m in (("ordinary（历史）", s["ordinary"]), ("DFlash", s)):
            if m is None:
                continue
            cells = ["—", "—", "—", "1.00×" if m["decode_total_ms"] > 0 else "—"]
            if mode == "DFlash":
                ratio, rate = m["decode_speedup"], m["acceptance_rate"]
                cells = [
                    f"{m['accepted']} / {m['proposed']}",
                    "—" if rate is None else f"{rate:.2%}",
                    number(m["tokens_per_round"]),
                    "—" if ratio is None else f"{ratio:.2f}×",
                ]
            lines.append(
                f"| {label} | {mode} | {m['requests']} | {m['tokens']} | "
                + " | ".join(cells[:3])
                + f" | {m['tok_s']:.3f} | {cells[3]} |"
            )
            phase.append(
                f"| {label} | {mode} | {m['prefill_ms']:.2f} | {m['decode_ms']:.2f} | "
                f"{m['mean_ms']:.2f} | {m['p95_ms']:.2f} |"
            )
            for name, timing in m["om"].items():
                if timing["calls"]:
                    ops.append(
                        f"| {label} | {mode} | {name} | {timing['calls']} | {timing['mean_ms']:.3f} | "
                        f"{timing['ms_per_request']:.2f} |"
                    )
    s = summary["groups"]["all"]
    lines.extend(
        [
            "",
            f"实测 {s['rounds']} 个推测轮，在这些轮次内发出 {s['emitted_in_rounds']} 个 token。"
            "Generation tok/s 使用总输出 token 数除以 Prefill 与 Decode 的总秒数。",
        ]
    )
    if summary["ordinary_baseline"]:
        lines.append(
            "Decode 加速比使用同题历史 ordinary 与本次 DFlash 的 Decode 总时长之比。"
            f"与 ordinary 对齐的最终 token 和停止原因有 {s['matches_ordinary']}/{s['requests']} 次。"
            f" 基线索引 SHA-256 为 `{summary['ordinary_baseline']['index_sha256']}`。"
        )
    else:
        lines.append("本次仅测量 DFlash。提供匹配的 ordinary 设备报告可计算 Decode 加速比。")
    if "ready_hbm_mib" in summary:
        lines.append(f"九图就绪 HBM 为 {summary['ready_hbm_mib']:.2f} MiB。")
    per_prompt = [
        "",
        "| 题目 | 输入 token | 接受 / 提议 | 接受率 | token/轮 | Generation tok/s | ordinary Decode ms/次 | DFlash Decode ms/次 | Decode 加速比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in summary["prompts"].items():
        old = m["ordinary"]
        rate, speed = m["acceptance_rate"], m["decode_speedup"]
        per_prompt.append(
            f"| {name} | {m['input_tokens']} | {m['accepted']} / {m['proposed']} | "
            f"{'—' if rate is None else format(rate, '.2%')} | {number(m['tokens_per_round'])} | "
            f"{m['tok_s']:.3f} | {number(old['decode_ms'] if old else None)} | {m['decode_ms']:.2f} | "
            f"{'—' if speed is None else format(speed, '.2f') + '×'} |"
        )
    ops.extend(
        [
            "",
            "OM 的 ms/call 按所有正式调用加权。DFlash 提议的 C16/C64 共用 `draft` 计数，Prefill 期间的 KV 更新单列为 `draft_context64`。",
        ]
    )
    return "\n".join(lines + phase + ops + per_prompt) + "\n"
