# Qwen3.5-4B DFlash 在 Ascend 310P3 上的项目交接

适用分支：`pr/310p3-top16-down`。以下命令从该分支仓库根目录执行。

本项目为 AI Space 落地了 Qwen3.5-4B 的 DFlash 推理路径。原目标是把完整 Draft 提议图从历史 FP16 参考的约 20 ms/call 降到 13.3 ms/call。已验收的五层 W8A16 方案达到 **10.336 ms/call**，比目标低约 22%。按模型 Prefill 与 Decode 总耗时计算的生成吞吐为 **62.448 tok/s**。第一次接手时，建议先复现下面的 20 题验收，再改动算子。

## 1. 从哪里开始

第一次部署从第 3 节准备外部模型和工具链，按第 4 节冷构建。已有完整构建时可直接复测；只分析旧测量时使用离线汇总。设备验收的冻结参考指纹随源码分发，空的实验目录也可以运行。[构建入口](../framework/custom_ops/ascend310p3/build.sh) · [冻结参考](../framework/custom_ops/ascend310p3/release.json)

了解优化的取舍与历史数据，读[性能总结](PERFORMANCE_SUMMARY_310P3.md)。开发 Draft 投影，读[算子 skill](../.agents/skills/ascend310p3-custom-op/SKILL.md)；定位请求瓶颈，读[整网 skill](../.agents/skills/dflash-310p3-perf/SKILL.md)。

## 2. 一个请求怎样跑完

1. **读入提示（Prefill）。** Target 是负责确认输出的 W8A8 大模型。它按剩余输入选择 64、128、256 或 512 行的图，产生隐藏特征并更新状态。长提示的中间页交给 Draft 的 C64 context-only 图，只更新五层 K/V 缓存。最后一个有效位置交给独立的 Target Prefill Head，得到第一个输出 token。
2. **提出候选（Draft）。** 五层 W8A16 小模型根据已提交的上下文，一轮最多提出 **15 个位置**。每个位置先用 W8A8 Head 给全词表打分，再取 **16 个词表候选**，读取共享 FP16 embedding 的对应行，以 FP32 累加重新打分。两个数字分别对应一次猜多少步、每一步精排多少个词。
3. **验证与提交（Decode）。** Target 的 16 行 Chunk Verify 图读取当前锚点和候选，找出从头连续匹配的前缀。运行时发出已接受的 token，并在需要时发出 Target 给出的下一个 token。下一轮从已提交位置继续，K/V、卷积历史和 GDR 递归状态必须与这个位置对应。

九张 OM 的构成为 **四张 Target Prefill 主体 + 一张 Target Prefill Head + 一张 Target Verify + 两张 Draft 提议图（C16/C64）+ 一张 Draft context-only 图**。AIR 是编译前的图描述，OM 是 ATC 为设备编译出的模型，`combined.plan` 把这些 OM、输入输出接口和外置权重绑定为一个可运行组合。

## 3. 接手时要拿到哪些资产

| 资产 | 内容与用途 |
|---|---|
| Receiver 模型包 | `RECEIVER_AIR_MANIFEST` 指向原始 W8A8 receiver 的 `air-manifest.json`。保留整个模型包及清单引用的权重。已验证服务器使用的是 512-token Chunk-v3 输入包，构建时转换为逻辑容量 2,048 的 Chunk-v4 |
| 两份 checkpoint | `TARGET_DIR` 提供 Qwen3.5-4B 的原始 embedding 和 tokenizer。`DRAFT_W8A16_DIR` 提供五层 Draft 的量化权重与 scale |
| 工具链与 Python | Ascend 310P3、CANN 9.0.0、ATC、msopgen、CMake、C++17。`MODEL_PYTHON` 使用 CPU PyTorch、NumPy、protobuf、safetensors 和 transformers；`DFLASH_PYTHON` 使用 CANN 构建环境、NumPy、protobuf 及可用的 protobuf 编译工具。已验收机器上分别使用 `ls_llm` 和 `gate310p` |
| 已安装的基础算子包（OPP） | 使用匹配的 DynamicQuant、支持张量索引的 CacheUpdate、量化矩阵乘、带 `effective_length` 的七输入 GDR 和 ADN。当前构建会从已加载的 OPP 环境及 receiver 的公开接口清单解析它们 |
| 可选的普通解码对照 | `ORDINARY_INDEX` 指向历史实测的 `runner-batch.json`，旁边保留同名加 `.cases` 的目录。计算 Decode 加速比时读取它。单独验证 DFlash 时可以省略 |
| 本次构建与证据 | 直接复用时保留整个构建目录及外置权重的原路径。只为复查指标时，重点保留 `verification.json`、`RESULTS.md`、`combined.json`、`combined.json.cases/` 和 `combined.log`，以及 ordinary 对照的索引和案例 |

服务器账号、权重路径和 OPP 安装位置由接手人填写到本机环境文件。Git 仓库保存源码、接口、指纹和可复现命令。权重、生成的算子包、OM 和逐题设备报告保存在服务器。

## 4. 第一次构建、复测和离线读报告

在已检出的 PR 仓库根目录设置源码位置，并记录本次版本。

```bash
export Q35_SRC="$(git rev-parse --show-toplevel)"
git rev-parse HEAD
```

**冷构建并做真机验收。** 在设备 0 空闲、已加载接收机 OPP 环境的 Bash 中执行。先把示例路径换成接手服务器上的实际路径。`Q35_BUILD` 应为新的或空的目录，后续复测会用到它。

```bash
export CANN_ROOT=/usr/local/Ascend/cann-9.0.0
export RECEIVER_AIR_MANIFEST=/path/to/receiver/artifacts/air-manifest.json
export TARGET_DIR=/path/to/Qwen3.5-4B
export DRAFT_W8A16_DIR=/path/to/qwen3.5-4b-dflash-w8a16
export MODEL_PYTHON=/path/to/ls_llm/bin/python
export DFLASH_PYTHON=/path/to/gate310p/bin/python
export Q35_BUILD=/path/to/new/q35-build

bash "$Q35_SRC/framework/custom_ops/ascend310p3/build.sh" "$Q35_BUILD" --verify
```

若已有 ordinary 实测索引，可在上述命令末尾加 `--ordinary-baseline "$ORDINARY_INDEX"`。它按题目 ID 核对输入 token、设备、EOS、预算和重复次数，只读取历史耗时。看到 `BUILT_310P3` 表示模型和 runner 已构建；看到 `CHECK` 和 `VERIFIED_310P3` 才表示 20 题端到端验收通过。

**复用完整构建，在卡上再测一次。** 以下命令复用上一步的九张 OM、runner 和 `prompts.txt`，在新的目录记录延迟。沿用上面设置的变量和 OPP 环境；新终端需要重新加载这些设置和固定版本源码。`combined.plan` 使用绝对路径，请保留构建目录原位置。

```bash
(
set -eo pipefail
q35_opp=${ASCEND_CUSTOM_OPP_PATH:-}
source "$CANN_ROOT/set_env.sh"
export ASCEND_CUSTOM_OPP_PATH="${q35_opp}${q35_opp:+:}${ASCEND_CUSTOM_OPP_PATH:-}"
"$DFLASH_PYTHON" -B -u - <<'PY'
import json, os, sys, tempfile
from pathlib import Path
built = Path(os.environ["Q35_BUILD"]).resolve(strict=True)
ops = Path(os.environ["Q35_SRC"]) / "framework/custom_ops/ascend310p3"
sys.path.insert(0, str(ops))
from assets import read, receiver_env
from verify import verify_plan

out = Path(tempfile.mkdtemp(prefix="q35-retest-", dir=built.parent))
print("RETEST", out, flush=True)
env = receiver_env(read(os.environ["RECEIVER_AIR_MANIFEST"]))
env.update(AI_RUN_DIR=str(out), ASCEND_WORK_PATH=str(out), ASCEND_CACHE_PATH=str(out / "cache"))
state = {}
verify_plan(built / "build/qwen35_dflash_acl_runner", built / "combined.plan",
            built / "prompts.txt", out, env, state, os.environ.get("ORDINARY_INDEX") or None)
report = out / "verification.json"
report.write_text(json.dumps(state, indent=2) + "\n")
print("VERIFIED_310P3", report)
PY
)
```

**只重新汇总数据。** 将 `Q35_RESULT` 设为已有验收目录的原路径，里面应有 `combined.json`、`combined.json.cases/` 和 `combined.log`。这条命令用 Python 3.10 或以上版本读取文件，不占卡。需要历史 ordinary 对照时同样可追加 `--ordinary-baseline "$ORDINARY_INDEX"`。

```bash
Q35_RESULT="$Q35_BUILD"
"$DFLASH_PYTHON" -B "$Q35_SRC/framework/custom_ops/ascend310p3/verify.py" "$Q35_RESULT" --report-only
```

## 5. 怎样判断结果

以下数字来自设备运行 `q35-pr-metrics-CCnaFW`。输入固定为 8 道短题、12 道长题，thinking 开启，每题预热 1 次、测量 3 次，最多生成 128 个 token，每轮至多提议 15 个。ordinary 复用历史 `gdr-lengths-w55diia2` 同题报告，未重新计时。

| 指标 | 已验收结果 | 怎么解读 |
|---|---:|---|
| 冻结参考一致性 | 最终 token 和停止原因 60/60，完整提议和 Verify 轨迹 60/60 | 参考为相同五层 Draft 主体搭配 FP16 全词表 Head。897-token 跨档前缀状态也须通过 |
| ordinary 输出一致性 | 0/60 条完整生成同时匹配 token 序列和停止原因 | ordinary 是速度对照。两种模式各生成 7,680 个 token。任务质量需另行评估 |
| 接受与产出 | 5,718 / 27,192，接受率 21.03%；每个推测轮发出 3.93 个 token | 用总接受数除以总提议数。1,938 个推测轮发出 7,620 个 token，另有 60 个首 token 来自 Prefill |
| 整网吞吐 | 62.448 tok/s，历史 ordinary 为 24.667 tok/s | 总输出 token 数除以 Prefill 与 Decode 的总秒数，吞吐比为 2.53× |
| 阶段时延 | 平均 Prefill 307.46 ms、Decode 1,742.26 ms，请求 P95 3,764.88 ms | ordinary 平均 Decode 为 4,435.32 ms。对两种模式分别求 Decode 总时长再相除，加速比为 2.55× |
| Decode 图调用 | Draft 10.336 ms/call，Target Verify 43.553 ms/call | 两者每轮各执行一次。Draft C16/C64 合并统计，循环前 context-only 调用另计，均值 1.739 ms/call |
| 显存 | Prefill 共享权重 4,365,868,430 字节，九图就绪 HBM 15,235.39 MiB | 脚本校验共享权重上限。HBM 是模型就绪时的观测值，时延和吞吐也应结合设备负载比较 |

短题与长题的本版吞吐分别为 **72.501** 和 **57.164 tok/s**。这组输入在计时期间用了 M64 和 M512；要评价 M128、M256 的改动，另选会命中相应档位的输入。之前的五数据集 2,563 题评测专门对比 Head，Top-16 与 FP16 Head 的 token 和停止原因 2,563/2,563 对齐，完整轨迹 2,541/2,563 对齐。包含 Target Down 的组合版采用上面的 20 题结果。

## 6. 继续开发时从哪里改

下表的组图及算子源码位于[310P3 目录](../framework/custom_ops/ascend310p3/)，运行时位于[C++ runner](../framework/runtime/cpp/src/)。

| 问题 | 源码入口 | 已验证的选择和原因 |
|---|---|---|
| Draft 每轮提议慢 | `cold_draft.py`、`draft/*/host.cpp`、`draft/*/kernel.cpp` | 一个输入 FC 加五层的 Q、合并 KV、O、合并 Gate/Up 和 Down，共 26 个投影。构建时重排 INT8 权重和 Group128 scale，运行时在片上反量化，通过预取与分块供给 Cube |
| 长提示花时间反复准备 Draft | `draft_context.py`、`acl_chunk.cpp` | 中间特征页只更新五层的十份 K/V 缓存，最后一页留给完整提议。分析时将 `draft_context64` 和 `draft` 分开 |
| Head 更快但输出分叉 | `head.py`，重点看权重打包、候选选择和精排 | 原生 W8A8 做全词表粗筛，设备端复用 FP16 embedding 对 16 个候选做 FP32 点积，按 FP16 舍入并处理并列。固定相同 hidden 后检查候选，再看整轮接受边界 |
| Target Prefill 或 Verify 慢 | `cold_target.py`、`prefill.py`、`gate.py`、`down.py`、`target/op_kernel/` | Prefill 多页合并投影，按页保持 Attention、GDR 和 KV 的状态顺序。32 层 Gate/Up 共用量化输入；Down 只在 M128/M512 启用专用内核。24 个 GDN 层按提交长度直接取四列卷积状态 |
| 吞吐正常但显存上涨 | `build.py`、`rebuild.py`、`acl_chunk.cpp` | 四档使用同一套 N128 Gate/Up 打包权重，按内容指纹绑定设备地址。九图串行共用工作区 |
| 准备性能对照或 PR | `verify.py`、`metrics.py`、本次输出的 `RESULTS.md` | 保留 Commit、输入协议、基线身份、精度结果和每档调用数。区分单算子 msprof、整张 OM 的同步 ms/call、每次生成的累计时延 |

第一次接手算子开发，可以从 [Draft Gate/Up 的布局、host 与 kernel](../framework/custom_ops/ascend310p3/draft/gate_up/) 对照 [checkpoint 打包测试](../tests/test_310p3_build.py)。先确认一条权重在打包端和设备端的地址一致，再分析预取和矩阵乘的时间。

**如何判断值得做。** Down 专项测试中，32 层累计耗时在 M512 从 32.631 降到 23.076 ms，在 M128 从 10.301 降到 7.506 ms。但在另一批 2,563 题中，只有 4 次 M512 和 1,073 次 M128 调用。用实测整图差值乘以调用次数，估算这批请求的整体吞吐收益约为 0.017%。接新优化任务时，先核对真实工作量，再决定投入哪个算子、哪个档位。

## 7. 遇到故障时先看什么

| 现象 | 首先检查 | 项目中出现过的原因 |
|---|---|---|
| ATC 退出 255 | 打开构建目录中对应图的 `atc.log`，找首个具体失败算子、输入 shape 和 tiling 错误 | C16/C64 的 FC、KV 需要对应档位的私有包；重建入口还为 host tiler 准备调度记录文件 |
| 导入 `torch_npu` 时提示 `npu_cache_update_` 不存在 | 核对使用的是哪个入口和哪个 Python | 已验收路径从 receiver AIR 读取 Target，使用 CPU PyTorch 处理 Draft；设备编译交给 CANN 环境 |
| 图可以编译，但单热输入输出大面积错位 | 固定一行或一列单热，分别核对逻辑 K/N、物理 NZ 排列、scale 顺序 | Draft Head 的大词表有设备特定的分段 B 布局。只看 AIR 标注的 ND shape 无法区分底层字节顺序 |
| 最终 token 或轨迹出现差异 | 先核对首个 Prefill token，再找首次不同的提议、接受长度和提交位置 | 历史回放显示，相同输出前缀经过不同分块时可能形成不同的 Target 状态。用同一 hidden 比较 Head，再固定锚点和状态回放 Verify |
| 输出全部对齐，但共享权重多约 1,440 MiB | 对照四档 Prefill 的 Gate/Up 分块宽度和 plan 中 `W` 记录的内容指纹 | M64 使用 N256、宽档使用 N128 时，32 层会多驻留一整份权重。统一 N128 后恢复到验收上限 |
| 得不到 ordinary 加速比 | 核对传入的是实际 ordinary 批次索引，且 `.cases` 完整 | DFlash 单独运行能提供吞吐和时延。比较 Decode 加速比还需要协议相符的 ordinary 原始测量 |

**交接完成的标志**是接手人能在旧 `runs/` 为空时独立完成一次真机验收，能从报告解释 Draft 和 Target 各耗时多少，并能为下一个候选算子选出正确的参考输出、输入档位和性能对照。
