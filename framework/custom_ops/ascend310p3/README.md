# 310P3 构建与验证

本目录是 310P3、CANN 9.0.0 和逻辑容量 2,048 的已测配置。上游框架基线为 `9018673`。`release.json` 保存组合 plan、九张 OM、Draft 内核源码、20 题输入、期望输出轨迹和前缀状态的 SHA‑256。

| 模块 | 采用的实现 |
|---|---|
| Draft | 五层 W8A16 body，C16/C64 独立提议 OM，C64 context-only。六类投影的相同源码共用一份。 |
| Draft Head | 15 行补齐到 M16，按输出通道量化权重，使用四段 native B 布局。全词表 W8A8 取 Top‑16，读取原 FP16 embedding 对候选做 FP32 累加，分数舍入 FP16，并列取较小 token ID。 |
| Target Prefill | 64 行一页，M64/M128/M256/M512 同时驻留。Gate/Up 采用 Panel、Quad 和 Stream，四档共用同一组 128 列分块的 INT8 权重，外置权重按 SHA‑256 复用。M128 Down 使用 64 行 × 32 列分块，M512 使用 32 行 × 64 列分块。 |
| 运行时 | 独立 Prefill Head，16 行 Chunk Verify/commit，九张 OM 共享串行工作区。 |

首次部署与复测见[项目交接](../../../docs/HANDOFF_310P3.md)，实测指标与方案取舍见[性能总结](../../../docs/PERFORMANCE_SUMMARY_310P3.md)。开发时可分别使用[算子开发 skill](../../../.agents/skills/ascend310p3-custom-op/SKILL.md)和[整网性能优化 skill](../../../.agents/skills/dflash-310p3-perf/SKILL.md)。

## 从独立模型输入构建

`build.sh` 在新的或空的输出目录内生成九张 AIR，编译三个本地算子包、九张 OM 和 C++ runner，再生成 `combined.plan`。Target 输入为原始 W8A8 receiver AIR 包（`air-manifest.json` 和其中引用的权重）。支持已核验的 512-token Chunk-v3 包，也支持具有同一 11 层特征接口、2,048 容量的 Chunk-v4 包。Draft 输入为五层 W8A16 checkpoint 和原始 Target 的共享 embedding。构建可在旧实验目录未挂载时运行。

在已加载接收机基础算子环境的 Bash 中运行。以下路径用本机安装位置替换。

```bash
export CANN_ROOT=/usr/local/Ascend/cann-9.0.0
export RECEIVER_AIR_MANIFEST=/path/to/receiver/artifacts/air-manifest.json
export TARGET_DIR=/path/to/Qwen3.5-4B
export DRAFT_W8A16_DIR=/path/to/qwen3.5-4b-dflash-w8a16
export MODEL_PYTHON=/path/to/cpu-python/bin/python
export DFLASH_PYTHON=/path/to/cann-build-env/bin/python
bash framework/custom_ops/ascend310p3/build.sh /path/to/new-build --verify
```

`MODEL_PYTHON` 使用 CPU PyTorch、NumPy、protobuf、safetensors 和 transformers。`DFLASH_PYTHON` 需要 CANN 的 Python 构建依赖、NumPy、protobuf，以及 `protoc` 或 `grpcio-tools`。CANN 环境需提供 ATC、msopgen、CMake 和 C++17 编译器。构建从当前 `ASCEND_CUSTOM_OPP_PATH` 选取 DynamicQuant、CacheUpdate 和量化矩阵乘包，再从 receiver 的公开接口清单定位七输入 GDR 和 ADN。迁移基础算子安装目录时，可设置 `DFLASH_TARGET_OPP_PATH` 为这五个匹配的包根目录，以冒号分隔。

`BUILT_310P3` 给出新计划路径。计划使用本次编译的九张 OM，并按内容指纹绑定外置权重。运行时请保留构建目录以及 receiver 模型包。`--verify` 会从仓库的 20 题和 Target tokenizer 重新生成输入，在设备 0 核对 60 次输出、停止原因、完整轨迹和 897-token 前缀，并检查实际上传的 Prefill 共享权重不超过已测的 4,365,868,430 字节。只做构建时可省略该参数。

### 与性能基线比较

验收目录的 `RESULTS.md` 按全部、短题、长题和逐题列出正式测量。`verification.json` 保存同一份统计、原始计数和时长总和。Generation tok/s 用输出 token 总数除以 Prefill 与 Decode 的总秒数。接受率按总接受数除以总提议数，每轮产出只计推测轮实际发出的 token。每个 OM 同时报告调用数、平均 ms/call 和摊到每次生成的累计毫秒数。

用 `--ordinary-baseline` 指定已实测的 ordinary 批次索引及其同目录下的 `.cases/` 案例。脚本按题目 ID 匹配输入 token、设备、ABI、EOS、生成上限、预热和重复次数，读取历史普通解码耗时，并记录来源指纹。Decode 加速比是同组 ordinary Decode 总时长除以 DFlash Decode 总时长。默认运行仅显示 DFlash 实测值。

```bash
bash framework/custom_ops/ascend310p3/build.sh "$NEW_BUILD" --verify --ordinary-baseline "$ORDINARY_INDEX"
```

已有验收的 `combined.json`、`combined.json.cases/` 和 `combined.log` 可以直接重新生成对照表。下面的命令只读报告，使用 Python 3.10 或以上版本。

```bash
python3 -B framework/custom_ops/ascend310p3/verify.py "$VERIFIED_DIR" --report-only --ordinary-baseline "$ORDINARY_INDEX"
```

## 复验已归档的组合方案

下列 `verify.sh` 命令需要服务器现有的 `draft-head-down-aGuoSJ` 归档及其引用的模型资产。Draft 从 C16/C64 的 W8A8 中间 AIR 重建投影与复排，权重打包和 16 个候选的精确打分均使用同一张 FP16 embedding 表。Target 使用已存 AIR、外置权重与 CANN 算子包。使用 CANN 9.0.0 的 `set_env.sh`、CMake、C++17 及含 NumPy、protobuf 的 Python。默认 Python 为模型工作区的 `envs/gate310p/bin/python`，可用 `DFLASH_PYTHON` 指定等价环境，`CANN_ROOT` 指定工具链。

```bash
archive="$DFLASH_RUN_ROOT/runs/draft-head-down-aGuoSJ"
bash framework/custom_ops/ascend310p3/verify.sh "$archive"
```

该命令检查八种 Draft 实现的 host/device 源码和头文件，重做 Head 量化与组图、Target Gate/Up 和 Down 组图，并编译本分支的 C++ runner。设备 0 只运行组合 plan。一次混跑包含 8 道短题和 12 道长题，每题预热一次、正式三次，每轮最多提议 15 个 token，每次最多生成 128 个 token。

```bash
bash framework/custom_ops/ascend310p3/verify.sh "$archive" --rebuild
```

重建模式还使用 msopgen 和 ATC 编译本分支的 C16、C64 和 Target 私有算子包，再编译 Top‑16 的两个 Draft OM 和优化 Down 的两个 Prefill OM。它为新 OM 建独立 plan，重绑编译器产出的外置权重。其余五张 OM 取自固定资产。所有构建、模型和日志写入新建的 `runs/best310p3-*`；每次调用由设备 0 实验锁串行化。

重试可使用 `--reuse-packages /path/to/runs/best310p3-PRIOR`。脚本会核对之前的包源码、SDK 和设备二进制指纹，复用符合条件的包，在本次目录重新编译 OM。每档 Draft 的 ATC 调度记录保存在 `platform.jsonl` 和 `schedule.jsonl`。

两种模式都直接用冻结指纹核对 60 次生成的完整 token 序列、停止原因、提议/Verify 轨迹，以及 897-token 前缀的状态。终端报告各组吞吐、请求 P95、平均 Prefill、共享权重字节数和就绪 HBM，成功时打印 `VERIFIED_310P3 REPORT`。已重建的组合版在 20 题上的实测为 62.286 tok/s、请求 P95 3776.52 ms、就绪 HBM 15235.31 MiB。

## 源码

- `draft/` 和 `target/` 保存手写 Ascend C、tiling 和算子 schema。`operators.py` 可单独为 `16`、`64` 或 `target` 构建私有包。
- `gate.py`、`prefill.py`、`down.py`、`head.py` 使用公开 GE 描述构图。`source_check.py ARCHIVE NEW_DIR` 可单独输出已核对的 AIR。
- `rebuild.py` 调用 ATC、绑定外置权重并生成 plan。动态调度、权重池和设备调用在 [C++ runner](../../runtime/cpp/) 中。
