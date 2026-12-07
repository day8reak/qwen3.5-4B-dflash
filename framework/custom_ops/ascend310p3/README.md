# 310P3 构建与验证

本目录是 310P3、CANN 9.0.0 和逻辑容量 2,048 的已测配置。上游框架基线为 `9018673`，实验源码固定在 [8f06ff1](https://github.com/SuperFCZ/qwen3.5-4B-dflash/commit/8f06ff19461dc776e68561cc648c8cd946d4110b)。`release.json` 保存组合 plan、九张 OM、Draft 内核源码、20 题输入、期望输出轨迹和前缀状态的 SHA‑256。

| 模块 | 采用的实现 |
|---|---|
| Draft | 五层 W8A16 body，C16/C64 独立提议 OM，C64 context-only。六类投影的相同源码共用一份。 |
| Draft Head | 15 行补齐到 M16，按输出通道量化权重，使用四段 native B 布局。全词表 W8A8 取 Top‑16，读取原 FP16 embedding 对候选做 FP32 累加，分数舍入 FP16，并列取较小 token ID。 |
| Target Prefill | 64 行一页，M64/M128/M256/M512 同时驻留，外置权重按 SHA‑256 复用。Gate/Up 采用 Panel、Quad 和 Stream。M128 Down 使用 64 行 × 32 列分块，M512 使用 32 行 × 64 列分块。 |
| 运行时 | 独立 Prefill Head，16 行 Chunk Verify/commit，九张 OM 共享串行工作区。 |

## 运行

需要服务器现有的 `draft-head-down-aGuoSJ` 归档及其引用的模型资产。Draft 从 C16/C64 的 W8A8 中间 AIR 重建投影与复排，权重打包和 16 个候选的精确打分均使用同一张 FP16 embedding 表。Target 使用已存 AIR、外置权重与 CANN 算子包。使用 CANN 9.0.0 的 `set_env.sh`、CMake、C++17 及含 NumPy、protobuf 的 Python。默认 Python 为模型工作区的 `envs/gate310p/bin/python`，可用 `DFLASH_PYTHON` 指定等价环境，`CANN_ROOT` 指定工具链。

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
