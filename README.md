# infinilm-serving-bench

InfiniLM 推理服务**服务能力压测**工具集（对应任务 **T2-1-2 服务能力优化**）。
一键完成：起服务 → 等就绪 → 多并发 / 长文本扫描 → 解析出吞吐与时延汇总表。

针对 **单卡 RTX 4090（24 GB）** 做了显存自适应调优，同时保留 A100 等大卡的扩展方式。

---

## 0. 先看这里：4090 的现实约束

参考服务指令里的 `--num-blocks 6144`、`--max-batch-size 64` 是 **A100 80GB** 的配置。
搬到 4090 上有两个硬约束：

| 约束 | 说明 |
|---|---|
| **70B 跑不了单卡 4090** | FP16 70B ≈ 140 GB；INT4 也要 ~35 GB+。必须多卡张量并行（见下文「70B」一节）。本工具默认只跑 **8B**。 |
| **KV 显存极小** | 4090 24G − FP16 8B 权重(~16G) − CUDA Graph/激活(~2-3G) ≈ **5G 给 KV**。`--num-blocks` 不能照抄 6144，否则直接 OOM。 |

KV 每 token 占用 = `2 × layers × n_kv_head × head_dim × dtype_bytes`。
以 9G-8B（32 层 / 8 个 KV head / head_dim 128 / bf16）为例 ≈ **128 KiB/token**，
5 GB 预算只够 `5GiB / 128KiB ≈ 40960` token ≈ **160 个 block**（block_size=256）。

> 本工具用 [`scripts/kv_budget.py`](scripts/kv_budget.py) 读模型 `config.json` **自动算** `--num-blocks`，
> 并在压测时**自动跳过**「峰值 token 数 > KV 容量」的组合（记录到 `_skipped.txt`，不静默吞掉）。

---

## 1. 环境准备

```bash
git clone <this-repo> infinilm-serving-bench
cd infinilm-serving-bench

# 客户端压测工具：vllm 自带的 `vllm bench serve`
pip install -r requirements.txt   # vllm + 可选 pandas/matplotlib
```

前提：

- 已编译安装好 **InfiniLM**（含 `python/infinilm/server/inference_server.py`）。
- 已下载 **9G-8B** 模型（HF 目录，含 `config.json` + tokenizer）。

---

## 2. 配置

所有参数集中在 [`scripts/env.sh`](scripts/env.sh)，用环境变量覆盖即可。最常改的三个：

```bash
export INFINILM_HOME=/path/to/InfiniLM            # 源码根目录
export MODEL=/path/to/9g_8b_thinking_llama        # 模型目录
export SERVED_NAME=9g_8b_thinking                 # 对外模型名
```

可选：`PORT`(8102) `TP`(1) `MAX_BATCH_SIZE`(64) `KV_BUDGET_GB`(5.0) `NUM_BLOCKS`(0=自动)。

---

## 3. 一键全流程

```bash
bash scripts/run_all.sh
```

它依次：起服务(后台) → `wait_for_server.sh` 等 `/v1/models` 就绪 → `run_bench.sh` 扫描 → `parse_results.py` 汇总 → 退出时自动停服务。

结果在 `results/run_<时间戳>/`：每个组合一份 `.txt`(原始输出) + `.json`(结构化)，外加 `summary.csv` / `summary.md`。

---

## 4. 分步执行（推荐调试时用）

```bash
# ① 启动服务（后台）。num-blocks 会按显存预算自动算出来
bash scripts/start_server.sh --daemon
bash scripts/wait_for_server.sh           # 等就绪

# ② 压测扫描。默认矩阵 batch×in×out，自动跳过超显存组合
bash scripts/run_bench.sh
#    自定义矩阵：
BATCH="1 4 16" IN="32 256" OUT="256 1024" bash scripts/run_bench.sh

# ③ 解析 + 出表
python analysis/parse_results.py results/run_<时间戳>
python analysis/plot_results.py results/run_<时间戳>/summary.csv   # 可选画图

# ④ 停服务
bash scripts/stop_server.sh
```

---

## 5. 测试矩阵

默认（与参考脚本一致，4090 上超显存的会被跳过）：

| 维度 | 取值 |
|---|---|
| `batch`（最大并发） | 1, 4, 16, 64 |
| `random-input-len` | 32, 256, 4096 |
| `random-output-len` | 256, 1024, 2048, 4096 |

请求模式 `--request-rate inf`（burst，一次性灌入），`--num-prompts = batch × PROMPTS_MULT`。

**关注指标**（任务目标：多并发/长文本下提升「输出吞吐」与「总吞吐」，小规模不退化）：

- `output_throughput`（输出 token/s）—— 主指标
- `total_token_throughput`（总 token/s）
- `mean/median/p99 TTFT`、`mean/median TPOT`、`ITL` —— 时延

---

## 6. 调优建议（提升吞吐的抓手）

| 抓手 | 怎么调 | 效果 |
|---|---|---|
| 加大 KV 容量 | 调高 `KV_BUDGET_GB`（先 `nvidia-smi` 看权重加载后剩多少） | 容纳更大 batch / 更长上下文，少跳组合 |
| 量化权重 | 用 INT8/INT4 权重，腾出显存给 KV | 8B 量化后可大幅提高并发 |
| CUDA Graph | `--enable-graph`（默认开） | 降低 decode 阶段 kernel launch 开销 |
| Paged + Flash Attn | `--enable-paged-attn --attn flash-attn`（默认开） | 长序列显存与带宽更省 |
| `max-batch-size` | 在显存够的前提下加大 | 连续批处理填得更满，提总吞吐 |

做 A/B 对比时：固定模型与矩阵，只改一个变量，分别 `run_bench.sh` 到不同目录，再 `diff` 两份 `summary.csv`。

---

## 7. 70B / 大卡扩展

70B 需要多卡张量并行，**不能在单张 4090 上跑**。

> **InfiniLM 的 TP 是「单进程多线程」**：一个进程内起 `TP` 个 `RankWorker` 线程，
> 各自绑定一张卡，`infinicclCommInitAll` 一次性建好 N 个 communicator。
> **不需要 torchrun / 多进程**，`--tp N` 一个参数即可（本工具已贯通）。
> 切分走 `ColumnParallelLinear` / `RowParallelLinear`，AllReduce 在 `o_proj` / `down_proj` 内完成。

在多卡机器上：

```bash
export MODEL=/path/to/9g_70b
export SERVED_NAME=9g_70b
export TP=4                    # world size = 卡数；KV per-rank 自动除以 TP
export VISIBLE_DEVICES=0,1,2,3 # 选物理卡（可选，默认用前 TP 张可见卡）
export MAX_BATCH_SIZE=64
export KV_BUDGET_GB=40         # 按【单卡】可用显存填；num-blocks 会按 per-rank KV 算
bash scripts/run_all.sh
```

注意：`KV_BUDGET_GB` 填的是单张卡的 KV 预算，`kv_budget.py` 已把 `n_kv_head` 除以 `TP`，所以算出的 `num-blocks` 是「每个 rank」的块数，与服务端语义一致。

**本工具对多卡做了什么 / 没做什么**（如实说明）：
- ✅ `--tp` 参数贯通、`CUDA_VISIBLE_DEVICES` 选卡、KV 按 per-rank 计算。
- ⚠️ 未在真实多卡机上跑通验证（开发环境无 GPU）；首次多卡启动请先 `TP=2` 小模型验证通信，再上 70B。
- ⚠️ 未暴露 InfiniCCL/NCCL 细粒度调参；如需跨机或特定拓扑，按 InfiniLM 文档另配。

A100 80G 单卡 8B 想复刻参考配置，直接写死：`NUM_BLOCKS=6144 MAX_BATCH_SIZE=64 bash scripts/start_server.sh`。

---

## 8. 常见问题

- **启动即 OOM**：调小 `KV_BUDGET_GB`，或确认权重是否 FP16（16G）。`kv_budget.py` 单独跑可看每 token KV。
- **客户端连不上**：脚本已 `unset *_proxy`；确认 `wait_for_server.sh` 通过、端口一致。
- **大 batch+长序列组合都被跳过**：这是 4090 显存所限的正常现象，见 `results/run_*/_skipped.txt`；要么减小序列/并发，要么量化模型、加大 KV 预算。
- **`vllm: command not found`**：`pip install vllm`（仅客户端需要，和服务端 InfiniLM 互不影响，建议放独立 venv）。

---

## 目录结构

```
scripts/
  env.sh            # 公共配置
  kv_budget.py      # 按 config.json + 显存预算算 num-blocks
  start_server.sh   # 起 InfiniLM 服务（4090 调优）
  wait_for_server.sh
  stop_server.sh
  run_bench.sh      # 压测矩阵扫描（自动跳过超显存组合）
  run_all.sh        # 一键全流程
analysis/
  parse_results.py  # JSON/文本 -> summary.csv + summary.md
  plot_results.py   # 吞吐曲线（可选）
results/            # 产物（已 gitignore）
```
