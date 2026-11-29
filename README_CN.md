<h1 align="center"><img src="docs/dynamopd-logo.png" alt="DynaMOPD" width="600"></h1>
<p align="center">面向语言模型的同步多教师在线策略蒸馏框架</p>
<p align="center"><a href="README.md">English</a> · <strong>简体中文</strong></p>

## MOPD：一轮在线策略蒸馏

```mermaid
flowchart LR
  S(["学生 v<br/>生成回答"]) -->|路由 A| A["教师 A<br/>评分前缀"]
  S -->|路由 B| B["教师 B<br/>评分前缀"]
  A --> L["在线策略逐 token 损失"]
  B --> L
  S --> L
  L --> U(["更新一次<br/>学生 v+1"])
```

每条请求只对应一条教师路由。同一轮的回答都来自学生版本 `v`；优化器每轮只更新一次。

## DynaMOPD：推理中的持续调度与任务重叠

```mermaid
flowchart LR
  C{"控制器<br/>选择动作"}
  C -->|生成| G0["GPU 0–1<br/>SGLang 生成"]
  C -->|迁移 · 切换| G1["GPU 2–3<br/>生成 → 教师"]
  C -->|评分| G2["GPU 4–5<br/>教师评分"]
  C -->|训练| G3["GPU 6–7<br/>FSDP2 反向传播"]
  G0 --> E["任一动作回报<br/>刷新状态"]
  G1 --> E
  G2 --> E
  G3 --> E
  E -.->|重新规划| C
  E -->|本轮完成| U(["归并梯度 · 更新一次<br/>发布 v+1"])
```

图中 8 张 GPU 分为四个双卡组。在安全的生成块边界，控制器可把 GPU 2–3 上未完成的请求迁出，再让该卡组转去教师评分；其他卡组同时继续生成、评分或训练。任一动作完成都会刷新状态并触发重新规划；所有生成引擎确认 `v+1` 后才进入下一轮。

仓库同时面向研究者和编程 agent。可以直接交给 agent 这样的任务：

> 阅读 [AGENTS.md](AGENTS.md) 和[运行训练 skill](skills/run-training/SKILL.md)，在我的 GPU 主机上准备并运行四卡示例，审计事件记录并解释结果。

> 阅读 [AGENTS.md](AGENTS.md) 和[扩展 DynaMOPD skill](skills/extend-dynamopd/SKILL.md)，为我的任务添加调度策略，并报告用于验证的测试及 GPU 作业。

## GPU 快速开始

最小的随包训练配置需要四张可见 GPU，包含八条示例提示、两个教师和两轮训练。运行环境需要 Linux、CUDA 和兼容的 GPU 依赖；`models/` 或 `DYNAMOPD_MODEL_ROOT` 中须有 `Qwen2.5-0.5B-Instruct`、`Qwen2.5-0.5B`、`Qwen2.5-Math-1.5B-Instruct`。[配置](configs/minimal-4gpu.json) · [示例数据](data/native-smoke.jsonl) · [依赖声明](pyproject.toml)

```bash
python -m pip install -e '.[gpu]'
export DYNAMOPD_MODEL_ROOT="${DYNAMOPD_MODEL_ROOT:-$PWD/models}"
for model in Qwen2.5-0.5B-Instruct Qwen2.5-0.5B Qwen2.5-Math-1.5B-Instruct; do
  hf download "Qwen/$model" --local-dir "$DYNAMOPD_MODEL_ROOT/$model"
done
RUN_DIR=runs/first-four bash examples/minimal.sh
python -m DynaMOPD.tools.audit runs/first-four
```

已有检查点时可跳过下载循环。`examples/minimal.sh` 还接受其他 CLI 参数。成功运行两轮后，输出目录下会有 `metrics.jsonl`、`events.jsonl` 和 `gpu-timeline.html`；事件中的 `rollout_barrier` 表示新版本学生权重已发布到所有生成引擎。使用其他配置前，应按提示和回答的长度检查模型实际可用的上下文窗口。检查点、恢复训练、监控及评估见[训练与推理指南](docs/runtime.md)。

## 一轮训练如何运行

- **任务重叠。** 教师可以在其他请求继续生成时评分；监督齐全的回答可以先进入梯度累积。
- **弹性 GPU 卡组。** 控制器可在生成分块的安全边界迁移请求，把空出的卡组用于评分或训练。布局允许时，`elastic_tp` 策略可为尾部请求扩大张量并行度。
- **可扩展决策。** 内置策略包括 `natural`、`merge`、`cost_search`、`elastic_tp`；目标函数包括 on-policy K1、采样反向 KL、采样前向 KL 和教师 top-k 交叉熵。[扩展接口](docs/extensions.md)
- **统一控制协议。** 本地 worker 和 Ray actor 执行同一套调度动作，并留下可审计的事件记录。[训练与推理](docs/runtime.md)

## 按任务选择入口

| 目标 | 入门资料 | Agent skill |
| --- | --- | --- |
| 准备和检查真实训练 | [训练与推理](docs/runtime.md) | [运行训练](skills/run-training/SKILL.md) |
| 添加目标函数、策略或执行器 | [扩展指南](docs/extensions.md) | [扩展 DynaMOPD](skills/extend-dynamopd/SKILL.md) |
| 排查异常作业 | [监控与评估](docs/runtime.md#monitoring-and-evaluation) | [诊断作业](skills/diagnose-run/SKILL.md) |

参与开发的 agent 请先阅读 [AGENTS.md](AGENTS.md)，其中列出了代码位置、每轮训练的不变量和验证命令。人工开发者也可直接使用这些指南。

## 仓库结构

| 路径 | 职责 |
| --- | --- |
| [`trainer/`](trainer/) | 作业配置、数据、训练轮次、指标记录 |
| [`scheduler/`](scheduler/) | 轨迹状态、动作验证、调度策略、分批 |
| [`algorithms/`](algorithms/) | 教师路由和逐 token 蒸馏损失 |
| [`backends/`](backends/) | SGLang、FSDP2、评分、权重传递 |
| [`workers/`](workers/) 与 [`cluster/`](cluster/) | GPU 卡组 worker、本地及 Ray 资源布局 |
| [`tools/`](tools/) | 审计、时间线、评估和标定 |
| [`configs/`](configs/) 与 [`docs/`](docs/) | 示例配置和操作指南 |

## 验证范围

本地后端已在 8×H20 上运行双教师和三教师作业。仓库尚未记录四卡示例的端到端 GPU 验证。32 卡和 64 卡 Ray 布局通过离线资源检查，尚无公开的多机吞吐测量。较大的配置应作为起点，并在目标硬件上检查模型上下文、显存预算和推理引擎行为。执行 `python tools/design_walkthrough.py` 并打开 `runs/system-design.html`，可查看带源码链接的系统图解。

## 许可与致谢

DynaMOPD 采用 [Apache 2.0 许可证](LICENSE)；模型与数据集各自遵循原许可证。训练目标参考了 [verl](https://github.com/verl-project/verl)。
