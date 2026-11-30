<h1 align="center"><img src="docs/dynamopd-logo.png" alt="DynaMOPD" width="600"></h1>
<p align="center">Synchronous multi-teacher on-policy distillation for language models</p>
<p align="center"><strong>English</strong> · <a href="README_CN.md">简体中文</a></p>

## MOPD: one on-policy distillation round

```mermaid
flowchart LR
  S(["Student v<br/>generate answers"]) -->|route A| A["Teacher A<br/>score prefixes"]
  S -->|route B| B["Teacher B<br/>score prefixes"]
  A --> L["On-policy token loss"]
  B --> L
  S --> L
  L --> U(["One update<br/>Student v+1"])
```

Each request has one teacher route. All answers use student version `v`; the optimizer updates once per round.

## DynaMOPD: reschedule while inference continues

```mermaid
flowchart LR
  C{"Controller<br/>choose actions"}
  C -->|decode| G0["GPU 0–1<br/>SGLang rollout"]
  C -->|move · switch| G1["GPU 2–3<br/>rollout → teacher"]
  C -->|score| G2["GPU 4–5<br/>teacher scoring"]
  C -->|train| G3["GPU 6–7<br/>FSDP2 backward"]
  G0 --> E["Any action receipt<br/>refresh state"]
  G1 --> E
  G2 --> E
  G3 --> E
  E -.->|replan| C
  E -->|round complete| U(["Reduce · update once<br/>publish v+1"])
```

This eight-GPU example has four two-GPU groups. At a safe chunk boundary, the controller can move an unfinished request off GPU 2–3 and reuse that group for teacher scoring while other groups keep decoding, scoring or training. Any completion refreshes the visible state and triggers replanning; the next round waits for all rollout engines to acknowledge `v+1`.

The repository is designed for both researchers and coding agents. Give an agent a task such as:

> Read [AGENTS.md](AGENTS.md) and [skills/run-training/SKILL.md](skills/run-training/SKILL.md). Prepare the four-GPU example, run it on my GPU host, audit its trace, and explain the result.

> Read [AGENTS.md](AGENTS.md) and [skills/extend-dynamopd/SKILL.md](skills/extend-dynamopd/SKILL.md). Add a scheduling policy for my workload and report the tests and GPU runs that validate it.

## Get started on GPUs

The four-GPU template runs eight example prompts through two teacher routes over two rounds. Install the GPU dependencies on Linux with CUDA, then supply local checkpoints for the student and the `math` and `general` routes. Choose checkpoints with compatible token IDs and enough context for the prompt and response limits. [Configuration](configs/minimal-4gpu.json) · [Example data](data/native-smoke.jsonl) · [Dependencies](pyproject.toml)

```bash
python -m pip install -e '.[gpu]'
RUN_DIR=runs/first-four bash examples/minimal.sh \
  --student /path/to/student \
  --teacher math=/path/to/math-teacher \
  --teacher general=/path/to/general-teacher
python -m DynaMOPD.tools.audit runs/first-four
```

`examples/minimal.sh` accepts additional CLI arguments. A successful two-round run writes `metrics.jsonl`, `events.jsonl`, and `gpu-timeline.html` under its output directory. The trace's `rollout_barrier` events mark publication of each updated student version. See [training and inference](docs/runtime.md) for checkpoints, resuming, monitoring and evaluation.

## How a round works

- **Overlapped work.** A teacher can score a completed prefix while other requests are still decoding. A fully scored answer can enter gradient accumulation before the round's other answers finish.
- **Elastic GPU groups.** The controller can migrate a request at a safe chunk boundary and assign a freed group to scoring or training. The `elastic_tp` policy can widen tensor parallelism for a tail request when the configured layout allows it.
- **Pluggable decisions.** Built-in policies are `natural`, `merge`, `cost_search`, and `elastic_tp`. Built-in objectives include on-policy K1, sampled reverse KL, sampled forward KL, and teacher top-k cross-entropy. [Extension interfaces](docs/extensions.md)
- **One control protocol.** Local workers and Ray actors execute the same scheduler actions and produce auditable traces. [Training and inference](docs/runtime.md)

## Choose a workflow

| Goal | Starting point | Agent skill |
| --- | --- | --- |
| Prepare and inspect a real training run | [Training and inference](docs/runtime.md) | [Run training](skills/run-training/SKILL.md) |
| Add an objective, policy, or executor | [Extension guide](docs/extensions.md) | [Extend DynaMOPD](skills/extend-dynamopd/SKILL.md) |
| Investigate an unexpected run | [Monitoring and evaluation](docs/runtime.md#monitoring-and-evaluation) | [Diagnose a run](skills/diagnose-run/SKILL.md) |

Agent contributors should read [AGENTS.md](AGENTS.md) first. It maps the code, names the round-level invariants, and gives the verification commands. Human contributors can use the same guides directly.

## Repository map

| Path | Responsibility |
| --- | --- |
| [`trainer/`](trainer/) | Job configuration, data, round lifecycle, tracking |
| [`scheduler/`](scheduler/) | Trajectory state, action validation, policies, batching |
| [`algorithms/`](algorithms/) | Teacher routing and token-level distillation losses |
| [`backends/`](backends/) | SGLang, FSDP2, scoring, weight transfer |
| [`workers/`](workers/) and [`cluster/`](cluster/) | GPU group workers, local and Ray placement |
| [`tools/`](tools/) | Audit, timeline, evaluation and calibration |
| [`configs/`](configs/) and [`docs/`](docs/) | Recipes and operating guides |

## Validation scope

Earlier local runs used two or three teachers on 8×H20. The model-neutral templates require validation with the checkpoints chosen for each job. The 32- and 64-GPU Ray layouts passed offline placement checks. For a design walkthrough with source links, run `python tools/design_walkthrough.py` and open `runs/system-design.html`.

## License and acknowledgments

DynaMOPD is licensed under [Apache 2.0](LICENSE); models and datasets retain their own licenses. The training objective draws on work from [verl](https://github.com/verl-project/verl).
