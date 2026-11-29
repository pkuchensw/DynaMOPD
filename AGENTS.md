# Agent guide for DynaMOPD

This file applies to work in this repository. Start with [README.md](README.md) (or [README_CN.md](README_CN.md)) for the user workflow. Read the task-specific skill below when it fits the request. These guides describe the current code; verify a claim against the implementation before changing behavior or documenting a result.

## Find the right code

| Task | Start here |
| --- | --- |
| CLI, input and round lifecycle | [`run.py`](run.py), [`trainer/driver.py`](trainer/driver.py), [`trainer/data.py`](trainer/data.py) |
| Scheduling and request state | [`scheduler/controller.py`](scheduler/controller.py), [`scheduler/protocol.py`](scheduler/protocol.py), [`scheduler/policy.py`](scheduler/policy.py) |
| Teacher routes and objectives | [`algorithms/base.py`](algorithms/base.py), [`algorithms/`](algorithms/) |
| Real GPU execution | [`backends/sglang_engine.py`](backends/sglang_engine.py), [`backends/fsdp2.py`](backends/fsdp2.py), [`workers/group.py`](workers/group.py) |
| Local or Ray placement | [`backends/executor.py`](backends/executor.py), [`cluster/topology.py`](cluster/topology.py), [`cluster/ray.py`](cluster/ray.py) |
| Audit and evaluation | [`tools/audit.py`](tools/audit.py), [`tools/timeline.py`](tools/timeline.py), [`tools/quality.py`](tools/quality.py) |

The operating guides are [training and inference](docs/runtime.md) and [extension interfaces](docs/extensions.md). Configuration examples live in [`configs/`](configs/); inspect the selected recipe before assuming its hardware, model, or length limits.

## Preserve the training contract

- Every trajectory in a round belongs to one student version. A request carries its assigned teacher route and token positions through scoring and migration.
- Scoring delivers supervision for the corresponding generated token intervals. A trajectory enters training only when the required intervals are available. Keep token IDs and position semantics aligned between the student and routed teacher.
- All participating training groups contribute to the round's effective-token normalization. The optimizer commits once for the round; rollout engines acknowledge the new weights before the next round starts.
- A scheduling action must respect ownership, GPU role leases, in-flight work, and migration safe points. Do not bypass controller checks to make a policy appear faster.
- A resumable checkpoint needs training state. An exported inference model alone is not a resumable checkpoint; consult [checkpoint behavior](docs/runtime.md#run-and-resume-the-default-job) before changing save or resume logic.

When changing one of these paths, trace the effect through the controller, affected GPU executor, and audit where relevant. A layout check is evidence about placement only.

## Validate the change

Run focused unit tests for source changes. Passing the current test suite does not establish GPU training behavior:

```bash
python -S -m unittest discover -s tests -v
```

For changes to Ray placement, `--check-layout` can check reservations offline:

```bash
python -m DynaMOPD.run --config configs/sglang-tp1-fsdp2-8xh20.json \
  --cluster-config configs/ray-32gpu.json \
  --rollout-tp-profile configs/h20-rollout-tp1-tp4.json --check-layout
```

Run a GPU job when the requested change requires GPU behavior and suitable hardware and models are available. Use a fresh output directory and audit the trace. State the exact command and result; do not describe static inspection or a layout check as GPU validation. Update the relevant user guide when flags, config behavior, inputs, outputs, or limitations change.

## Task skills

Each skill is a self-contained workflow. Read its `SKILL.md` when that task applies:

| Skill | Use it for |
| --- | --- |
| [Run training](skills/run-training/SKILL.md) | Preparing, launching, resuming, and checking a GPU job |
| [Extend DynaMOPD](skills/extend-dynamopd/SKILL.md) | Adding or changing an objective, policy, or executor |
| [Diagnose a run](skills/diagnose-run/SKILL.md) | Explaining an unexpected result or failure from logs and receipts |

Do not edit generated run artifacts or local models as a substitute for fixing the source. `runs/`, `states/`, and `models/` are local job data. Preserve unrelated working-tree changes.
