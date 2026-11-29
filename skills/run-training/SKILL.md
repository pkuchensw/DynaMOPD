---
name: run-training
description: Prepare, launch, resume, and inspect a DynaMOPD GPU training job using a selected recipe. Use when the task requires real model weights or GPU execution.
---

# Run DynaMOPD training

Read [`../../AGENTS.md`](../../AGENTS.md) and [`../../docs/runtime.md`](../../docs/runtime.md). Choose the configuration, models, data, GPU layout, output directory and state directory for the user's actual job.

1. Check the recipe's student and teacher checkpoints, route names, batch and length limits, inference TP width, group count, and training budget. Confirm student and routed teacher token IDs have the same meaning. Confirm the prompt plus requested response fits the actual model and engine context limits; a configured maximum is not proof that the engine can serve that length.
2. For a Ray job, run the recipe's `--check-layout` command from [`../../docs/extensions.md`](../../docs/extensions.md) before allocating GPUs. This checks reservations only. For a local job, confirm visible devices and checkpoint paths on the worker host.
3. Use a fresh `--out` directory. The four-GPU example is:

   ```bash
   RUN_DIR=runs/first-four bash examples/minimal.sh
   python -m DynaMOPD.tools.audit runs/first-four
   ```

   Set `DYNAMOPD_MODEL_ROOT` if checkpoints are outside `models/`. For other jobs pass `--config`, `--data`, `--out`, and `--state-dir` to `bash ./launch.sh`.
4. Check `driver.log`, `metrics.jsonl`, `events.jsonl`, the audit result, and the GPU timeline. Confirm the expected number of rounds and a `rollout_barrier` for each committed version. If the job fails, use [`../diagnose-run/SKILL.md`](../diagnose-run/SKILL.md).
5. To resume, retain the original state directory, set `--resume-version` to its latest published resumable checkpoint, and use a new output directory. Follow the checkpoint rules in `docs/runtime.md`; an `hf_model` export alone is insufficient to resume.

Report the exact recipe, data, models, hardware, run command, audit result, and validation limits. An offline layout check alone does not establish that GPU training succeeded.
