---
name: diagnose-run
description: Diagnose a failed, stalled, or unexpected DynaMOPD GPU training run from its logs, events, metrics, and action receipts.
---

# Diagnose a DynaMOPD run

Read [`../../AGENTS.md`](../../AGENTS.md) and the monitoring section of [`../../docs/runtime.md`](../../docs/runtime.md). Ask for a run directory only if it is not already available in the workspace or user context.

1. Determine whether the run used the local GPU executor or Ray. Read `run.json` or the `config` event in `events.jsonl`, then `driver.log` and `metrics.jsonl`. Preserve the run's model, policy, version, and topology when reproducing.
2. Run `python -m DynaMOPD.tools.audit <run-dir>` if the trace is complete enough. Locate the first missing, rejected, or failed operation in `events.jsonl`; compare its `dispatch` with the matching `complete` receipt and nearby version, ownership, teacher, and token intervals. Use the timeline for overlap and idle periods.
3. Trace that operation through `scheduler/controller.py`, its worker or backend, and the relevant configuration. For a scheduling estimate, compare `schedule_search` predictions with the actual receipts. For a resume failure, check the latest published version and checkpoint contents. For a length failure, check both model context and engine request limits.
4. State the observed failure, evidence, likely cause, and the smallest reproducible command. Fix code when the task includes repair, then repeat the narrow check and audit. If evidence is incomplete, name the missing event or hardware observation rather than guessing.

Keep scheduling predictions, placement checks, and GPU measurements distinct in the conclusion.
