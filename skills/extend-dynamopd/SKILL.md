---
name: extend-dynamopd
description: Add or modify a DynaMOPD distillation objective, scheduling policy, or execution backend while preserving round and token-supervision semantics.
---

# Extend DynaMOPD

Read [`../../AGENTS.md`](../../AGENTS.md) and [`../../docs/extensions.md`](../../docs/extensions.md). Identify the interface the requested behavior actually needs before editing code.

- **Objective or teacher routing:** start at `algorithms/base.py` and `trainer/data.py`. A token loss returns one differentiable value per response token. Keep supervision and student positions aligned; a trajectory has one routed teacher in the current protocol. If changing supervision format, follow its production, transport, and consumption through the executor.
- **Scheduling policy:** start at `scheduler/base.py`, `scheduler/policy.py`, and `scheduler/controller.py`. The policy proposes actions; the controller reserves resources and validates ownership, roles, versions, token intervals, and safe migration points. Use only visible state when estimating remaining generation.
- **Executor:** start at `backends/base.py`, `backends/executor.py`, and `workers/group.py`. Preserve action/completion receipts, placements, capability reporting, clock consistency, and checkpoint validation where resume is supported.

Implement the requested behavior with a focused test of its observable contract. Run the relevant test and, when hardware is available, a GPU job that exercises the changed path; audit that job with `python -m DynaMOPD.tools.audit <run>`. Update the relevant guide when a user-facing option or behavior changes. Explain any executor or supervision path that remains untested.
