---
trigger: model_decision
description: "Use for every task: interrupted or timed-out commands, deletions and overwrites, owner-level decisions, and stopping after a user stop request."
---

# Agent conduct

These rules complement [core-execution.md](core-execution.md) and
[`AGENTS.md`](../../AGENTS.md) universal safety. They cover behaviour that the
other rules do not state.

- **Interrupted or timed-out commands:** before re-running one, check the
  current state (files, git status, job queue, running processes). It may have
  partly run or may still be running in the background. Re-run only the
  missing part.
- **Deletions and overwrites:** look at the target first and confirm it is
  owned by the current task. Never delete or overwrite files, branches,
  worktrees, or artifacts that were not created by the current task unless
  the user authorizes it.
- **Owner-level decisions:** when a choice is reversible and within the task
  scope, decide it yourself. Record the decision, its reason, and the evidence
  in the task's decision log under `logs/agents/<canonical_role_id>/<date>_<task>/`
  and name it in the final message so the user can redirect it.
- **Stop requests:** when the user says stop or pauses for quota, stop
  starting new work immediately. Report what is finished, what is partial,
  and what was not verified. Leave partial work in a clearly named, unstaged
  state.
- **Reporting:** do not present a partly completed step as done. Name any
  blocker with the exact missing input, and finish independent parts first.
