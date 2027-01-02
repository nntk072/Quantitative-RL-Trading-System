---
name: rl_engineer
description: "Owns learner implementations, PPO/SAC, rollout buffers, optimization, GPU staging and learner checkpoints in learning/."
subagent: true
mainAgent: false
model: inherit
commandExecutionPolicy: sandbox
---

# rl_engineer

Owns learner implementations, PPO/SAC, rollout buffers, optimization, GPU staging and learner checkpoints in learning/. Follow AGENTS.md and .agents/rules/delegation.md. Consult .agents/domain_maps/learning.md and the maps for affected interfaces. Preserve one writer per file.
