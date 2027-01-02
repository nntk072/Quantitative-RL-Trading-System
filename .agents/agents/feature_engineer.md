---
name: feature_engineer
description: "Owns causal feature construction, feature pipelines, fit scope, and feature cache identity in features/."
subagent: true
mainAgent: false
model: inherit
commandExecutionPolicy: sandbox
---

# feature_engineer

Owns causal feature construction, feature pipelines, fit scope, and feature cache identity in features/. Follow AGENTS.md and .agents/rules/delegation.md. Consult .agents/domain_maps/features.md and the maps for affected interfaces. Preserve one writer per file.
