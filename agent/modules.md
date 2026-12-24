# Pick an engineering task

Use the smallest relevant module. The [registry](capabilities.json) records inputs, procedures, constraints, implementation links and metrics. Dependencies describe useful prior context. Skip work already established in the current study. Evidence status refers to the local reference example. An entire project never inherits that status automatically.

| # | Area | Local skill | Read for context |
|---|---|---|---|
| 1 | planning | [$llm-plan](skills/llm-plan/SKILL.md) | [Frame the workload and price the next decision](../20-experiments.md) |
| 2 | data acquisition | [$llm-data-audit](skills/llm-data-audit/SKILL.md) | [Inventory sources and holdouts](../21-corpus-engineering.md) |
| 3 | data processing | [$llm-data-clean](skills/llm-data-clean/SKILL.md) | [Preserve useful structure through cleaning](../21-corpus-engineering.md) |
| 4 | tokenizer engineering | [$llm-tokenizer](skills/llm-tokenizer/SKILL.md) | [Choose a tokenizer under a real constraint](../22-tokenizer-engineering.md) |
| 5 | model architecture | [$llm-architecture](skills/llm-architecture/SKILL.md) | [Test a proposed block against an oracle](../23-architecture-lab.md) |
| 6 | training | [$llm-train](skills/llm-train/SKILL.md) | [Train and recover a checkpoint](../07-the-training-loop.md) |
| 7 | optimization | [$llm-ablation](skills/llm-ablation/SKILL.md) | [Spend equal tuning effort on alternatives](../24-optimization.md) |
| 8 | distributed systems | [$llm-monitor](skills/llm-monitor/SKILL.md) | [Monitor progress across replicas](../25-distributed-training.md) |
| 9 | evaluation | [$llm-evaluate](skills/llm-evaluate/SKILL.md) | [Evaluate on identical targets](../10-evaluation-during-pre-training.md) |
| 10 | post training | [$llm-posttrain](skills/llm-posttrain/SKILL.md) | [Check whether a reward improves the task](../26-post-training.md) |
| 11 | inference | [$llm-export](skills/llm-export/SKILL.md) | [Preserve predictions across runtimes](../18-running-the-model.md) |
| 12 | debugging | [$llm-debug](skills/llm-debug/SKILL.md) | [Find the earliest broken invariant](../17-debugging.md) |
| 13 | research | [$llm-research](skills/llm-research/SKILL.md) | [Build an explanation that survives a new case](../20-experiments.md) |
| 14 | hardware | [$llm-scaling](skills/llm-scaling/SKILL.md) | [Forecast a larger run and assess regret](../06-scaling-laws-and-sizing-the-run.md) |
| 15 | release | [$llm-release](skills/llm-release/SKILL.md) | [Decide whether to advance a release](../27-release.md) |

These skill packages travel with the handbook. Read the linked file directly when the host has no skill discovery. The names with a dollar sign identify skill packages, not shell commands. See [operations](operations.md) for runnable commands and [recipes](recipes/INDEX.md) for larger projects.
