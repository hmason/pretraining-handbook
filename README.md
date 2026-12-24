### A note from Hilary, the human

I've been having a lot of fun training LLMs from scratch with various architectures for specific tasks. It's not hard to do, and you probably need less data and less compute than you think to get reasonable results!

After Anthropic announced that their 5.6 and future models would no longer support pre-training, I had Opus 5.5 write a book on everything it knows about pre-training, then asked Astra 6.3 to review and enhance it. This is entirely machine generated, with a small injection of my philosophy on creating models (every experiment you do should teach you, the human, something new).

The repo is set up for people and machines to use; the book supports human learning, the skills are agent-ready, and the code samples are (hopefully) useful for all.

Patches, errata, and new contributions are very welcome!

# Training an LLM from scratch: a pre-training handbook

Pre-training language models from random weights, on three tiers of hardware: a single RTX 3090 (the measured reference machine), a 512 GB Mac Studio (M5 Ultra), and rented NVIDIA clusters. Written as a foundation for future work, including new architectures.

**[Start with the executable labs](LABS.md)** · [Measured CPU results](results/cpu.md) · [Revision notes](CHANGES.md)

The original hardware chapters use a historical GPT-2 case study. The companion trainer uses RoPE and GQA support. The advanced experiments use small generated corpora and a shared comparison harness. Start with Chapter 20 before committing a training budget.

**[Research with an agent](agent/INDEX.md)** · [Predict the tokenizer result before revealing it](agent/tokenizer-case.md) · [Start a study note](agent/study.md)

**Agent engineering library** · [Choose a task](agent/modules.md) · [Run a controlled comparison](agent/operations.md) · [Study results](agent/recipes/INDEX.md) · [What we learned from the tokenizer follow-up](agent/research/masking.md)

## Contents

- [Preface](00-preface.md)
- [How training works, in plain English](00b-how-training-works.md)

**Part I — Foundations**

- [Chapter 1 — The machine](01-the-machine.md)
- [Chapter 2 — Environment setup](02-environment-setup.md)
- [Chapter 3 — Data](03-data.md)
- [Chapter 4 — Tokenization](04-tokenization.md)
- [Chapter 5 — Architecture](05-architecture.md)
- [Chapter 6 — Scaling laws and sizing the run](06-scaling-laws-and-sizing-the-run.md)
- [Chapter 7 — The training loop](07-the-training-loop.md)
- [Chapter 8 — Throughput and memory](08-throughput-and-memory.md)
- [Chapter 9 — Running the job](09-running-the-job.md)
- [Chapter 10 — Evaluation during pre-training](10-evaluation-during-pre-training.md)
- [Chapter 11 — After pre-training](11-after-pre-training.md)

**Part II — Hardware**

- [Chapter 12 — Pre-training on a Mac Studio (M5 Ultra, 512 GB)](12-mac-studio.md)
- [Chapter 13 — Pre-training on a rented NVIDIA cluster](13-gpu-cluster.md)
- [Chapter 14 — What each machine gets us](14-what-each-machine-gets-us.md)

**Part III — Design**

- [Chapter 15 — Tokenizer design from first principles](15-tokenizer-design.md)
- [Chapter 16 — Architectures to explore](16-architectures-to-explore.md)

**Part IV — Practice**

- [Chapter 17 — Debugging a training run](17-debugging.md)
- [Chapter 18 — Running the trained model](18-running-the-model.md)

**Part V — Advanced laboratories**

- [20 · Design a run that can change your mind](20-experiments.md)
- [21 · From messy sources to auditable training streams](21-corpus-engineering.md)
- [22 · Build, compare and ship a tokenizer](22-tokenizer-engineering.md)
- [23 · Compare architectures with executable references](23-architecture-lab.md)
- [24 · Optimization and numerical stability](24-optimization.md)
- [25 · Distributed training that survives interruption](25-distributed-training.md)
- [26 · From a base model to a verifiable assistant](26-post-training.md)
- [27 · Evaluation, serving and release](27-release.md)

**Appendix**

- [Appendix — Reference](19-reference.md): formulas, checklists, notation, glossary, the reference implementation and further reading
