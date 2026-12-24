## Preface

This book teaches you to pre-train a language model from random weights, and to choose the hardware for it. It is meant as the foundation for future work: new datasets, new model sizes and new architectures, not one project.

Its method is measurement. Every planning number starts as a published figure or a formula and is replaced by a measurement as soon as one exists. The book's reference machine, a single RTX 3090, supplies the measured numbers in Part I; Part II extends the same method to a 512 GB Mac Studio and to rented NVIDIA clusters. Appendix F links the executable checks. Hardware sketches and exercises require validation on the intended machine.

**The worked examples.** Measurements from the reference machine appear in boxes marked **Reference machine**, so the method and the example stay separate. They come from three fiction runs: a 155M model, and two 337M models with different mixtures and nearly equal budgets (Branch A repeats a clean pool, Branch B widens it). Chapter 10 freezes the analysis at a matched update. They are examples, not the subject: the methods apply to any corpus and any architecture.

**Why pre-training.** Pre-training establishes a distribution over continuations. Later stages can teach facts, new formats and strategies. Budget data generation, verification, rollouts and inference separately. Chapter 26 measures their contribution.

**Who it's for.** You know Python and PyTorch, and what a transformer is in outline. If you are new to the field, start with the one-page [plain-English overview](00b-how-training-works.md). You don't need distributed-systems experience: Part I uses a single accelerator, and Chapter 13 introduces multi-GPU training from there.

**Learning alongside an agent.** Ask the agent to explain what it expects before a run and how each result changes the next decision. The [research workflow](agent/INDEX.md) keeps a history of those predictions and revisions. Try the [worked example](agent/tokenizer-case.md) before reading Chapter 22.

**How it is organized.**

- **Part I — Foundations (Chapters 1–11).** Chapters 1–2 measure and set up the machine. Chapters 3–4 turn raw text into a token stream on disk. Chapters 5–7 define the model and the loop that trains it. Chapters 8–10 make it fast, keep it alive for days, and tell you whether it worked. Chapter 11 covers what follows pre-training: annealing, context extension, chat formats, fine-tuning and preference tuning.
- **Part II — Hardware (Chapters 12–14).** Chapter 12 covers a Mac Studio with 512 GB of unified memory, Chapter 13 rented H100 and B200 clusters, and Chapter 14 compares all three tiers, sets out what kinds of models each makes possible, and gives a pipeline for taking a new architecture from a 10M-parameter prototype to a multi-node run.
- **Part III — Design (Chapters 15–16).** Chapter 15 designs tokenizers from first principles. Chapter 16 surveys the architectures worth exploring beyond the dense transformer: attention variants, mixture-of-experts, recurrent and hybrid models, looped models, new objectives and reasoning models, with the rules for comparing them fairly.
- **Part IV — Practice (Chapters 17–18).** Chapter 17 is about debugging: the numbers to expect, the checks to run before every long run, and the common silent bugs. Chapter 18 runs the trained model: KV cache, sampling, export to standard tools, and quantization.
- **Part V — Advanced laboratories (Chapters 20–27).** Design a controlled experiment, build the data and tokenizer, compare architectures, scale the job and evaluate a release. Start with the [lab guide](LABS.md).
- **Appendix.** Formulas, checklists, notation, a glossary, the reference implementation and a reading list.

The core chapters include exercises: small runs that practise its method, most of them affordable on one GPU.

**One rule above the rest:** a pre-training run is an experiment you can only afford a few of. Freeze the config, verify the data and the parameter count before launch, and make every run resumable. Chapter 9 explains why each one matters, Chapter 17 how to find what went wrong when a run disappoints, and Chapter 13 why all of it matters even more when the hardware is rented by the hour.
