## Chapter 9 — Running the job

A long run fails in three ways: it never should have started (a wrong config or wrong data), it dies (power, out of memory, a driver fault), or it degrades (spikes, divergence, throttling). Guard against the first with a preflight check, the second with exact resume and a watcher, and the third with monitoring and milestone checkpoints you can roll back to. Chapter 17 covers finding the bugs behind a run that is wrong.

### 9.1 Before launch: preflight

This checklist describes a production launcher. The [lab trainer](code/ref_gpt.py) checks file identity and stream bounds. Pass the independently recorded digest via `--manifest-sha256`. For a large run, also implement the budget and meta-device checks below.

1. Dataset vocabulary size, tokenizer hash and dataset hashes match the frozen config.
2. The tokenizer file on disk still hashes to the pinned value.
3. Each `.bin` file has exactly (bytes per token) × (its token count) bytes, and its SHA-256 matches the manifest.
4. The scheduled tokens (updates × micro-batch × accumulation × context) equal what the config intends (for example one pass over the stream).
5. A model built on the meta device has exactly the configured parameter count.
6. A load of the first and last window has all ids below the vocabulary size, and targets are inputs shifted by one.

Then run a **smoke test**: 30 updates into a scratch directory, including a stop and a resume. It measures real tokens/s and proves that resume works. Only then launch the real run.

> **Reference machine.** `scale/launch_scale.py` does all six checks. `launch_scale.py --config X.json --smoke /tmp/... --stop 30` runs the smoke test.

### 9.2 Launch and supervise

Launch detached (`setsid nohup`), append to the run's log, and record the PID. A watcher polls the PID every few minutes. When the trainer exits, it either records that the run is done (the log reached the final checkpoint) or resumes it, up to a few times, before raising an alert. Resuming automatically is safe only because resume is exact (Chapter 7.7) and a lock file stops two trainers writing to one run.

> **Reference machine.** `watch.sh` polls every 2 minutes and resumes up to 3 times before writing `NEEDS_ATTENTION`.

### 9.3 What to watch

| Signal | Healthy | Investigate when |
| --- | --- | --- |
| Train loss | Noisy, falling | A jump of more than \~0.2 that doesn't recover within a few hundred updates |
| Validation loss | Smooth, falling | It rises across 3+ evaluations |
| Gradient norm (pre-clip) | Settles below the clip value after warm-up, slowly rising late in training | Climbs steadily, or repeated spikes |
| Tokens/s | Flat | Drifts down: throttling, disk or another process |
| Largest attention and output logits | Bounded | Growing steadily (add QK-norm or z-loss, 7.8) |
| Accelerator temperature and clocks | No throttling | Throttle reasons in `nvidia-smi -q -d PERFORMANCE` |
| Free disk | Above 2× one checkpoint | Below 10 GB |

`clip_grad_norm_` already returns the pre-clip gradient norm, so logging it is free. Send all of these to `wandb` or a JSON-lines file you can plot.

> **Reference machine.** Validation loss every 250 updates has a step-to-step standard deviation of 0.005; tokens/s is flat at 14,816; 76°C at 410 W. `train.py` does not log gradient norm yet (Appendix B shows the change).

### 9.4 Checkpoints you can roll back to

A rolling checkpoint protects against a crash, not against a slow divergence you notice 2,000 updates later. Keep milestones too: copy the checkpoint to bulk storage every few percent of the run, and keep a weights-only bf16 copy of each for evaluation. Milestones are also what checkpoint averaging (Chapter 7.6) and late-run evaluation (Chapter 10.6) need.

> **Reference machine.** `ckpt.pt` (4.04 GB with optimizer state) is overwritten every 250 updates. A milestone every 10,000 updates is 19 copies, 77 GB, on the 6 TB disk; a weights-only bf16 copy is 0.7 GB.

### 9.5 Loss spikes and divergence

A spike is a sudden jump in loss. Most recover on their own within a few hundred updates. If one doesn't:

1. Roll back to a checkpoint a few hundred updates before the spike.
2. Skip the batches around the spike (advance the data cursor), or lower the peak LR by 20–30% for the rest of the run.
3. If it recurs, add stabilizers: QK-norm (Chapter 5), z-loss (a 10⁻⁴ × log²Z penalty on the output softmax's normalizer, 7.8), and β₂ = 0.95 if not already set.

The usual causes are a learning rate too high for the model's size, attention logits growing without bound, or a bad batch (corrupted or extremely repetitive text). The third is why Chapter 3 matters: when a spike recurs at the same data position after a rollback, decode that batch and read it.

### 9.6 Keep a run journal

Write down every launch, resume, anomaly and decision with its time and update number. Five days later you won't remember why update 61,000 looks odd, and a journal is what makes a run reproducible by someone else.

> **Reference machine.** `scale/PG19-and-pilot.md` and each config's `status` field serve as the journal.

### Exercises

1. Write the six preflight checks for your own data format, and break each one deliberately to see it fail.
2. Kill a training run with `kill -9` mid-update and resume it. Confirm the next 100 losses match an uninterrupted run.
3. Inject a corrupted batch (all one token) at a fixed step and watch what the loss and gradient norm do.

**Advanced lab** · [25 · Distributed training that survives interruption](25-distributed-training.md)
