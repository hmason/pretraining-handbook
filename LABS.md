# Run the textbook labs

Use a fresh environment in the repository root. The CPU examples were run under Python 3.14.4 on Linux with PyTorch 2.11.0+cu128, using CPU tensors. [Direct version pins](code/requirements.lock) record the libraries used. Choose the PyTorch build for your machine. The export test disables optional inference kernels. The base trainer and fixture also ran with tokenizers 0.22.2. Match the pinned version for the measured comparisons.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.lock
export OMP_NUM_THREADS=1
python code/ref_gpt.py --selftest
python code/checks.py --export
python code/pipeline.py
python code/recovery.py
python code/objectives.py
```

The first test checks learning mechanics on a synthetic phrase distribution. The integration test constructs a separate text fixture and compares an interrupted training run with an uninterrupted one. Omit `--export` if running with only the core packages. No corpus download, credentials or rented hardware are needed.

## Replay a release decision

[Section 27.5](27-release.md#275-when-higher-accuracy-costs-more) compares two classifiers and an always-review policy on the same calendar messages. Predict which costs least before running the replay. Only Python 3 and the [recorded predictions](results/calendar.csv) are required. The commands below run offline without installing packages or training a model.

```bash
python code/release_cost.py
python code/release_cost_checks.py
```

## Train a model and export it

The fixture generator makes 400 training documents and 40 validation documents. It requires a new output directory. Use its printed vocabulary size if changing the generator. The trainer picks CUDA when available. Set `CUDA_VISIBLE_DEVICES=""` to reproduce the CPU path.

```bash
work=$(mktemp -d)
python code/corpus.py "$work/data"
python code/ref_gpt.py --data "$work/data" --out "$work/run" --vocab 320 \
  --layers 2 --width 32 --heads 4 --kv-heads 2 --context 32 \
  --micro-batch 4 --accum 1 --updates 30 --warmup 2 --stop 7
python code/ref_gpt.py --out "$work/run" --resume
python code/export_hf.py "$work/run/ckpt.pt" "$work/data/tokenizer.json" "$work/hf"
```

The checkpoint includes optimizer state, config and dataset identity. A fresh run verifies the manifest against files. Resume also checks against the saved manifest digest. For a real run independently pin the expected manifest at launch with `--manifest-sha256`. A consistent but wrong dataset directory can otherwise pass. The companion trainer expects the current fixture schema, dense contiguous IDs and eight reserved controls. Earlier unverified checkpoints and the separate historical GPT-2 project have different formats. Preserve their original environments. Repacking text with a new vocabulary changes ID semantics.

## Follow the research as it happens

Start from the [study note](agent/study.md). Record your prediction before opening the results, then compare the evidence against it at each [research stage](agent/INDEX.md). For a retrospective practice run, [reveal the tokenizer comparison one stage at a time](agent/tokenizer-case.md).

## Run an autonomous proxy study

After setting up the lab environment, try a complete comparison. The runner explains the prediction, reports paired observations and records both the baseline and rejected candidates. Read [the operations guide](agent/operations.md) before using your own data.

```bash
study_root=$(mktemp -d)
python code/handbook.py plan valuation
python code/handbook.py run valuation "$study_root/valuation"
python code/handbook.py brief "$study_root/valuation"
python code/handbook_checks.py
```

## Recreate the evidence

```bash
python code/experiment.py > "$work/cpu.jsonl"
python code/report.py "$work/cpu.jsonl"
python code/optimization.py > "$work/optimizer.jsonl"
python code/serving.py > "$work/serving.jsonl"
```

Open the resulting cpu.md and cpu.svg. Compare to [the recorded table](results/cpu.md), [individual runs](results/cpu.jsonl) and [optimizer sweep](results/optimizer.jsonl). The 64 runs comprise 44 architecture comparisons, 12 tokenizer comparisons and eight mixture runs. The optimizer study adds 28 trials. Timings vary. These tiny experiments test mechanisms and teach comparison design.

| Question | Entry point | Checks or measurements |
|---|---|---|
| Can a source be replayed? | [pipeline.py](code/pipeline.py) | Interrupted publication, corrupt shard, offset recovery and best-fit oracle |
| Does the tokenizer preserve text? | [corpus.py](code/corpus.py), [segmentation.py](code/segmentation.py) | Literal markers, Unicode, indexed BPE and Unigram paths |
| Can a proposed mixer replace attention? | [architectures.py](code/architectures.py), [checks.py](code/checks.py) | Causality, dense oracle gradients, routing, chunked state and isolation |
| Can a run recover? | [recovery.py](code/recovery.py), [distributed.py](code/distributed.py) | Local replay and a separate real multiprocess exercise in Chapter 25 |
| What is the model learning? | [objectives.py](code/objectives.py) | Conditional decoding, patches, retrieval, multi-token targets, denoising and group rewards |
| Do printed listings match the code? | [sync_book.py](code/sync_book.py) | Run with `--check` to detect stale generated sections |

## Evidence boundaries

The original RTX 3090 figures are historical measurements from a separate GPT-2 project. Appendix A preserves its commands for context. The self-contained labs use generated examples and do not require that project. The December 2026 Mac and cluster figures are planning scenarios. Replace prices, specifications and throughput before committing money. No GPU, MLX or live multi-node results are implied by the CPU tests.

Run `python code/audit.py` to check local links, Python syntax, generated listings and the published result counts.
