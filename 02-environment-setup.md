## Chapter 2 — Environment setup

A training environment needs four things: a framework build that matches the accelerator's driver, the data tools, a check that the accelerator's fast paths work, and a project layout that makes runs safe to repeat. Build it once, write down how, and check it before every run.

### 2.1 One environment per project and target

For the runnable edition follow [LABS.md](LABS.md). The following is the original project setup. Record a separate environment per project and target. On NVIDIA hardware, PyTorch's wheels ship their own CUDA runtime, so the system CUDA toolkit is needed only to compile custom kernels. The driver must be at least as new as the runtime in the wheel.

```bash
python3 -m venv ~/llm
~/llm/bin/pip install --upgrade pip
~/llm/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
~/llm/bin/pip install numpy tokenizers tiktoken datasets pyarrow wandb
~/llm/bin/pip freeze > ~/llm-work/requirements-lock.txt
```

Save the `pip freeze` output with each run's config. A run that cannot be reproduced six months later usually fails on a framework version, not on the code. On a Mac, MLX replaces PyTorch for training (Chapter 12.6). On a rented cluster, use the provider's image, or a container you built and tested beforehand (Chapter 13.4).

> **Reference machine.** `~/llm` holds PyTorch 2.11 with CUDA 12.8 wheels, `tokenizers`, `tiktoken`, `datasets`, `numpy` and `wandb`. Check wheel, driver and hardware compatibility as a set. The system CUDA toolkit (12.4) is not used for training.

### 2.2 Install the tools you will need later

- **Data:** `datasets`, `pyarrow`, and `datatrove` for web-scale filtering and dedup (Chapter 3).
- **Tokenizers:** `tokenizers` to train, `tiktoken` to compare against reference tokenizers (Chapters 4 and 15).
- **Tracking:** `wandb`, or plain JSON-lines logs you can plot. Either is fine; losing a run's history is not.
- **Evaluation:** `lm-eval` (EleutherAI's harness) and `transformers`, for converting checkpoints (Chapters 10 and 18).

### 2.3 Check the machine before every run

A short script should prove the four things a run depends on, and finish in under a minute:

1. The accelerator is visible and supports bf16.
2. A large bf16 matmul (8,192²) runs near the expected peak.
3. Causal attention runs through the fused kernel (FlashAttention via `F.scaled_dot_product_attention`).
4. `torch.compile` compiles and runs a small model.

```python
import time, torch, torch.nn.functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
for _ in range(3): a @ a
torch.cuda.synchronize(); t = time.time()
for _ in range(20): a @ a
torch.cuda.synchronize()
print(f"bf16 matmul: {20 * 2 * 8192**3 / (time.time() - t) / 1e12:.1f} TFLOP/s")
q = torch.randn(4, 16, 2048, 64, device="cuda", dtype=torch.bfloat16)
with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
    F.scaled_dot_product_attention(q, q, q, is_causal=True)
f = torch.compile(torch.nn.Sequential(torch.nn.Linear(512, 512), torch.nn.GELU()).cuda())
f(torch.randn(64, 512, device="cuda"))
print("flash attention and torch.compile: ok")
```

Run it only while the accelerator is idle; the timing is meaningless while another job holds it. A matmul figure far below 85–95% of spec means throttling, the wrong power profile or another process.

> **Reference machine.** `~/llm-work/check_gpu.py` does these four checks. On an idle 3090 the bf16 matmul lands at 60–70 TFLOP/s.

### 2.4 A project layout that keeps runs safe

The exact names matter less than three rules:

1. **One frozen config per run.** A JSON file pins the shape, learning rate, schedule, seed, token budget, and the SHA-256 of the tokenizer and dataset. The launcher refuses to start if any of them drift.
2. **Data directories are write-once.** Packing refuses to overwrite an existing dataset; a new mixture gets a new directory.
3. **A run owns its checkpoint directory.** A lock file (an `flock`) stops a second launch from writing into a live run, and a fresh launch refuses to overwrite an existing checkpoint.

A layout that follows them:

```
project/
  code/                 model, training loop, data pipeline, configs (*.json)
  data/<dataset>/       train.bin, val.bin, manifest.json   (write-once)
  checkpoints/<run>/    ckpt.pt, run.lock, train.log, config.json
  logs/                 benchmarks, evaluations, pipeline logs
bulk/                   raw corpora, pipeline intermediates, milestone checkpoints
```

Keep the code under version control, and record the commit hash in each run's config.

> **Reference machine.** Code lives in `~/llm-work/story-first` (`model.py`, `train.py`, `prepare.py`, `sample.py`), run configs in `story-first/scale/`, token streams in `~/llm-work/data/<dataset>/`, checkpoints in `~/llm-work/checkpoints/<run>/`, and raw corpora on the HDD. `scale/fiction-mixB-337m.json` is a frozen config of the kind rule 1 describes.

### 2.5 Run long jobs outside your terminal

A multi-day job must survive your SSH session closing. Use `tmux`, or `setsid nohup ... &` with output appended to the run's log. Record the PID. Run Python with `-u` so the log flushes line by line. Chapter 9.2 adds a watcher that restarts a dead run.

### Exercises

1. Build the environment from scratch on a second machine using only your saved lock file, and run the check script.
2. Write a launcher that refuses to start when the tokenizer's SHA-256 differs from the config's. Test it by changing one byte of the tokenizer file.
