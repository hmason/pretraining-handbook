## Chapter 11 — After pre-training

A base model learns to continue text. Measure how annealing, continued training, supervised examples, preferences and reinforcement learning change its capabilities. Include the cost of generating and checking training data. Chapter 26 develops the full experiment.

### 11.1 Annealing (mid-training)

In the final 5–20% of the token budget, while the learning rate decays, shift the mixture toward your highest-quality data: curated text, math and code, instruction-like data, and the target domain or style. Late tokens shape the final model the most, so this is cheap leverage. WSD schedules (Chapter 7.3) make it natural: branch from a stable-phase checkpoint and decay on the curated mix. Keep a share (often half) of the general mix in the anneal so the model does not narrow, and check per-source validation loss to see what moved (Chapter 10.2).

### 11.2 Context extension

Pre-train at a short context (1–4K) and extend at the end. With RoPE:

1. Raise the rotary base, for example from 10,000 to 500,000, or use a scaling method that adjusts frequencies unevenly (YaRN, or Llama 3's frequency-dependent scaling).
2. Train for a few hundred million to a few billion tokens at the new length, on genuinely long documents mixed with ordinary data, with document masking (Chapter 4.5).
3. Extend in steps (4K → 16K → 64K) rather than all at once at large ratios.
4. Evaluate with loss by position and retrieval tests (Chapter 10.7), not only average loss.

Models with learned absolute positions cannot be extended this way, which is one reason to use RoPE from the start.

> **Reference machine.** The worked-example models use learned absolute positions with 1,024 slots, so the next run should switch to RoPE; book-length fiction benefits from long context.

### 11.3 A chat format

Before any instruction tuning, fix the format: special tokens that mark roles and turns, and a template that renders a conversation into a token sequence.

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
Paris.<|im_end|>
```

Insert trusted role delimiters as IDs. Encode each payload separately with `ordinary` from Chapter 4. Test messages containing literal role markers. Keep the template in one place, as a function or a Jinja template saved beside the tokenizer, and use it identically in training and inference; a mismatch of one newline measurably hurts. Add tool-call and tool-result roles now if you will need them later.

### 11.4 Supervised fine-tuning (SFT)

Train on prompt–response conversations, computing loss only on the assistant's tokens. A mask marks which target tokens count:

```python
def sft_loss(model, ids, mask):                # mask: 1 on response tokens, 0 elsewhere
    logits, _ = model(ids[:, :-1])
    tgt = ids[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    if not (tgt != -100).any():
        raise ValueError("empty response")
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                           ignore_index=-100)
```

Typical settings: a few thousand to a few hundred thousand high-quality examples, LR about 10% of the pre-training peak (or 1–2 × 10⁻⁵ for full fine-tuning of 1B+ models), 1–3 epochs, cosine decay. Quality and diversity beat quantity: a few thousand carefully chosen examples can do most of the work. Pack several short conversations per window with document masking, so short examples don't waste compute.

**Distillation** is SFT on a stronger model's outputs: generate responses (or reasoning traces, Chapter 16.10) with a teacher, filter them, and fine-tune on them. When teacher and student share a tokenizer, matching the teacher's full next-token distribution (a KL loss on logits) gives a denser signal than its sampled text. Check the teacher's licence before training on its outputs.

> **Reference machine.** `train.py` already supports response masking: a `train.mask` / `val.mask` file beside each `.bin` marks which target tokens count.

### 11.5 Parameter-efficient fine-tuning

**LoRA** (Hu et al., 2021) freezes the model and trains a low-rank update B·A beside chosen weight matrices: rank 8–64, on the attention and MLP projections, with a learning rate around 10× that of full fine-tuning. It trains 0.1–1% of the parameters, needs far less optimizer memory, and the result is a small file that can be merged into the weights or swapped at load time. **QLoRA** (Dettmers et al., 2023) holds the frozen base model in 4-bit precision, which lets a 7B model be fine-tuned on a single 24 GB GPU. For models you pre-trained yourself at a few hundred million parameters, full fine-tuning is affordable and usually better; LoRA matters for larger models and for keeping many task variants.

### 11.6 Preference tuning

Give the model pairs of responses to the same prompt, one preferred, and push it toward the preferred one. **DPO** (Rafailov et al., 2023) is the simplest method: no reward model and no sampling during training. It needs a frozen copy of the SFT model as a reference:

```python
def response_logprob(model, ids, mask):        # summed log-prob of the response tokens
    logits, _ = model(ids[:, :-1])
    lp = logits.log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return (lp * mask[:, 1:]).sum(-1)

def dpo_loss(policy, ref, chosen, rejected, m_c, m_r, beta=0.1):
    pc, pr = response_logprob(policy, chosen, m_c), response_logprob(policy, rejected, m_r)
    with torch.no_grad():
        rc, rr = response_logprob(ref, chosen, m_c), response_logprob(ref, rejected, m_r)
    margin = beta * ((pc - rc) - (pr - rr))
    return -F.logsigmoid(margin).mean(), margin.detach()
```

The loss starts at ln 2 = 0.693, because the policy equals the reference. Watch the margin and the chosen responses' log-probability: a common failure is both chosen and rejected probabilities falling together, which an SFT term on the chosen responses, or a lower learning rate (5 × 10⁻⁷ to 5 × 10⁻⁶ for large models), helps. RLHF with a learned reward model and PPO or GRPO is more powerful, and much more involved. For reasoning models, trained with RL against automatically checked answers, see Chapter 16.10.

> **Reference machine.** For a creative-writing model, pairs judged blind for quality, as in `hidden-door-b/blind_compare.py`, are exactly the right raw material. DPO at 337M fits easily on the 3090.

### 11.7 Release hygiene

If a model leaves your machine, ship with it the tokenizer and chat template, a model card (data sources, token count, intended use, known gaps and risks) and evaluation results, including contamination checks (Chapter 10.5). Check that the licences of the training data, and of any model whose outputs you trained on, allow the release. Export in a standard format so others can run it (Chapter 18.4).

### Exercises

1. Anneal a model on a curated 10% of its data during the final decay, and compare per-source validation loss with the plain run.
2. Fine-tune a base model on 2,000 instruction examples with and without response masking, and compare samples.
3. Run DPO on 1,000 preference pairs and plot the margin and the chosen responses' log-probability over training.

**Advanced lab** · [26 · From a base model to a verifiable assistant](26-post-training.md)
