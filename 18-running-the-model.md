## Chapter 18 — Running the trained model

A trained checkpoint becomes useful when it can be sampled from quickly, evaluated with standard tools and run by other people. That takes four pieces: a KV cache, a sampler, an export to a standard format, and usually quantization. All four are small. This chapter builds them for the reference model and shows how to hand the model to the standard tools (Hugging Face `transformers`, `lm-evaluation-harness`, vLLM, llama.cpp and MLX).

### 18.1 The KV cache

Generation produces one token at a time. Without a cache, each new token recomputes attention over the whole prefix, so generating n tokens with a fixed prompt takes n prefix evaluations. Summed dense attention work grows as O(n³) without caching and O(n²) with caching. With a cache, each layer stores the keys and values it has computed, and each step feeds only the newest token:

1. **Prefill**: run the prompt through the model once, filling the cache. This is compute-bound, like training.
2. **Decode**: for each new token, run one position, append its keys and values to the cache, and attend over everything cached. This is memory-bound: every step reads all the weights and the whole cache.

The reference implementation's `Block` takes an optional `cache` dictionary, and `GPT.generate` drives it; positions are offset in the RoPE tables so the new token is rotated by its true position. Its self-test checks that greedy generation with the cache equals generation by full recomputation.

The cache's size per token is

```latex
\text{bytes per token} = 2 \times L \times n_{kv} \times h_d \times \text{bytes per value}
```

For a 24-layer model with 16 KV heads of 64 in bf16 that is 96 KB per token, or about 100 MB for a 1,024-token sequence. Grouped-query attention divides it by n_h / n_kv, and Chapter 16.2 covers designs that shrink it further. At long contexts and large batches, the cache, not the weights, is what fills memory.

### 18.2 How fast decoding can go

At batch size 1, each decode step reads every weight once, so an upper bound on speed is

```latex
\text{tokens/s} \lesssim \frac{\text{memory bandwidth}}{\text{bytes of weights} + \text{bytes of KV cache read}}
```

| Hardware | Bandwidth | 337M in bf16 (0.67 GB) | 7B in bf16 (14 GB) | 7B in 4-bit (\~4 GB) |
| --- | --- | --- | --- | --- |
| RTX 3090 | 936 GB/s | \~1,400 tokens/s | Does not fit | \~230 tokens/s |
| Mac Studio M5 Ultra | \~1.2 TB/s | \~1,800 tokens/s | \~85 tokens/s | \~300 tokens/s |
| H100 SXM | 3.35 TB/s | \~5,000 tokens/s | \~240 tokens/s | \~840 tokens/s |

These are ceilings. Small models fall far short of them in eager PyTorch, because each step launches hundreds of tiny kernels; `torch.compile` with CUDA graphs, or a serving engine, closes most of the gap. Batching many sequences reads the weights once for all of them, which is why serving throughput is far higher than single-stream speed.

### 18.3 Sampling

```python
def sample(logits, temperature=0.8, top_p=0.95):
    if temperature == 0:
        return logits.argmax(-1, keepdim=True)               # greedy
    probs = (logits / temperature).softmax(-1)
    sp, si = probs.sort(-1, descending=True)
    keep = sp.cumsum(-1) - sp < top_p                       # nucleus; always keeps the top token
    sp = sp * keep
    return si.gather(-1, torch.multinomial(sp / sp.sum(-1, keepdim=True), 1))
```

- **Greedy** (temperature 0) for evaluations and tests; it loops on small models.
- **Temperature** 0.6–1.0 with **top-p** 0.9–0.95 for open-ended text.
- **Min-p** (keep tokens with probability at least p × the top token's, p ≈ 0.05–0.1) holds up better than top-p at high temperature.
- **Repetition penalties** hide a model's tendency to loop rather than fixing it; use them for demos, not for judging a model.

Stop on the end-of-document token (or the chat format's end-of-turn token, Chapter 11.3).

### 18.4 Exporting to a standard format

The reference model (RMSNorm, RoPE with half-split rotation, SwiGLU, QK-norm, grouped-query attention, tied embeddings, no biases) has the same layout as Qwen3. So a checkpoint converts to Hugging Face's `Qwen3ForCausalLM` by renaming tensors and splitting two fused ones. `code/export_hf.py` (Appendix F) does it:

| Reference model | Hugging Face (Qwen3) |
| --- | --- |
| `emb.weight` | `model.embed_tokens.weight` (and tied `lm_head.weight`) |
| `blocks.i.n1`, `blocks.i.n2` | `model.layers.i.input_layernorm`, `post_attention_layernorm` |
| `blocks.i.q`, `blocks.i.proj` | `self_attn.q_proj`, `self_attn.o_proj` |
| `blocks.i.kv_proj` (K rows, then V rows) | `self_attn.k_proj`, `self_attn.v_proj` |
| `blocks.i.qn`, `blocks.i.kn` | `self_attn.q_norm`, `self_attn.k_norm` |
| `blocks.i.gate_up` (gate rows, then up rows) | `mlp.gate_proj`, `mlp.up_proj` |
| `blocks.i.down` | `mlp.down_proj` |
| `norm.weight` | `model.norm.weight` |

Set `rms_norm_eps` to the explicit reference value (float32 epsilon, 1.19 × 10⁻⁷), `rope_theta` to your rotary base, and `head_dim` explicitly. Compare FP32 logits first, then evaluate rounding separately for the serving dtype. Always run that comparison after an export: a wrong split of a fused tensor gives a model that loads cleanly and produces nonsense.

Once in Hugging Face format, the model works with:

- **`lm-evaluation-harness`** for benchmarks (Chapter 10.3);
- **vLLM** or SGLang for high-throughput serving, with paged KV-cache memory and continuous batching (Kwon et al., 2023);
- **llama.cpp**, via its `convert_hf_to_gguf.py`, for CPU and Apple-silicon inference and its GGUF quantizations;
- **MLX**, via `mlx_lm.convert`, on a Mac (Chapter 12).

An architecture without a standard equivalent (MoE variants, looped or hybrid models from Chapter 16) needs a custom model class registered with `transformers` (`trust_remote_code`), or its own inference code.

### 18.5 Quantization

Decoding speed and memory are set by the bytes of the weights, so storing them in fewer bits helps directly. Weight-only quantization keeps activations in bf16 and stores each weight row as small integers times a scale:

```python
@torch.no_grad()
def quantize_weights(model, bits=8):
    """Weight-only, symmetric, per output row: w ~ scale * round(w / scale)."""
    qmax = 2 ** (bits - 1) - 1
    for mod in model.modules():
        if isinstance(mod, torch.nn.Linear) and mod.weight is not model.emb.weight:
            w = mod.weight
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / qmax
            w.copy_((w / scale).round().clamp(-qmax, qmax) * scale)
```

This simulates the precision loss (real kernels store the integers and dequantize on the fly). On a small trained test model it raised validation loss by 0.0003 nats at 8 bits, 0.008 at 4 bits and 0.040 at 3 bits. The pattern is general: 8-bit is nearly free; 4-bit with per-row scales costs a little, and less with small groups of 32–128 weights per scale; below 4 bits quality falls quickly. Methods that choose the rounding with calibration data, GPTQ (Frantar et al., 2022) and AWQ (Lin et al., 2023), and llama.cpp's k-quants recover much of the 4-bit loss.

Always measure a quantized model the way you measured the original: validation loss in bits per byte and the same benchmarks. Small models lose relatively more from quantization than large ones.

### 18.6 Measuring inference

Report four numbers for any inference setup: **time to first token** (prefill latency), **decode tokens/s** for one stream, **throughput** in tokens/s at a realistic batch, and **peak memory**, each at a stated prompt and output length. Measure after a warm-up, and with the same sampler settings each time.

### Exercises

1. Time generation of 512 tokens with and without the KV cache for a 100M model, and plot time per token against position for both.
2. Export a checkpoint with `export_hf.py`, compare logits with the original, and run one `lm-evaluation-harness` task on the export.
3. Quantize a model to 8, 4 and 3 bits with per-row scales and then with groups of 64, and plot validation loss against bits per weight.
4. Measure decode tokens/s for your model at batch 1 and compare it with the bandwidth ceiling in 18.2.

**Advanced lab** · [27 · Evaluation, serving and release](27-release.md)
