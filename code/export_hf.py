"""export_hf.py: convert a ref_gpt.py checkpoint to Hugging Face format (Chapter 18.4).

    python export_hf.py ckpt.pt tokenizer.json out_dir

The reference model (RMSNorm, RoPE with half-split rotation, SwiGLU, QK-norm, GQA,
tied embeddings, no biases) has the same layout as Qwen3, so it loads as
Qwen3ForCausalLM. Verify each target runtime before deployment.
"""
import sys
import torch


def hf_config(cfg):
    from transformers import Qwen3Config
    hd = cfg["width"] // cfg["heads"]
    hidden = 256 * ((8 * cfg["width"] // 3 + 255) // 256)
    return Qwen3Config(
        vocab_size=cfg["vocab"], hidden_size=cfg["width"], intermediate_size=hidden,
        num_hidden_layers=cfg["layers"], num_attention_heads=cfg["heads"],
        num_key_value_heads=cfg["kv_heads"], head_dim=hd,
        max_position_embeddings=cfg["context"], rope_theta=cfg["rope_base"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_base"]},
        rms_norm_eps=torch.finfo(torch.float32).eps,   # nn.RMSNorm's default eps
        tie_word_embeddings=True, attention_bias=False, hidden_act="silu",
        bos_token_id=None, eos_token_id=0, pad_token_id=1)


def convert_state_dict(sd, cfg):
    """Map ref_gpt parameter names and shapes to Qwen3's."""
    hd = cfg["width"] // cfg["heads"]
    kvd = cfg["kv_heads"] * hd
    out = {"model.embed_tokens.weight": sd["emb.weight"],
           "model.norm.weight": sd["norm.weight"],
           "lm_head.weight": sd["emb.weight"]}               # tied
    for i in range(cfg["layers"]):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        k, v = sd[p + "kv_proj.weight"].split(kvd, dim=0)     # rows: K first, then V
        gate, up = sd[p + "gate_up.weight"].chunk(2, dim=0)   # gate first, then up
        out.update({
            q + "input_layernorm.weight": sd[p + "n1.weight"],
            q + "post_attention_layernorm.weight": sd[p + "n2.weight"],
            q + "self_attn.q_proj.weight": sd[p + "q.weight"],
            q + "self_attn.k_proj.weight": k,
            q + "self_attn.v_proj.weight": v,
            q + "self_attn.o_proj.weight": sd[p + "proj.weight"],
            q + "self_attn.q_norm.weight": sd[p + "qn.weight"],
            q + "self_attn.k_norm.weight": sd[p + "kn.weight"],
            q + "mlp.gate_proj.weight": gate,
            q + "mlp.up_proj.weight": up,
            q + "mlp.down_proj.weight": sd[p + "down.weight"],
        })
    return {k: v.contiguous() for k, v in out.items()}


def export(ckpt_path, tokenizer_path, out_dir, dtype=torch.bfloat16):
    from transformers import Qwen3ForCausalLM, PreTrainedTokenizerFast
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    from corpus import verify_tokenizer
    verify_tokenizer(tokenizer_path, cfg["vocab"], ck["identity"]["tokenizer_sha256"])
    model = Qwen3ForCausalLM(hf_config(cfg))
    missing, unexpected = model.load_state_dict(convert_state_dict(ck["model"], cfg), strict=False)
    missing = [m for m in missing if m != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    model.to(dtype).save_pretrained(out_dir)
    if tokenizer_path:
        tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path,
                                      eos_token="<|endofdocument|>", pad_token="<|padding|>")
        if tok.eos_token_id != 0 or tok.pad_token_id != 1 or len(tok) != cfg["vocab"]:
            raise ValueError("HF tokenizer mismatch")
        tok.save_pretrained(out_dir)
    return model


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: export_hf.py ckpt.pt tokenizer.json out_dir")
    export(*sys.argv[1:])
