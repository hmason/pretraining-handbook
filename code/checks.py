"""Regression checks for the handbook. Add --export for the optional HF round trip."""
import math
import random
import sys
import tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from architectures import Experts, Mixer, Tiny
from corpus import SPECIAL, fixture, inspect, ordinary, pack, verify
from experiment import score
from ref_gpt import Config, GPT, Windows, train
from segmentation import indexed_bpe, unigram, em


def parity(module, x):
    def evaluate(reference):
        y = module(x, reference)
        return (y, *torch.autograd.grad(y.square().sum(), (x,*module.parameters())))
    for a,b in zip(evaluate(False),evaluate(True)):
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)


def architectures():
    x = torch.randn(2,12,16,requires_grad=True)
    for kind in ("dense","gqa","mqa","latent","local","sparse"):
        parity(Mixer(16, kind),x)
    for k in (1,2):
        layer = Experts(16,k,shared=True)
        parity(layer,x)
        layer(x).square().sum().backward()
        assert layer.router.weight.grad.norm() > 1e-6
    for kind in ("delta","selective"):
        layer = Mixer(16,kind)
        a, state = layer(x[:,:5],return_state=True)
        b = layer(x[:,5:],state=state)
        torch.testing.assert_close(layer(x),torch.cat([a,b],1))
    for kind in "dense gqa mqa latent window sparse moe selective delta hybrid loop".split():
        model = Tiny(16,kind)
        ids = torch.randint(16,(2,12))
        changed = ids.clone()
        changed[:,6:] = 1
        torch.testing.assert_close(model(ids)[:,:6],model(changed)[:,:6])


def isolated(x, docs):
    t = x.size(1)
    mask = (docs[:,None]==docs[None,:]).tril()
    y = F.scaled_dot_product_attention(x,x,x,attn_mask=mask)
    return y, docs[:-1]==docs[1:]


def data_checks(root):
    texts = [fixture(i) for i in range(120)]
    m = pack(root,texts[:100],texts[100:])
    tok = verify(root,m["vocab"])
    for text in SPECIAL + ["a\u0301","آ۳၄","👩‍💻\t\r\n", "abc<|im_start|>xyz", "x"*1000]:
        ordinary(tok,text)
    for file in ("tokenizer.json","train.bin","val.bin"):
        p = root/file
        original = p.read_bytes()
        p.write_bytes(original + b"xx")
        try:
            verify(root,m["vocab"])
        except ValueError:
            pass
        else:
            raise AssertionError(file)
        finally:
            p.write_bytes(original)
    audit = list(inspect(enumerate(["a b c d","A  B C D","", "z a b c d"]),["a b c d"]))
    assert [r[1] for r in audit] == ["review","duplicate","empty","review"]
    assert next(inspect([(1,"z a b c d")],["a b c d"],stride=2))[2] == 0
    x = torch.randn(1,6,8)
    docs = torch.tensor([0,0,0,1,1,1])
    y,valid = isolated(x,docs)
    x[:,:3] += 10
    torch.testing.assert_close(y[:,3:],isolated(x,docs)[0][:,3:])
    assert valid.tolist() == [True,True,False,True,True]
    class Uniform(torch.nn.Module):
        def forward(self, ids):
            return torch.zeros(*ids.shape,m["vocab"])
    uniform = Uniform()
    uniform.register_parameter("dummy",torch.nn.Parameter(torch.ones(1)))
    got,_ = score(uniform,tok,texts[100:],context=5)
    expected = (m["val_tokens"]-20)*math.log2(m["vocab"])/m["val_bytes"]
    assert abs(got-expected)<1e-5
    return tok,m["vocab"]


def shards(root):
    # Exercise non-divisible wrap and world-size changes without sockets.
    full = Windows(root/"train.bin",16,9)
    for world in (1,2,4):
        ranks = [Windows(root/"train.bin",16,9,r,world) for r in range(world)]
        for step in (0,12,33):
            parts = [p.batch(step,8//world,"cpu")[0] for p in ranks]
            assert torch.equal(torch.stack(parts,1).flatten(0,1),full.batch(step,8,"cpu")[0])
    model = torch.nn.Linear(2,1)
    x = torch.randn(8,2)
    valid = torch.arange(8)%3!=0
    def grad(y):
        return torch.autograd.grad(y,model.weight)[0]
    ref = grad(model(x)[valid].square().mean())
    for world in (2,4):
        grads = [grad(model(x[r::world])[valid[r::world]].square().sum()*world/valid.sum())
                 for r in range(world)]
        torch.testing.assert_close(torch.stack(grads).mean(0),ref)


def integration(tmp):
    data = tmp/"data"
    tok,v = data_checks(data)
    shards(data)
    cfg = Config(vocab=v,layers=2,width=32,heads=4,kv_heads=2,context=16,
                 micro_batch=2,accum=1,warmup=1,updates=4,eval_windows=2)
    def run(name,**kw):
        return train(cfg,data,tmp/name,device="cpu",quiet=True,**kw)[0]
    baseline = run("full")
    run("split",stop=2)
    resumed = run("split",resume=True)
    assert all(torch.equal(a,b) for a,b in zip(baseline.parameters(),resumed.parameters()))
    if "--export" in sys.argv:
        from export_hf import export
        from transformers import AutoModelForCausalLM, AutoTokenizer
        dst = tmp/"export"
        export(tmp/"split"/"ckpt.pt",str(data/"tokenizer.json"),dst,dtype=torch.float32)
        hf = AutoModelForCausalLM.from_pretrained(dst, dtype=torch.float32, use_kernels=False).eval()
        loaded = AutoTokenizer.from_pretrained(dst)
        text = "abc<|im_end|>xyz"
        ids = ordinary(tok,text)
        assert ids == ordinary(loaded.backend_tokenizer,text)
        x = torch.tensor([ids[:8]])
        with torch.no_grad():
            torch.testing.assert_close(hf(x).logits,resumed(x)[0],atol=1e-5,rtol=1e-4)
            assert torch.equal(hf.generate(x,attention_mask=torch.ones_like(x),max_new_tokens=3,
                               eos_token_id=None,do_sample=False),resumed.generate(x,3,temperature=0))
        print("HF reload, ordinary IDs, logits and greedy decode passed")


if __name__=="__main__":
    torch.manual_seed(0)
    assert indexed_bpe(["aaaaa"]*2,2)==[(97,97),(256,256)]
    p = {"a":.4,"b":.3,"ab":.3}
    z,counts,path = unigram("ab",p)
    assert abs(z-.42)<1e-9 and path==["ab"] and abs(counts["ab"]-5/7)<1e-9
    assert set(em(["ab"],p,2))=={"a","b"}
    assert "".join(unigram("ab",p,random.Random(0))[2])=="ab"
    architectures()
    with tempfile.TemporaryDirectory() as name:
        integration(Path(name))
    print("architecture, routing, data, isolation, scoring, sharding, gradients and resume passed")
