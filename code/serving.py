"""CPU mechanics benchmark. Replay lengths on the same token stream for every trial."""
from time import perf_counter_ns
import json
import torch
import numpy as np
from ref_gpt import GPT, Config


@torch.inference_mode()
def request(model, ids, steps, cache):
    state = [{} for _ in model.blocks] if cache else None
    start = last = perf_counter_ns()
    timings = []
    generated = []
    for i in range(steps):
        if cache and i:
            logits,_ = model(ids[:,-1:],caches=state,pos=ids.size(1)-1)
        else:
            logits,_ = model(ids,caches=state)
        token = logits[:,-1].argmax(-1,keepdim=True)
        generated.append(token)
        ids = torch.cat((ids,token),1)
        now = perf_counter_ns()
        timings.append((now-last)/1e6)
        last = now
    live = sum(t.numel()*t.element_size() for layer in state or [] for t in layer.values())
    return torch.cat(generated,1),timings,live,(last-start)/1e9


def measure():
    torch.manual_seed(5)
    torch.set_num_threads(1)
    for kv in (4,1):
        m = GPT(Config(vocab=320,width=64,heads=4,kv_heads=kv,layers=2,context=256)).eval()
        for length in (16,128):
            for batch in (1,4):
                prompt = torch.randint(8,320,(batch,length))
                original = None
                for cache in (False,True):
                    request(m,prompt,8,cache)
                    traces = [request(m,prompt,16,cache) for _ in range(10)]
                    out,ts,memory,_ = traces[0]
                    if original is None:
                        original = out
                    else:
                        assert torch.equal(out,original)
                        assert memory==2*2*kv*16*4*batch*(length+15)
                    times = np.array([r[1] for r in traces])
                    yield dict(batch=batch,prompt=length,kv_heads=kv,cache=cache,
                               ttft_ms=float(np.median(times[:,0])),
                               intertoken_p95_ms=float(np.percentile(times[:,1:],95)),
                               tokens_per_second=batch*16*len(traces)/sum(r[3] for r in traces),
                               live_cache_bytes=memory)


if __name__=="__main__":
    for row in measure():
        print(json.dumps(row))
