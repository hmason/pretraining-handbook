"""Compare optimizers on identical batches. Track actual changes, including decay."""
import json
import torch
from torch.nn import functional as F
from architectures import Tiny
from corpus import fit, ordinary, fixture
from experiment import score


def compare(name, rate, seed=11):
    torch.manual_seed(seed)
    docs = [fixture(i) for i in range(256)]
    tok = fit(docs)
    ids = torch.tensor([i for s in docs for i in ordinary(tok,s)+[0]])
    model = Tiny(320,"dense")
    matrices = [p for p in model.layers.parameters() if p.ndim==2]
    rest = [p for p in model.parameters() if all(p is not q for q in matrices)]
    cls = torch.optim.Muon if name=="muon" else torch.optim.AdamW
    opts = [cls(matrices,lr=rate,weight_decay=.01),
            torch.optim.AdamW(rest,lr=.003,weight_decay=0)]
    ratios = []
    for step in range(30):
        before = [p.detach().clone() for p in matrices]
        window = ids[128*step:128*(step+1)+1]
        logits = model(window[:-1].reshape(4,32))
        loss = F.cross_entropy(logits.flatten(0,1),window[1:])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        for opt in opts:
            opt.step()
            opt.zero_grad()
        with torch.no_grad():
            ratios.append([float((p-b).norm()/b.norm().clamp_min(1e-8))
                           for p,b in zip(matrices,before)])
    bpb,_ = score(model,tok,[fixture(i) for i in range(500,540)])
    return dict(name=name,rate=rate,seed=seed,bpb=bpb,first=ratios[0],last=ratios[-1])


if __name__=="__main__":
    torch.set_num_threads(1)
    for name,base in [("adamw",.003),("muon",.02)]:
        for scale in (.5,1,2,4,8,16,32):
            for seed in (11,22):
                print(json.dumps(compare(name,base*scale,seed)))
