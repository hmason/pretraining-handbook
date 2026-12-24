"""Minimal alternative objectives, conditioning and verifiable rewards."""
import torch
from torch import nn
from torch.nn import functional as F


class Conditional(nn.Module):
    """Optional visual tokens are flattened patches, each of length patch."""
    def __init__(self, vocab=64, d=16, patch=12):
        super().__init__()
        self.emb = nn.Embedding(vocab,d)
        self.pos = nn.Embedding(128,d)
        self.image = nn.Linear(patch,d)
        self.net = nn.Transformer(d,4,1,1,2*d,dropout=0.,batch_first=True)
        self.read = nn.Linear(d,vocab)

    def positions(self, x):
        return x + self.pos(torch.arange(x.shape[1],device=x.device))

    def forward(self, source, prefix, patches=None):
        src = self.emb(source)
        if patches is not None:
            src = torch.cat([self.image(patches),src],dim=1)
        tgt = self.positions(self.emb(prefix))
        mask = nn.Transformer.generate_square_subsequent_mask(tgt.size(1), device=tgt.device)
        return self.read(self.net(self.positions(src),tgt,tgt_mask=mask))


def retrieve(query, records, k=1):
    """Deterministic lexical baseline. Each record is (id, text)."""
    terms = set(query.casefold().split())
    return sorted(records, key=lambda item: (-len(terms & set(item[1].casefold().split())),
                                              item[0]))[:k]


def mtp(hidden, ids, heads):
    # hidden[:,i] may depend only on ids[:,:i+1]
    return torch.stack([F.cross_entropy(head(hidden[:,:-j]).flatten(0,1),
                                        ids[:,j:].flatten())
                        for j,head in enumerate(heads,1)])


def denoise(encoder, embedding, head, ids, positions, mask_id):
    """One masked-denoising step. Supply a bidirectional encoder and position embeddings."""
    t = torch.rand((len(ids),1), device=ids.device).clamp_min(.01)
    masked = torch.rand(ids.shape,device=ids.device)<t
    h = encoder(embedding(ids.masked_fill(masked,mask_id))+positions)
    losses = F.cross_entropy(head(h).transpose(1,2),ids,reduction="none")
    return (losses*masked/t).mean()


def relative_loss(new, old, rewards, mask, clip=.2):
    """Single prompt. Average over valid tokens, ignoring incomplete answers."""
    valid = mask.any(-1)
    if valid.sum()<2:
        raise ValueError("need two scored answers")
    r = rewards.detach()[valid].float()
    adv = (r-r.mean())/(r.std(unbiased=False)+1e-6)
    ratio = (new[valid]-old[valid].detach()).masked_fill(~mask[valid],0.).exp()
    obj = torch.minimum(ratio*adv[:,None],ratio.clamp(1-clip,1+clip)*adv[:,None])
    return -obj[mask[valid]].mean()


def capstone():
    # One-token addition modulo 5, shared policy. Sample from the current policy.
    torch.manual_seed(8)
    x = torch.cartesian_prod(torch.arange(5),torch.arange(5))
    answers = x.sum(1)%5
    policy = nn.Sequential(nn.Linear(10,32),nn.Tanh(),nn.Linear(32,5))
    features = F.one_hot(x,5).float().flatten(1)
    opt = torch.optim.AdamW(policy.parameters(),lr=.03)
    for step in range(81):
        dist = torch.distributions.Categorical(logits=policy(features))
        if step in (0,20,80):
            print(step, "training greedy correct", (dist.mode==answers).sum().item(),"/25")
        if step == 80:
            break
        samples = dist.sample((8,))
        logp = dist.log_prob(samples).T
        rewards = samples.T.eq(answers[:,None])
        loss = torch.stack([relative_loss(lp[:,None],lp.detach()[:,None],r,
                            torch.ones_like(lp[:,None],dtype=torch.bool))
                            for lp,r in zip(logp,rewards)]).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


if __name__=="__main__":
    torch.manual_seed(1)
    m = Conditional()
    src,tgt = torch.randint(64,(2,2,8))
    patches = torch.randn(2,4,12)
    logits = m(src,tgt[:,:-1],patches)
    F.cross_entropy(logits.flatten(0,1),tgt[:,1:].flatten()).backward()
    assert m.image.weight.grad.norm()>0
    torch.testing.assert_close(logits[:,:3], m(src,tgt[:,:3],patches))
    assert retrieve("red",[(0,"blue"),(1,"red car")])[0][0]==1
    heads = nn.ModuleList(nn.Linear(16,64) for _ in range(2))
    mtp(m.emb(src),src,heads).sum().backward()
    denoise(m.net.encoder,m.emb,m.read,src,m.pos(torch.arange(8)),63).backward()
    a,b = [torch.randn(4,5,requires_grad=True) for _ in range(2)]
    mask = torch.ones_like(a,dtype=torch.bool)
    mask[-1]=False
    relative_loss(a,b,torch.ones(4),mask).backward()
    assert a.grad.norm()==0 and b.grad is None
    for bad in (mask & False, mask & (torch.arange(4)[:,None]==0)):
        try:
            relative_loss(a,b,torch.ones(4),bad)
        except ValueError:
            continue
        raise AssertionError("invalid group accepted")
    capstone()
