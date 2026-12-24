"""Socket-free replay of the distributed example with two virtual ranks then one."""
import tempfile
from pathlib import Path
import torch


def replay(root, world, fail=False):
    torch.manual_seed(7)
    model = torch.nn.Linear(2,1)
    opt = torch.optim.AdamW(model.parameters())
    path = root/"committed.pt"
    start = 0
    if path.exists():
        saved = torch.load(path, weights_only=True)
        start = saved["cursor"]//8
        model.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
    for step in range(start,4):
        ids = torch.arange(8*step,8*step+8)
        x = torch.stack([ids.float()/32,torch.ones(8)],1)
        valid = ids%3!=0
        opt.zero_grad()
        for rank in range(world):
            local = model(x[rank::world])[valid[rank::world]]
            (local.square().sum()/valid.sum()).backward()
        opt.step()
        pending = root/"pending.pt"
        torch.save(dict(cursor=8*(step+1),weights=model.state_dict(),
                        optimizer=opt.state_dict()),pending)
        if fail and step==1:
            pending.write_bytes(b"incomplete")
            return
        pending.replace(path)
    return model.state_dict()


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"baseline").mkdir()
        straight = replay(root/"baseline",1)
        replay(root,2,fail=True)
        assert torch.load(root/"committed.pt",weights_only=True)["cursor"]==8
        torch.testing.assert_close(straight,replay(root,1))
        print("interrupted write, two virtual ranks to one, final weights match")
