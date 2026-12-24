"""Run with torchrun --standalone --nproc-per-node=2 code/distributed.py DIR [--interrupt]."""
import os
import sys
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def main(root, interrupt):
    root.mkdir(exist_ok=True, parents=True)
    dist.init_process_group("gloo")
    r, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(7)
    model = DDP(torch.nn.Linear(2,1))
    opt = torch.optim.AdamW(model.parameters())
    golden = torch.nn.Linear(2,1)
    golden.load_state_dict(model.module.state_dict())
    check = torch.optim.AdamW(golden.parameters())
    path = root/"committed.pt"
    start = 0
    if path.exists():
        saved = torch.load(path, weights_only=True)
        start = saved["cursor"]//8
        model.module.load_state_dict(saved["weights"])
        opt.load_state_dict(saved["optimizer"])
    for step in range(4):
        ids = torch.arange(8*step, 8*step+8)
        x = torch.stack([ids.float()/32, torch.ones(8)],1)
        valid = ids % 3 != 0
        check.zero_grad()
        golden(x)[valid].square().mean().backward()
        check.step()
        if step < start:
            continue
        local = valid[r::world]
        n = local.sum()
        dist.all_reduce(n)
        opt.zero_grad()
        loss = model(x[r::world])[local].square().sum()*world/n
        loss.backward()
        opt.step()
        for a,b in zip(model.parameters(), golden.parameters()):
            torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
        if r == 0:
            tmp = root/"pending.pt"
            torch.save(dict(cursor=8*(step+1), weights=model.module.state_dict(),
                            optimizer=opt.state_dict()), tmp)
            if interrupt and step==1:
                os._exit(23)  # intentional fault in this disposable toy job only
            os.replace(tmp,path)
            print("committed",step+1, "ranks",world, flush=True)
        dist.barrier()
    dist.destroy_process_group()


if __name__=="__main__":
    main(Path(sys.argv[1]), "--interrupt" in sys.argv)
