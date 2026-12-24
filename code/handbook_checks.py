"""Regression tests for reference composition, study controls, clean and resume."""
import tempfile
from pathlib import Path

import torch
from architectures import Tiny
from handbook import AGENT, compat, verify, read
from studies import audit_data, dump, execute, prepare, summarize, validate


def rejects(f, *args):
    try:
        f(*args)
    except (ValueError, FileExistsError):
        return
    raise AssertionError("invalid case accepted")


def checks(tmp):
    torch.manual_seed(3)
    model=Tiny(384,["delta","gqa"],channel="experts",norm="rms",loops=2,valid_vocab=320)
    ids=torch.randint(8,320,(2,9))
    y=model(ids)
    assert len(model.routing)==4
    assert not y.softmax(-1)[:,:,320:].any()
    (-y.log_softmax(-1)[:,:,10].mean()).backward()
    assert model.head.weight.grad[:320].norm()>0 and not model.head.weight.grad[320:].any()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert torch.allclose(model(ids[:,:4]),y[:,:4],atol=1e-5)
    rejects(Tiny,384,"typo")
    assert compat("rope","latent")["status"]=="unsupported"
    assert compat("new","design")["status"]=="unknown"
    for file in (AGENT/"recipes").glob("*.json"):
        plan,_=prepare(file)
        folder=AGENT/"research"/file.stem
        verify(folder)
        assert plan["spec"]==read(folder/"plan.json")["spec"]
    spec=read(AGENT/"recipes"/"architecture.json")
    rejects(validate,dict(spec,max_updates=1))
    rejects(validate,dict(spec,seeds=[11,11]))
    rejects(validate,dict(spec,capacity=280))
    spec.update(steps=1,capacity=264)
    for arm in spec["arms"]:
        arm.update(vocab=264)
    recipe=tmp/"short.json"
    recipe.write_text(dump(spec))
    data=tmp/"data.jsonl"
    raw=[dict(id=str(i),split="train" if i<20 else "val",source="example",text=f"story number {i}") for i in range(22)]
    raw.extend([dict(raw[0],id="copy"),dict(raw[20],id="leak",split="train")])
    data.write_text("".join(dump(r)+"\n" for r in raw))
    rejects(prepare,recipe,data)
    assert audit_data(data,tmp/"clean")["exclusions"]==2
    data=tmp/"clean"/"clean.jsonl"
    root=tmp/"run"
    def interrupt(e,p):
        if e["stage"]=="measured":
            raise InterruptedError
    try:
        execute(recipe,root,data,on_event=interrupt)
    except InterruptedError:
        assert verify(root,False)["verified"]==1
    else:
        raise AssertionError("interruption missing")
    def ignore(*_):
        pass
    trial=root/"dense.11.json"
    first=trial.read_bytes()
    execute(recipe,root,data,True,ignore)
    assert verify(root)["verified"]==4 and first==trial.read_bytes()
    rejects(execute,recipe,root,data)
    recipe.write_text(dump(dict(spec,steps=2)))
    rejects(execute,recipe,root,data,True)
    trial.write_text(dump(dict(read(trial),bpb=0)))
    rejects(verify,root)
    # Aggregate wins can fail when a protected group loses.
    for loss,bad in [(0.7,True),(0.1,False)]:
        rows=[dict(seed=seed,arm=a["name"],bpb=1-i*.1,by_group={"g":loss*i})
              for seed in spec["seeds"] for i,a in enumerate(spec["arms"])]
        decision=summarize(dict(spec,max_regression=.2),rows)
        assert decision["selected"]==("dense" if bad else "grouped")
        rejects(summarize,spec,rows[:-1])


if __name__=="__main__":
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as d:
        checks(Path(d))
    print("Study identities, budget, composition, gradient masks, audit, interruption, resume and decision tests passed.")
