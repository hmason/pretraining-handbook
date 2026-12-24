"""Budgeted, single-writer CPU proxy studies. See agent/operations.md."""
import hashlib
import json
import math
import platform
import re
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def fingerprint(obj):
    return hashlib.sha256(dump(obj).encode()).hexdigest()


def publish(path, text):
    tmp = path.with_suffix(".pending")
    tmp.write_text(text)
    tmp.replace(path)


def read_data(path):
    from corpus import fixture
    if path:
        rows = [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
    else:
        rows = [dict(id=str(i), source="code" if i%2 else "prose",
                     split="train" if i<256 else "val", text=fixture(i))
                for i in [*range(256),*range(500,540)]]
    seen = set()
    for r in rows:
        if r.get("split") not in ("train","val") or any(
            not isinstance(r.get(k),str) or not r[k].strip() for k in ("id","source","text")):
            raise ValueError("need id, source, split (train/val), text")
        if r["id"] in seen:
            raise ValueError("duplicate record ID")
        seen.add(r["id"])
    if {r["split"] for r in rows}!={"train","val"}:
        raise ValueError("both splits required")
    return rows


def clean(rows):
    import unicodedata
    def key(s):
        return unicodedata.normalize("NFC",s).strip()
    held = {key(r["text"]) for r in rows if r["split"]=="val"}
    seen, kept, removed = set(), [], []
    for r in rows:
        k = key(r["text"])
        if r["split"]=="train" and (k in held or k in seen):
            removed.append(dict(id=r["id"], reason="validation" if k in held else "duplicate"))
        else:
            kept.append(r)
        seen.add(k)
    return kept, removed


def audit_data(path, out=None):
    rows = read_data(path)
    kept, removed = clean(rows)
    summary = {}
    for r in rows:
        key = (r["split"],r["source"])
        info = summary.setdefault(key,dict(split=key[0],source=key[1],documents=0,bytes=0))
        info["documents"] += 1
        info["bytes"] += len(r["text"].encode())
    if out:
        target = Path(out)
        target.mkdir(parents=True,exist_ok=False)
        for name, records in (("clean",kept),("excluded",removed)):
            publish(target/(name+".jsonl"),"".join(dump(r)+"\n" for r in records))
    return dict(data=fingerprint(rows), sources=list(summary.values()), exclusions=len(removed),
                retained=fingerprint(kept))


def valid_name(name):
    return isinstance(name,str) and re.fullmatch("[A-Za-z0-9_-]+",name)


def validate(p):
    from architectures import layout
    fields = {"question","lesson","prediction","rival","next_test","seeds","steps",
              "capacity","max_updates","min_gain","max_regression","arms"}
    if not isinstance(p,dict):
        raise ValueError("recipe must be a JSON object")
    if set(p)!=fields:
        raise ValueError(f"missing or unknown fields {set(p)^fields}")
    for key in ("question","lesson","prediction","rival","next_test"):
        if not isinstance(p[key],str) or not p[key].strip():
            raise ValueError(key)
    for k in ("min_gain","max_regression"):
        if type(p[k]) not in (float,int) or not math.isfinite(p[k]) or p[k]<0:
            raise ValueError(k)
    for k in ("steps","capacity","max_updates"):
        if type(p[k])!=int or p[k]<=0:
            raise ValueError(k)
    if not isinstance(p["seeds"],list) or len(set(p["seeds"]))<2 or len(set(p["seeds"]))!=len(p["seeds"]):
        raise ValueError("use at least two distinct paired seeds")
    if any(type(s)!=int or not 0<=s<2**32 for s in p["seeds"]):
        raise ValueError("seed")
    if not isinstance(p["arms"],list) or len(p["arms"])<2 or not all(isinstance(a,dict) for a in p["arms"]):
        raise ValueError("include baseline and challenger")
    if len(p["arms"])*len(p["seeds"])*p["steps"]>p["max_updates"]:
        raise ValueError("planned updates exceed the study budget")
    names = set()
    for a in p["arms"]:
        if set(a)-{"name","vocab","kind","channel","norm","loops","width","mask","sources","lr"}:
            raise ValueError("unrecognized arm option")
        if not valid_name(a["name"]) or a["name"] in names:
            raise ValueError("invalid or duplicate arm")
        names.add(a["name"])
        if type(a["vocab"])!=int or not 264<=a["vocab"]<=p["capacity"]:
            raise ValueError("require bytes + controls <= vocabulary <= capacity")
        if type(a.get("mask",False))!=bool:
            raise ValueError("mask must be a boolean")
        lr = a.get("lr",.003)
        if type(lr) not in (int,float) or not math.isfinite(lr) or lr<=0:
            raise ValueError("learning rate")
        if "sources" in a and (not isinstance(a["sources"],list) or not a["sources"]):
            raise ValueError("source list")
        layout(a.get("kind","dense"),a.get("width",32),a.get("channel"),a.get("norm","layer"),a.get("loops"))


def prepare(spec, data=None):
    import torch, tokenizers, numpy
    from corpus import fit, ordinary, digest
    p=json.loads(Path(spec).read_text())
    validate(p)
    rows=read_data(data)
    if clean(rows)[1]:
        raise ValueError("training duplicates or overlaps detected. Audit and clean first.")
    train=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="val"]
    pool=[r["text"] for r in train]
    toks, jobs, summaries = {}, {}, {}
    for a in p["arms"]:
        n=a["vocab"]
        if n not in toks:
            toks[n]=fit(pool,n)
        tok=toks[n]
        if tok.get_vocab_size()!=n:
            raise ValueError(f"vocabulary {n} unreachable on training data")
        sources=set(a.get("sources", [r["source"] for r in train]))
        if sources-{r["source"] for r in train}:
            raise ValueError("unknown training source")
        texts=[r["text"] for r in train if r["source"] in sources]
        total=sum(len(ordinary(tok,s))+1 for s in texts)
        if total<p["steps"]*128:
            raise ValueError(f"{a['name']} has only {total} positions. Reduce steps or supply more data.")
        name=a["name"]
        jobs[name]=dict(texts=texts,tok=tok,steps=p["steps"],capacity=p["capacity"],
                        validation=[r["text"] for r in val], groups=[r["source"] for r in val],
                        details=True,kind=a.get("kind","dense"),
                        **{k:a[k] for k in ("mask","loops","width","channel","norm","lr") if k in a})
        summaries[name]=dict(positions=total,documents=len(texts),tokenizer=fingerprint(json.loads(tok.to_str())))
    identity=dict(spec=p,data=fingerprint(rows),validation=fingerprint(val),arms=summaries,
                  python=platform.python_version(),torch=str(torch.__version__),numpy=numpy.__version__,
                  tokenizers=tokenizers.__version__,
                  code={n:digest(ROOT/"code"/(n+".py")) for n in ("studies","experiment","architectures","corpus")})
    return identity,jobs


def summarize(p, rows):
    seeds=p["seeds"]
    names=[a["name"] for a in p["arms"]]
    pairs={(r["arm"],r["seed"]):r for r in rows}
    if len(pairs)!=len(rows) or set(pairs)!={(n,s) for n in names for s in seeds}:
        raise ValueError("incomplete or duplicate comparisons")
    base=names[0]
    results=[]
    for name in names:
        trial=[pairs[name,s] for s in seeds]
        baseline=[pairs[base,s] for s in seeds]
        delta=[b["bpb"]-a["bpb"] for a,b in zip(trial,baseline)]
        regression={g:mean(a["by_group"][g]-b["by_group"][g] for a,b in zip(trial,baseline))
                    for g in trial[0]["by_group"]}
        reasons=[]
        if name!=base:
            if mean(delta)<p["min_gain"]:
                reasons.append("mean gain below threshold")
            if min(delta)<=0:
                reasons.append("gain absent on at least one seed")
            reasons.extend(f"{g} regression" for g,x in regression.items() if x>p["max_regression"])
        results.append(dict(arm=name,mean_bpb=mean(r["bpb"] for r in trial),gains=delta,
                            gain=mean(delta),regression=regression,reasons=reasons))
    eligible=[x for x in results if not x["reasons"]]
    return dict(selected=min(eligible,key=lambda x:x["mean_bpb"])["arm"],results=results)


def report(p, summary):
    chosen=summary["selected"]
    lines=["# "+p["question"],"",f"**Proxy decision — {chosen}.** Lower bits per byte is better. "
           "Positive gains favor the candidate. Positive group changes indicate a regression.","",
           p["lesson"],"", "## Before measuring","",p["prediction"],"", "Competing account — "+p["rival"],"",
           f"Compare against {p['arms'][0]['name']} for {p['steps']} updates per fit. Require at least "
           f"{p['min_gain']} mean improvement, a gain on every seed, and at most {p['max_regression']} "
           "mean regression per group.","","## Evidence","",
           f"Paired seeds in order — {p['seeds']}.","","| Arm | Mean BPB | Gain | Gains by seed | Group changes | Decision |",
           "|---|---:|---:|---|---|---|"]
    for i,r in enumerate(summary["results"]):
        why=", ".join(r["reasons"]) or ("baseline" if not i else "eligible")
        groups=", ".join(f"{k} {v:+.4f}" for k,v in r["regression"].items())
        seeds=", ".join(f"{x:+.4f}" for x in r["gains"])
        lines.append(f"| {r['arm']} | {r['mean_bpb']:.4f} | {r['gain']:+.4f} | {seeds} | {groups} | {why} |")
    lines.extend(["","## Limits and next test","","These development scores select a candidate for further testing. "
                  "Paired seeds leave uncertainty about transfer to new data and scale. Review the proposed explanation "
                  "against the actual contrasts before generalizing.","",p["next_test"],"",
                  "[Frozen inputs](plan.json) · [Events](events.jsonl) · [Decision data](decision.json)"])
    return "\n".join(lines)+"\n"


def execute(spec, target, data=None, resume=False, on_event=None):
    import torch
    from experiment import run
    torch.set_num_threads(1)
    plan,jobs=prepare(spec,data)
    p=plan["spec"]
    root=Path(target)
    if resume:
        if json.loads((root/"plan.json").read_text())!=plan:
            raise ValueError("study identity changed. Use a fresh directory.")
    else:
        root.mkdir(parents=True,exist_ok=False)
        publish(root/"plan.json",dump(plan)+"\n")
        for name,job in jobs.items():
            publish(root/(name+".tokenizer.json"),job["tok"].to_str())
    def event(stage, **fields):
        rec=dict(time=stamp(),stage=stage,**fields)
        with (root/"events.jsonl").open("a") as f:
            f.write(dump(rec)+"\n")
        if on_event is None:
            print(dump(rec),flush=True)
        else:
            on_event(rec,p)
    event("resume" if resume else "plan",prediction=p["prediction"],rival=p["rival"],lesson=p["lesson"])
    rows=[]
    previous={entry["file"]:entry["digest"] for entry in
              map(json.loads,(root/"events.jsonl").read_text().splitlines())
              if entry["stage"]=="measured"}
    for seed in p["seeds"]:
        for name,job in jobs.items():
            path=root/f"{name}.{seed}.json"
            if path.name in previous:
                r=json.loads(path.read_text())
                if fingerprint(r)!=previous[path.name]:
                    raise ValueError("stored run changed")
                if r["arm"]!=name or r["seed"]!=seed or r["study"]!=fingerprint(plan):
                    raise ValueError("wrong stored run")
            else:
                if path.exists():
                    # A crash between publication and logging left no committed digest.
                    path.rename(root/(path.name+".uncommitted-"+stamp().replace(":","-")))
                event("fit",arm=name,seed=seed,steps=p["steps"])
                try:
                    r=dict(arm=name,study=fingerprint(plan),**run(seed=seed,**job))
                    publish(path,dump(r)+"\n")
                except Exception as exc:
                    event("failed",arm=name,seed=seed,error=str(exc))
                    raise
                event("measured",arm=name,seed=seed,bpb=r["bpb"],file=path.name,digest=fingerprint(r))
            rows.append(r)
    summary=summarize(p,rows)
    publish(root/"decision.json",dump(summary)+"\n")
    publish(root/"REPORT.md",report(p,summary))
    event("proxy_decision",selected=summary["selected"],next_test=p["next_test"])
