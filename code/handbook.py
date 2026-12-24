"""Task lookup, diagnostic triage and study control. All commands are local."""
import argparse
import json
from pathlib import Path
from studies import ROOT, audit_data, dump, execute, fingerprint, prepare, stamp, summarize

AGENT=ROOT/"agent"


def read(path):
    return json.loads(path.read_text())


def resolve(s):
    return AGENT/"recipes"/(s+".json") if not Path(s).is_file() else Path(s)


def compat(a,b):
    for x,y,status,why,path in read(AGENT/"compatibility.json"):
        if {a,b}=={x,y}:
            return dict(status=status,consideration=why,reference=path)
    return dict(status="unknown",consideration="Build a reference test before relying on this pair.")


def verify(root,complete=True):
    plan=read(root/"plan.json")
    p=plan["spec"]
    rows=[]
    events=[json.loads(line) for line in (root/"events.jsonl").read_text().splitlines()]
    committed={e["file"]:e["digest"] for e in events if e["stage"]=="measured"}
    for a in p["arms"]:
        name=a["name"]
        tok=read(root/(name+".tokenizer.json"))
        if fingerprint(tok)!=plan["arms"][name]["tokenizer"]:
            raise ValueError("tokenizer changed")
        for seed in p["seeds"]:
            path=root/f"{name}.{seed}.json"
            if path.name not in committed and not complete:
                continue
            row=read(path)
            if committed.get(path.name)!=fingerprint(row):
                raise ValueError("stored trial changed or uncommitted")
            if (row["study"],row["arm"],row["seed"],row["tokens"])!=(fingerprint(plan),name,seed,p["steps"]*128):
                raise ValueError("trial identity mismatch")
            bits, sizes=zip(*row["doc_scores"])
            if round(sum(bits)/sum(sizes),5)!=row["bpb"]:
                raise ValueError("score mismatch")
            rows.append(row)
    if complete:
        if read(root/"decision.json")!=summarize(p,rows):
            raise ValueError("selection mismatch")
    return dict(verified=len(rows),study=fingerprint(plan))


def brief(root):
    plan=read(root/"plan.json")
    spec=plan["spec"]
    status=verify(root,(root/"decision.json").exists())
    result=[spec["question"],spec["lesson"],"Prediction — "+spec["prediction"],
            "Rival — "+spec["rival"],f'{status["verified"]} completed fits.']
    if (root/"decision.json").exists():
        d=read(root/"decision.json")
        result.append("Advance within this proxy — "+d["selected"])
        for row in d["results"][1:]:
            result.append(f'{row["arm"]} mean BPB gain {row["gain"]:+.4f}. '
                          +(", ".join(row["reasons"]) or "All declared thresholds passed."))
    else:
        result.append("Incomplete. No selection yet.")
    if (root/"notes.jsonl").exists():
        for line in (root/"notes.jsonl").read_text().splitlines():
            n=json.loads(line)
            result.append(f'{n["time"]} · {n["stage"]} — {n["explanation"]}')
    result.append("Proposed next test — "+spec["next_test"])
    return "\n\n".join(result)


def narrator(root):
    def explain(event,spec):
        stage=event["stage"]
        if stage in ("plan","resume"):
            print(spec["question"],spec["lesson"],"Prediction — "+spec["prediction"],
                  "Rival — "+spec["rival"],sep="\n",flush=True)
            print(f'Compare {len(spec["arms"])} recipes over {len(spec["seeds"])} seeds. '
                  f'Each fit receives {128*spec["steps"]} positions. Lower bits per byte wins '
                  f'only if no protected source loses more than {spec["max_regression"]}.',flush=True)
        elif stage=="measured" and event["arm"]==spec["arms"][-1]["name"]:
            seed=event["seed"]
            scores=[read(root/f'{a["name"]}.{seed}.json') for a in spec["arms"]]
            baseline=scores[0]
            for r in scores[1:]:
                gap=baseline["bpb"]-r["bpb"]
                worst=max(r["by_group"],key=lambda g:r["by_group"][g]-baseline["by_group"][g])
                diff=r["by_group"][worst]-baseline["by_group"][worst]
                print(f'Seed {seed} · {r["arm"]} vs {baseline["arm"]} · '
                      f'gain {gap:+.4f} BPB. Largest loss change on {worst} {diff:+.4f} '
                      '(positive means worse). Decisions use all pairs.',flush=True)
        elif stage=="failed":
            print("The fit failed. Leave its hypothesis unresolved and inspect events.jsonl.",flush=True)
        elif stage=="proxy_decision":
            print(brief(root),flush=True)
    return explain


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    for cmd,keys in {"module":["name"],"compat":["first","second"],"diagnose":["symptom"],
                     "audit":["data"],"clean":["data","out"],"plan":["recipe"],
                     "run":["recipe","out"],"verify":["study"],"brief":["study"],
                     "note":["study","stage","explanation"],"history":[]}.items():
        s=sub.add_parser(cmd)
        for key in keys:
            s.add_argument(key,nargs="?" if cmd in ("module","diagnose") else None)
        if cmd in ("plan","run"):
            s.add_argument("--data")
        if cmd=="run":
            s.add_argument("--resume",action="store_true")
            s.add_argument("--json-events",action="store_true")
        if cmd=="history":
            s.add_argument("--root",type=Path,default=AGENT/"research")
    a=parser.parse_args()
    if a.action=="module":
        registry=read(AGENT/"capabilities.json")
        return registry[a.name] if a.name else {k:v["description"] for k,v in registry.items()}
    if a.action=="compat":
        return compat(a.first,a.second)
    if a.action=="diagnose":
        issues=read(AGENT/"diagnostics.json")
        if not a.symptom:
            return sorted(issues)
        return dict(zip(("first_test","interpretation","preserve","chapter"),issues[a.symptom]))
    if a.action in ("audit","clean"):
        return audit_data(a.data,getattr(a,"out",None))
    if a.action=="plan":
        identity,_=prepare(resolve(a.recipe),a.data)
        p=identity["spec"]
        n=len(p["arms"])*len(p["seeds"])
        return dict(fits=n,updates=n*p["steps"],positions=n*p["steps"]*128,
                    study=fingerprint(identity),inputs=identity)
    if a.action=="run":
        if a.resume:
            verify(Path(a.out),complete=False)
        execute(resolve(a.recipe),a.out,a.data,a.resume,None if a.json_events else narrator(Path(a.out)))
        return verify(Path(a.out))
    if a.action=="history":
        if not a.root.is_dir():
            raise ValueError("missing study root")
        out=[]
        for path in sorted(a.root.glob("*/plan.json")):
            decision=path.parent/"decision.json"
            out.append(dict(study=path.parent.name,question=read(path)["spec"]["question"],
                            choice=read(decision)["selected"] if decision.exists() else "incomplete"))
        return out
    root=Path(a.study)
    if a.action=="verify":
        return verify(root)
    if a.action=="note":
        if not a.explanation.strip() or not (root/"plan.json").is_file():
            raise ValueError("need an existing study and a nonempty explanation")
        with (root/"notes.jsonl").open("a") as f:
            f.write(dump(dict(time=stamp(),stage=a.stage,explanation=a.explanation))+"\n")
    return brief(root)


if __name__=="__main__":
    try:
        result=main()
        print(result if isinstance(result,str) else json.dumps(result,indent=2,ensure_ascii=False))
    except (KeyError,ValueError,OSError,TypeError) as error:
        raise SystemExit(f"Study error — {error}")
