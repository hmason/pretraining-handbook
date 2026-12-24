"""Generate a compact results table and SVG plot from JSON lines."""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import json
import sys

def report(path):
    groups = defaultdict(list)
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = (r["study"], r["kind"], r["width"],r["vocab"],r.get("broad"),r.get("repeat"))
        groups[key].append(r)
    md = ["# CPU laboratory measurements","",
          "Each row averages seeds 11 and 22. Time covers the training loop on one CPU thread. The two scores at right isolate prose and code. Loss is in bits per UTF-8 byte. See [Chapter 20](../20-experiments.md) for controls.","",
          "| Study | Model | d | V | Parameters | Tokens | Bytes | Seconds | BPB | Prose | Code |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="680" height="280">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" fill="#193045" font-size="15">',
           '<text x="20" y="27">Held-out bits per byte by mixture and exposure (lower is better)</text>',
           '<text x="185" y="51" fill="#135c84">Prose</text><text x="264" y="51" fill="#a44213">Code</text>']
    y = 79
    for (study,kind,d,v,broad,repeat),rows in groups.items():
        assert sorted(r["seed"] for r in rows)==[11,22]
        if repeat:
            kind = ("broad" if broad else "prose")+f" × {repeat}"
        vals = [mean(r[k] for r in rows) for k in ("params","tokens","bytes","seconds","bpb")]
        slices = [mean(r["slices"][i] for r in rows) for i in (0,1)]
        md.append(f"| {study} | {kind} | {d} | {v} | "+" | ".join(
            f"{x:.3f}" if i>=3 else f"{x:g}" for i,x in enumerate(vals+slices))+" |")
        if repeat:
            svg.append(f'<text x="20" y="{y+5}">{kind}</text>')
            for j,color in enumerate(("#135c84","#a44213")):
                w = 110*slices[j]
                svg.append(f'<rect x="150" y="{y-12+j*19}" width="{w}" height="14" fill="{color}"/>')
                svg.append(f'<text x="{156+w}" y="{y+j*19}">{slices[j]:.2f}</text>')
            y += 50
    path.with_suffix(".md").write_text("\n".join(md)+"\n")
    path.with_suffix(".svg").write_text("\n".join(svg+["</g></svg>"])+"\n")

if __name__=="__main__":
    report(Path(sys.argv[1]))
