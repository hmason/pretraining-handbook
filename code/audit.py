"""Static document checks and consistency tests for the published lab results."""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

root = Path(__file__).resolve().parent.parent
subprocess.run([sys.executable, str(root/"code/sync_book.py"), "--check"], check=True)
for p in (root/"code").glob("*.py"):
    ast.parse(p.read_text(), filename=str(p))
docs = [*root.glob("*.md"), *(root/"results").glob("*.md"), *(root/"agent").rglob("*.md")]
count = 0
for p in docs:
    s = p.read_text()
    assert s.count("```")%2 == 0, p
    for match in re.findall(r"\]\(([^)]+)\)",s):
        if not match.startswith(("http:", "https:")):
            assert (p.parent/match.split("#")[0]).exists(), (p,match)
    for snippet in re.findall(r"```python\n(.*?)```",s,re.S):
        ast.parse(snippet,filename=str(p))
        count += 1
ElementTree.parse(root/"results/cpu.svg")
def records(name):
    return [json.loads(line) for line in (root/f"results/{name}.jsonl").read_text().splitlines()]
cpu = records("cpu")
assert len(cpu)==64 and len(records("optimizer"))==28 and len(records("serving"))==16
assert len({r["stream"] for r in cpu if r["study"]=="architecture"})==1
assert {r["bytes"] for r in cpu if r["study"]=="fixed_text"}=={11694}
assert {(r["params"],r["tokens"]) for r in cpu if r["study"]=="fixed_shape"}=={(45952,3840)}
assert all(r["tokens"]==3840 for r in cpu if r["study"]=="mixture")
from handbook import AGENT, read, verify
modules=read(AGENT/"capabilities.json")
for key,item in modules.items():
    assert item["id"]==key and set(item["requires"])<=modules.keys()
    for k in ("skill","reference","implementation"):
        assert (root/item[k]).is_file(),item[k]
for a,b,status,why,path in read(AGENT/"compatibility.json"):
    assert a and b and why and (root/path).is_file()
for key,(test,diagnosis,keep,ch) in read(AGENT/"diagnostics.json").items():
    assert test and diagnosis and keep and list(root.glob(f"{ch:02}-*.md"))
for recipe in (AGENT/"recipes").glob("*.json"):
    folder=AGENT/"research"/recipe.stem
    assert read(recipe)==read(folder/"plan.json")["spec"]
    verify(folder)
print(len(docs),"documents checked,",count,"Python listings parsed, results consistent")
