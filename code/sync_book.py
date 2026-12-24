"""Refresh embedded sources in Chapters 5 and 19 from the executable files."""
import sys
from pathlib import Path

code = Path(__file__).resolve().parent
root = code.parent
source = (code/"ref_gpt.py").read_text()
export = (code/"export_hf.py").read_text()


def write(path, text):
    if "--check" in sys.argv:
        if path.read_text()!=text:
            raise SystemExit(f"stale listing in {path.name}")
    else:
        path.write_text(text)


def block(src):
    return "```python\n"+src.rstrip()+"\n```\n\n"


p = root/"05-architecture.md"
s = p.read_text()
i = s.index("```python",s.index("### 5.4"))
j = s.index("The model around it",i)
body = source[source.index("def rope_tables"):source.index("class GPT")]
write(p,s[:i]+block("import torch, torch.nn as nn, torch.nn.functional as F\n\n"+body)+s[j:])
p = root/"19-reference.md"
s = p.read_text()
i = s.index("### F. Reference implementation")
j = s.index("### G. Glossary")
intro = """### F. Reference implementation

The [lab guide](LABS.md) contains the training, resume, verification and export commands.
Run from the repository root. The printed sources import [corpus.py](code/corpus.py)
for manifest verification and tokenizer controls. Keep it alongside both scripts.
The single-process trainer uses a CPU self-test. Chapter 25 covers distributed operation.

Run `python code/sync_book.py` after editing the scripts. The generator also updates §5.4.

#### F.1 Training and evaluation

"""
write(p,s[:i]+intro+block(source)+"#### F.2 Hugging Face conversion\n\n"+block(export)+s[j:])
