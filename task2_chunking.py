"""Task 2 - Chunking, metadata and stable ids.
Put 5+ PDF/DOCX/TXT files in data/docs and fill data/chunk_questions.json."""
import json
import sys

import numpy as np
import pandas as pd

from src import config, store
from src.chunking import build_chunks, describe_chunk, STRATEGIES
from src.embedder import embed
from src.extract import SUPPORTED, load_document

files = sorted(p for p in config.DOCS_DIR.iterdir() if p.suffix.lower() in SUPPORTED)
if len(files) < 5:
    sys.exit(f"Need 5+ documents in {config.DOCS_DIR}, found {len(files)}")
docs = {p.name: load_document(p) for p in files}

# ------------------------------------------------------------ 1. extraction summary
print("=== Extraction ===")
for name, (pages, dtype, created) in docs.items():
    print(f"{name:35s} {dtype:5s} pages={len(pages):3d} chars={sum(len(t) for _, t in pages):7d}")

# ------------------------------------------------------------ 2. compare strategies
print("\n=== Strategy comparison (512 tokens / 50 overlap) ===")
counts = {}
for strat, fn in STRATEGIES.items():
    counts[strat] = sum(len(fn(t, 512, 50)) for pages, *_ in docs.values() for _, t in pages)
print(f"Fixed 512/50: {counts['fixed']} chunks | Sentence 512: {counts['sentence']} chunks | "
      f"Recursive 512/50: {counts['recursive']} chunks")

print("\n=== A sentence cut in half by fixed-size chunking ===")
done = False
for name, (pages, *_) in docs.items():
    for _, t in pages:
        ch = STRATEGIES["fixed"](t, 128, 20)
        for a, b in zip(ch, ch[1:]):
            if not a.rstrip().endswith((".", "!", "?")):
                print(f"[{name}] chunk ends : ...{a[-90:]!r}\n           next begins: {b[:90]!r}...")
                done = True
                break
        if done:
            break
    if done:
        break

# ------------------------------------------------------------ 3. chunk size experiment
print("\n=== Chunk size experiment (hit-rate@3) ===")
qs = json.load(open("data/chunk_questions.json", encoding="utf-8"))   # [{question, source, page}] x10
rows = []
for size in (128, 256, 512, 1024):
    chunks = [c for n, (pages, dt, cr) in docs.items()
              for c in build_chunks(n, pages, dt, cr, "recursive", size, size // 10)]
    X = embed([c["text"] for c in chunks])
    Q = embed([q["question"] for q in qs])
    top = np.argsort(-(Q @ X.T), axis=1)[:, :3]
    hits = sum(any(chunks[j]["meta"]["source"] == q["source"] and chunks[j]["meta"]["page"] == q["page"]
                   for j in top[i]) for i, q in enumerate(qs))
    rows.append({"chunk_size": size, "chunks": len(chunks), "hits@3": f"{hits}/{len(qs)}",
                 "hit_rate": hits / len(qs)})
table = pd.DataFrame(rows)
print(table.to_string(index=False))
best = table.sort_values(["hit_rate", "chunks"], ascending=[False, True]).iloc[0]
print(f"Chosen chunk size: {int(best.chunk_size)} (note: MiniLM truncates input at ~256 tokens)")

# ------------------------------------------------------------ 4. metadata + describe_chunk
print("\n=== Metadata and citation ===")
name0 = next(iter(docs))
pages, dt, cr = docs[name0]
sample = build_chunks(name0, pages, dt, cr)
print(json.dumps(sample[0]["meta"], indent=2))
print("Citation:", describe_chunk(sample[0]))

# ------------------------------------------------------------ 5. stable ids
print("\n=== Stable ids / incremental re-indexing ===")
COL = "task2_demo"
store.ensure_collection(COL, recreate=True)


def index_all(label, override=None):
    total = None
    stats = {}
    for n, (pages, dt, cr) in docs.items():
        if override and n == override[0]:
            pages = override[1]
        stats[n] = store.sync_source(n, build_chunks(n, pages, dt, cr), COL)
        total = stats[n]["total"]
    return total, stats


run1, _ = index_all("run1")
run2, _ = index_all("run2")
print(f"Run 1: {run1} points | Run 2: {run2} points (no growth: {run1 == run2})")

# edit ONE line in the middle of one document
target = max(docs, key=lambda n: sum(len(t) for _, t in docs[n][0]))
edited = []
done = False
for pno, text in docs[target][0]:
    if not done and len(text.splitlines()) > 4:
        lines = text.splitlines()
        lines[len(lines) // 2] += " [EDITED FOR DEMO - policy updated]"
        text, done = "\n".join(lines), True
    edited.append((pno, text))
run3, stats = index_all("run3", (target, edited))
s = stats[target]
print(f"Run 3 (1 edit in {target}): {run3} points, {s['added']} replaced "
      f"(removed {s['removed']}, unchanged {s['unchanged']})")

index_all("restore")   # put the original back
store.get_client().delete_collection(COL)
