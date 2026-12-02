"""Task 4 - retrieval evaluation. Fill data/eval_queries.json with 15 queries
[{query, source, page}] whose answer location you know. Edit CONFIGS to compare."""
import json
import sys

import numpy as np

from src import config
from src.chunking import build_chunks
from src.embedder import embed
from src.extract import SUPPORTED, load_document

CONFIGS = [
    {"name": "A: MiniLM-L6, 512/50", "model": "all-MiniLM-L6-v2", "size": 512, "overlap": 50},
    {"name": "B: MiniLM-L6, 256/25", "model": "all-MiniLM-L6-v2", "size": 256, "overlap": 25},
    # {"name": "C: MiniLM-L12, 256/25", "model": "all-MiniLM-L12-v2", "size": 256, "overlap": 25},
]

queries = json.load(open("data/eval_queries.json", encoding="utf-8"))
if len(queries) < 15:
    sys.exit(f"Need 15 evaluation queries, found {len(queries)}")
files = sorted(p for p in config.DOCS_DIR.iterdir() if p.suffix.lower() in SUPPORTED)
docs = {p.name: load_document(p) for p in files}


def evaluate(cfg):
    chunks = [c for n, (pages, dt, cr) in docs.items()
              for c in build_chunks(n, pages, dt, cr, "recursive", cfg["size"], cfg["overlap"])]
    X = embed([c["text"] for c in chunks], cfg["model"])
    Q = embed([q["query"] for q in queries], cfg["model"])
    sims = Q @ X.T
    ranks, details = [], []
    for i, q in enumerate(queries):
        seen = []                                         # unique (source, page) in rank order
        for j in np.argsort(-sims[i]):
            key = (chunks[j]["meta"]["source"], chunks[j]["meta"]["page"])
            if key not in seen:
                seen.append(key)
        want = (q["source"], q["page"])
        rank = seen.index(want) + 1 if want in seen else None
        ranks.append(rank)
        details.append({"query": q["query"], "expected": want, "rank": rank, "top1": seen[0]})
    r = np.array([x if x else np.inf for x in ranks])
    return {"name": cfg["name"], "chunks": len(chunks),
            "hit@1": float(np.mean(r <= 1)), "hit@3": float(np.mean(r <= 3)),
            "hit@5": float(np.mean(r <= 5)), "MRR": float(np.mean(1 / r)), "details": details}


results = [evaluate(c) for c in CONFIGS]
print(f"{'Config':26s} {'chunks':>6s} {'hit@1':>6s} {'hit@3':>6s} {'hit@5':>6s} {'MRR':>6s}")
for r in results:
    print(f"{r['name']:26s} {r['chunks']:6d} {r['hit@1']:6.2f} {r['hit@3']:6.2f} {r['hit@5']:6.2f} {r['MRR']:6.2f}")

best = max(results, key=lambda r: (r["MRR"], r["hit@3"]))
print(f"\nBetter config by MRR then hit@3: {best['name']}")

for r in results:
    worst = sorted(r["details"], key=lambda d: d["rank"] or 10**6, reverse=True)[:3]
    print(f"\nWorst 3 queries for {r['name']} (check: chunking / embedding / metadata?)")
    for d in worst:
        print(f"  rank={d['rank']} | {d['query']}\n     expected={d['expected']} got top1={d['top1']}")

json.dump([{k: v for k, v in r.items()} for r in results], open("eval_results.json", "w"), indent=2)
