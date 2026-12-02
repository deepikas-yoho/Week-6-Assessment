"""Task 3 - ANN, HNSW, Qdrant. Needs: docker run -p 6333:6333 qdrant/qdrant  (or QDRANT_URL=local)"""
import sys
import time

import faiss
import numpy as np

from src import config, store
from src.extract import SUPPORTED

print("""=== ANN and HNSW in 5 lines ===
1. Exact search compares the query with every vector: O(N), too slow for millions.
2. ANN (approximate nearest neighbour) trades a little recall for a huge speed-up.
3. HNSW builds a multi-layer graph: sparse top layers for long jumps, dense bottom layer for precision.
4. A query enters at the top, greedily moves to closer neighbours, drops a layer, repeats.
5. M (links per node), efConstruction (build quality) and efSearch (query quality) tune speed vs recall.
""")

# ------------------------------------------------------------ faiss experiment
print("=== faiss: exact vs HNSW on 50,000 random vectors ===")
d, n, nq = 384, 50_000, 200
rng = np.random.default_rng(42)
xb = rng.standard_normal((n, d), dtype=np.float32)
xq = rng.standard_normal((nq, d), dtype=np.float32)
faiss.normalize_L2(xb)
faiss.normalize_L2(xq)

flat = faiss.IndexFlatIP(d)
flat.add(xb)
t0 = time.perf_counter()
_, gt = flat.search(xq, 10)
t_exact = (time.perf_counter() - t0) / nq * 1000

hnsw = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
hnsw.hnsw.efConstruction = 200
t0 = time.perf_counter()
hnsw.add(xb)
print(f"HNSW build time: {time.perf_counter() - t0:.1f}s")
hnsw.hnsw.efSearch = 128
t0 = time.perf_counter()
_, ap = hnsw.search(xq, 10)
t_hnsw = (time.perf_counter() - t0) / nq * 1000
recall = np.mean([len(set(gt[i]) & set(ap[i])) / 10 for i in range(nq)])
print(f"Exact: {t_exact:.2f} ms/query | HNSW: {t_hnsw:.2f} ms/query, recall@10 {recall:.2f}")
print("(random vectors are the hardest case for HNSW; real text embeddings usually give higher recall)")

# ------------------------------------------------------------ Qdrant
files = sorted(p for p in config.DOCS_DIR.iterdir() if p.suffix.lower() in SUPPORTED)
if not files:
    sys.exit("Put documents in data/docs first")
COL = "task3_chunks"
QUERY = "annual leave policy"


def timed_search(**kw):
    store.search(QUERY, 5, collection=COL, **kw)               # warm-up (loads model)
    t0 = time.perf_counter()
    for _ in range(20):
        res = store.search(QUERY, 5, collection=COL, **kw)
    return res, (time.perf_counter() - t0) / 20 * 1000


print("\n=== Qdrant BEFORE index (HNSW m=0 -> full scan) ===")
store.ensure_collection(COL, recreate=True, hnsw=False)
for f in files:
    store.index_file(f, COL)
print("status:", store.status(COL))
_, ms = timed_search()
print(f"search latency (before): {ms:.2f} ms")

print("\n=== Qdrant AFTER HNSW index (m=16, ef_construct=100) ===")
store.enable_hnsw(COL)
print("status:", store.wait_indexed(COL))
_, ms = timed_search()
print(f"search latency (after): {ms:.2f} ms")

print("\n=== Filtered searches ===")
r, _ = timed_search(doc_type="PDF")
print(f"doc_type=PDF: {len(r)} results", [(x['source'], x['page']) for x in r])
r, _ = timed_search(min_page=3)
print(f"page>=3: {len(r)} results", [(x['source'], x['page']) for x in r])
r, _ = timed_search(doc_type="PDF", min_page=3)
print(f"doc_type=PDF and page>=3: {len(r)} results", [(x['source'], x['page']) for x in r])

print("\n=== Re-upsert does not grow the count ===")
before = store.count(COL)
for f in files:
    store.index_file(f, COL)
print(f"before={before} after={store.count(COL)}")

print("\n=== Delete one source by filter ===")
victim = files[0].name
print(f"{victim}: {len(store.source_ids(victim, COL))} chunks, collection={store.count(COL)}")
store.delete_source(victim, COL)
print(f"after delete: {len(store.source_ids(victim, COL))} chunks, collection={store.count(COL)}")
store.index_file(files[0], COL)       # restore
store.get_client().delete_collection(COL)

print("""
=== pgvector vs Qdrant ===
| Aspect      | pgvector                                   | Qdrant                                          |
|-------------|--------------------------------------------|-------------------------------------------------|
| Setup       | Postgres extension; reuse existing DB      | Separate service (Docker one-liner)             |
| Filtering   | Full SQL WHERE/JOIN; planner may skip index| Payload filters built into HNSW traversal       |
| Scale       | Good to a few million vectors per node     | Built for 10M+; sharding, quantisation          |
| Choose when | Data already in Postgres, need transactions| Vector search is the core, heavy filtering/scale|
""")
