import time
from pathlib import Path

from qdrant_client import QdrantClient, models

from . import config
from .chunking import build_chunks
from .embedder import embed
from .extract import load_document

_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = (QdrantClient(path=config.QDRANT_PATH) if config.QDRANT_URL == "local"
                   else QdrantClient(url=config.QDRANT_URL))
    return _client


def ensure_collection(collection=None, recreate=False, hnsw=True):
    """hnsw=False -> m=0 disables graph building (plain full scan) for the 'before' demo."""
    c, name = get_client(), collection or config.COLLECTION
    if c.collection_exists(name) and recreate:
        c.delete_collection(name)
    if not c.collection_exists(name):
        c.create_collection(
            name,
            vectors_config=models.VectorParams(size=config.VECTOR_SIZE, distance=models.Distance.COSINE),
            hnsw_config=models.HnswConfigDiff(m=16 if hnsw else 0, ef_construct=100),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10),  # index even tiny sets
        )
        for field, schema in (("doc_type", models.PayloadSchemaType.KEYWORD),
                              ("source", models.PayloadSchemaType.KEYWORD),
                              ("page", models.PayloadSchemaType.INTEGER)):
            c.create_payload_index(name, field, field_schema=schema)
    return name


def enable_hnsw(collection=None):
    get_client().update_collection(
        collection or config.COLLECTION,
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
    )


def status(collection=None) -> dict:
    i = get_client().get_collection(collection or config.COLLECTION)
    return {"status": str(i.status), "points": i.points_count,
            "indexed_vectors": i.indexed_vectors_count, "hnsw_m": i.config.hnsw_config.m}


def wait_indexed(collection=None, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = status(collection)
        if s["indexed_vectors"] and "green" in s["status"].lower():
            return s
        time.sleep(1)
    return status(collection)


def count(collection=None) -> int:
    return get_client().count(collection or config.COLLECTION, exact=True).count


def build_filter(doc_type=None, source=None, min_page=None):
    must = []
    if doc_type:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type)))
    if source:
        must.append(models.FieldCondition(key="source", match=models.MatchValue(value=source)))
    if min_page is not None:
        must.append(models.FieldCondition(key="page", range=models.Range(gte=min_page)))
    return models.Filter(must=must) if must else None


def source_ids(source, collection=None) -> set[str]:
    c, name = get_client(), collection or config.COLLECTION
    ids, offset = set(), None
    while True:
        pts, offset = c.scroll(name, scroll_filter=build_filter(source=source), limit=500,
                               offset=offset, with_payload=False, with_vectors=False)
        ids.update(str(p.id) for p in pts)
        if offset is None:
            return ids


def sync_source(source, chunks, collection=None) -> dict:
    """Idempotent upsert: same chunks -> no growth; edited chunks -> old ids removed, new added."""
    c, name = get_client(), collection or config.COLLECTION
    old, new = source_ids(source, name), {x["id"] for x in chunks}
    stale = old - new
    if stale:
        c.delete(name, points_selector=models.PointIdsList(points=list(stale)), wait=True)
    if chunks:
        vecs = embed([x["text"] for x in chunks])
        c.upsert(name, wait=True, points=[
            models.PointStruct(id=x["id"], vector=v.tolist(), payload={**x["meta"], "text": x["text"]})
            for x, v in zip(chunks, vecs)])
    return {"added": len(new - old), "removed": len(stale),
            "unchanged": len(new & old), "total": count(name)}


def index_file(path, collection=None, **chunk_kw) -> dict:
    pages, doc_type, created = load_document(path)
    chunks = build_chunks(Path(path).name, pages, doc_type, created, **chunk_kw)
    return {"chunks": len(chunks), **sync_source(Path(path).name, chunks, collection)}


def search(query, top_k=5, doc_type=None, min_score=None, min_page=None, source=None, collection=None):
    res = get_client().query_points(
        collection or config.COLLECTION,
        query=embed(query)[0].tolist(), limit=top_k,
        query_filter=build_filter(doc_type, source, min_page),
        score_threshold=min_score, with_payload=True).points
    return [{"source": p.payload["source"], "page": p.payload["page"],
             "section": p.payload["section"], "doc_type": p.payload["doc_type"],
             "score": round(p.score, 4), "text": p.payload["text"]} for p in res]


def delete_source(source, collection=None):
    get_client().delete(collection or config.COLLECTION, wait=True,
                        points_selector=models.FilterSelector(filter=build_filter(source=source)))
