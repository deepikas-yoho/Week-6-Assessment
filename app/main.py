"""Run: uvicorn app.main:app --reload   (docs at /docs)"""
import secrets
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from src import config, store
from src.embedder import get_model
from src.extract import SUPPORTED

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def require_key(key: Optional[str] = Security(api_key_header)):
    if not config.API_KEY:
        raise HTTPException(503, "API_KEY is not configured on the server")
    if not key or not secrets.compare_digest(key, config.API_KEY):
        raise HTTPException(401, "Invalid or missing API key")


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_model()               # load the embedding model ONCE at startup
    store.ensure_collection()
    yield


app = FastAPI(title="Semantic Document Search", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=20)
    doc_type: Optional[Literal["PDF", "DOCX", "TXT"]] = None
    min_score: Optional[float] = Field(None, ge=0.0, le=1.0)


class Hit(BaseModel):
    source: str
    page: int
    section: str
    score: float
    text: str


class SearchResponse(BaseModel):
    query: str
    count: int
    results: list[Hit]


@app.get("/health")
def health():
    return {"status": "ok", "model": config.EMBED_MODEL, "points": store.count()}


@app.post("/search", response_model=SearchResponse, dependencies=[Depends(require_key)])
def search(req: SearchRequest):
    hits = store.search(req.query, req.top_k, doc_type=req.doc_type, min_score=req.min_score)
    return {"query": req.query, "count": len(hits), "results": hits}


@app.post("/documents", status_code=201, dependencies=[Depends(require_key)])
def upload_document(file: UploadFile = File(...)):
    name = Path(file.filename or "").name
    if Path(name).suffix.lower() not in SUPPORTED:
        raise HTTPException(415, f"Unsupported type. Allowed: {', '.join(SUPPORTED)}")
    config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = config.UPLOAD_DIR / name
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    try:
        stats = store.index_file(dest)
    except Exception as e:                      # corrupt / empty file
        dest.unlink(missing_ok=True)
        raise HTTPException(400, f"Could not index document: {e}")
    return {"source": name, **stats}
