import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")   # "local" = embedded
QDRANT_PATH = os.getenv("QDRANT_PATH", "qdrant_data")
COLLECTION = os.getenv("COLLECTION", "company_docs")
EMBED_MODEL = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
VECTOR_SIZE = 384
API_KEY = os.getenv("API_KEY", "")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "256"))     # tokens (MiniLM truncates at 256)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "25"))
DOCS_DIR = Path(os.getenv("DOCS_DIR", "data/docs"))
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "data/uploads"))
