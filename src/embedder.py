from functools import lru_cache
from sentence_transformers import SentenceTransformer
from . import config


@lru_cache(maxsize=4)
def get_model(name: str | None = None) -> SentenceTransformer:
    """Loaded once per model name and cached (API calls this at startup)."""
    return SentenceTransformer(name or config.EMBED_MODEL)


def embed(texts, model_name: str | None = None, batch_size: int = 64):
    """Returns L2-normalised vectors, so cosine similarity == dot product."""
    if isinstance(texts, str):
        texts = [texts]
    return get_model(model_name).encode(
        texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
    )
