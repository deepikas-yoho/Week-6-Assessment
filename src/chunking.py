import hashlib
import re
import uuid

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config
from .extract import find_headings

ENC = tiktoken.get_encoding("cl100k_base")
NAMESPACE = uuid.UUID("6f1c2b7e-0d4a-4a53-9c1e-2f3a5b7c9d10")


def token_len(text: str) -> int:
    return len(ENC.encode(text))


def fixed_chunks(text, size=512, overlap=50):
    toks = ENC.encode(text)
    step = size - overlap
    out = []
    for s in range(0, len(toks), step):
        out.append(ENC.decode(toks[s:s + size]))
        if s + size >= len(toks):
            break
    return out


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentence_chunks(text, size=512, overlap=0):
    """Pack whole sentences until the token budget is reached (never cuts a sentence)."""
    sents = [s.strip() for s in _SENT.split(text.replace("\n", " ")) if s.strip()]
    out, cur, n = [], [], 0
    for s in sents:
        t = token_len(s)
        if cur and n + t > size:
            out.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += t
    if cur:
        out.append(" ".join(cur))
    return out


def recursive_chunks(text, size=512, overlap=50):
    # length measured in tokens so all 3 strategies use the same unit
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, length_function=token_len
    )
    return splitter.split_text(text)


STRATEGIES = {"fixed": fixed_chunks, "sentence": sentence_chunks, "recursive": recursive_chunks}


def build_chunks(source, pages, doc_type, created, strategy="recursive",
                 size=config.CHUNK_SIZE, overlap=config.CHUNK_OVERLAP):
    """Chunks with metadata and stable ids: uuid5(source | page | sha256(text))."""
    split = STRATEGIES[strategy]
    chunks, idx, carry = {}, 0, "(no heading)"
    for page, text in pages:
        heads = find_headings(text)
        for piece in split(text, size, overlap):
            piece = piece.strip()
            if not piece:
                continue
            off = text.find(piece[:40])
            heading = carry
            for o, h in heads:
                if off >= 0 and o <= off:
                    heading = h
            digest = hashlib.sha256(piece.encode()).hexdigest()
            cid = str(uuid.uuid5(NAMESPACE, f"{source}|{page}|{digest[:16]}"))
            if cid in chunks:
                continue
            chunks[cid] = {
                "id": cid,
                "text": piece,
                "meta": {"source": source, "page": page, "section": heading,
                         "created": created, "chunk_index": idx, "doc_type": doc_type,
                         "content_hash": digest[:16]},
            }
            idx += 1
        if heads:
            carry = heads[-1][1]
    return list(chunks.values())


def describe_chunk(chunk) -> str:
    m = chunk["meta"]
    return (f'{m["source"]}, page {m["page"]}, section "{m["section"]}", '
            f'chunk #{m["chunk_index"]} ({m["doc_type"]}, created {m["created"]})')
