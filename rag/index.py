"""Build and load the search index.

Two indexes over the same chunks:
- Sparse (BM25): exact keyword matching. Rebuilt in memory on load (fast).
- Dense (embeddings): meaning-based matching. Saved to disk as a .npy file.
"""
import json
from pathlib import Path

import numpy as np

from .ingest import Chunk, read_chunks, save_chunks

CHUNKS_FILE = "chunks.jsonl"
EMB_FILE = "embeddings.npy"
META_FILE = "meta.json"


class Embedder:
    """Wraps a sentence-transformers model. E5 models need 'query:'/'passage:' prefixes."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self._e5 = "e5" in model_name.lower()

    def _encode(self, texts: list[str], prefix: str) -> np.ndarray:
        if self._e5:
            texts = [f"{prefix}: {t}" for t in texts]
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=16, show_progress_bar=len(texts) > 32
        ).astype(np.float32)

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, "passage")

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], "query")[0]


def passage_text(c: Chunk) -> str:
    """What we embed: chapter + article label give the model extra context."""
    head = " - ".join(x for x in [c.chapter, c.label] if x)
    return f"{head}\n{c.text}"


def build_index(chunks: list[Chunk], index_dir: Path, embedding_model: str | None) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    save_chunks(chunks, index_dir / CHUNKS_FILE)
    meta = {"n_chunks": len(chunks), "embedding_model": None}
    if embedding_model:
        emb = Embedder(embedding_model).embed_passages([passage_text(c) for c in chunks])
        np.save(index_dir / EMB_FILE, emb)
        meta["embedding_model"] = embedding_model
    (index_dir / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_index(index_dir: Path) -> tuple[list[Chunk], np.ndarray | None, dict]:
    if not (index_dir / CHUNKS_FILE).exists():
        raise FileNotFoundError("Index not found. Run: python -m scripts.build_index")
    chunks = read_chunks(index_dir / CHUNKS_FILE)
    meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
    emb_path = index_dir / EMB_FILE
    emb = np.load(emb_path) if emb_path.exists() and meta.get("embedding_model") else None
    return chunks, emb, meta
