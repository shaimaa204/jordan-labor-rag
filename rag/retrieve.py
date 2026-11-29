"""Hybrid retrieval: BM25 + dense embeddings, fused with Reciprocal Rank Fusion.

RRF: score(doc) = sum over retrievers of 1 / (k + rank). It only uses ranks,
so we don't need to calibrate BM25 scores against cosine similarities.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .arabic import normalize, tokenize
from .index import Embedder, load_index, passage_text
from .ingest import Chunk

MODES = ("bm25", "dense", "hybrid")
_ARTICLE_IN_QUERY = re.compile(r"(?:ال)?ماده\s*(?:رقم\s*)?\(?\s*(\d{1,3})")


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str  # which retriever(s) contributed


class HybridRetriever:
    def __init__(self, index_dir: Path, embedding_model: str | None = None,
                 rrf_k: int = 60, reranker_model: str | None = None):
        self.chunks, self.emb, meta = load_index(index_dir)
        self.bm25 = BM25Okapi([tokenize(passage_text(c)) for c in self.chunks])
        self.rrf_k = rrf_k
        self.embedder = None
        if self.emb is not None:
            self.embedder = Embedder(embedding_model or meta["embedding_model"])
        self.reranker = None
        if reranker_model:
            from sentence_transformers import CrossEncoder

            self.reranker = CrossEncoder(reranker_model)

    @property
    def has_dense(self) -> bool:
        return self.embedder is not None

    # --- individual retrievers -------------------------------------------
    def _bm25_ranking(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        return [int(i) for i in order[:n] if scores[i] > 0]

    def _dense_ranking(self, query: str, n: int) -> list[int]:
        q = self.embedder.embed_query(query)
        sims = self.emb @ q  # vectors are normalized -> dot product = cosine
        return [int(i) for i in np.argsort(-sims)[:n]]

    def _explicit_articles(self, query: str) -> list[int]:
        """If the user names an article ("المادة 23"), put it first."""
        nums = {int(n) for n in _ARTICLE_IN_QUERY.findall(normalize(query))}
        return [i for i, c in enumerate(self.chunks) if c.article in nums]

    # --- public API ---------------------------------------------------------
    def search(self, query: str, k: int = 5, mode: str = "hybrid",
               dense_weight: float = 1.0, extra_queries: list[str] | None = None,
               extra_weight: float = 1.0) -> list[Hit]:
        """Fuse BM25 and dense rankings with weighted RRF.

        dense_weight > 1 trusts the embedding ranking more than BM25.
        extra_queries (e.g. an MSA rewrite of a dialect question) are searched too,
        and all rankings are fused together ("multi-query" retrieval);
        extra_weight scales how much those extra queries count vs. the original.
        """
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if mode != "bm25" and not self.has_dense:
            mode = "bm25"  # graceful fallback when no embeddings were built

        queries = [query] + [q for q in (extra_queries or []) if q and q != query]
        pool = max(k * 4, 20)
        rankings: list[tuple[str, float, list[int]]] = []
        for qi, q in enumerate(queries):
            qw = 1.0 if qi == 0 else extra_weight
            if mode in ("bm25", "hybrid"):
                rankings.append(("bm25", qw, self._bm25_ranking(q, pool)))
            if mode in ("dense", "hybrid"):
                rankings.append(("dense", qw, self._dense_ranking(q, pool)))

        fused: dict[int, float] = {}
        sources: dict[int, set[str]] = {}
        for name, qw, ranking in rankings:
            w = qw * (dense_weight if name == "dense" else 1.0)
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + w / (self.rrf_k + rank)
                sources.setdefault(idx, set()).add(name)
        for idx in self._explicit_articles(" ".join(queries)):
            fused[idx] = fused.get(idx, 0.0) + 1.0  # strong boost
            sources.setdefault(idx, set()).add("article-ref")

        ranked = sorted(fused, key=fused.get, reverse=True)
        hits = [Hit(self.chunks[i], fused[i], "+".join(sorted(sources[i]))) for i in ranked]

        if self.reranker and hits:
            candidates = hits[: max(k * 3, 15)]
            scores = self.reranker.predict([(query, passage_text(h.chunk)) for h in candidates])
            for h, s in zip(candidates, scores, strict=True):
                h.score = float(s)
            hits = sorted(candidates, key=lambda h: h.score, reverse=True)

        return hits[:k]
