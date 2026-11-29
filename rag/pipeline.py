"""Rewrite -> retrieve -> generate, with timing so we can report latency."""
import logging
import time
from dataclasses import dataclass

from .arabic import looks_dialect
from .config import Settings
from .config import settings as default_settings
from .generate import DISCLAIMER, Generator
from .retrieve import Hit, HybridRetriever
from .rewrite import QueryRewriter

log = logging.getLogger(__name__)


@dataclass
class Answer:
    question: str
    rewritten: str | None
    answer: str
    hits: list[Hit]
    rewrite_ms: float
    retrieval_ms: float
    generation_ms: float


class RAGPipeline:
    def __init__(self, s: Settings = default_settings):
        self.s = s
        self.retriever = HybridRetriever(
            s.index_dir,
            rrf_k=s.rrf_k,
            reranker_model=s.reranker_model if s.use_reranker else None,
        )
        self.generator = Generator(s.llm_base_url, s.llm_api_key, s.llm_model, s.llm_temperature)
        self.rewriter = (
            QueryRewriter(self.generator.complete) if s.query_rewrite else None
        )

    def ask(self, question: str, k: int | None = None, mode: str = "hybrid") -> Answer:
        t0 = time.perf_counter()
        rewritten = None
        if self.rewriter and (not self.s.rewrite_dialect_only or looks_dialect(question)):
            try:
                rewritten = self.rewriter.rewrite(question)
            except Exception as exc:  # any LLM/network error: keep going without the rewrite
                log.warning("Query rewrite failed (%s: %s); searching with the original question only",
                            type(exc).__name__, exc)
                rewritten = None
        t1 = time.perf_counter()
        hits = self.retriever.search(
            question, k=k or self.s.top_k, mode=mode, dense_weight=self.s.dense_weight,
            extra_queries=[rewritten] if rewritten else None, extra_weight=self.s.rewrite_weight,
        )
        t2 = time.perf_counter()
        text = self.generator.answer(question, hits)
        t3 = time.perf_counter()
        return Answer(question, rewritten, f"{text}\n\n{DISCLAIMER}", hits,
                      (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000)
