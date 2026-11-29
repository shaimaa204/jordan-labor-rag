"""Evaluation metrics, fusion weighting and pipeline error handling, with fakes instead of models."""
import logging
from types import SimpleNamespace

import pytest

from eval.run_retrieval_eval import evaluate
from rag.index import build_index
from rag.ingest import Chunk
from rag.pipeline import RAGPipeline
from rag.retrieve import Hit, HybridRetriever


def _hit(article: int) -> Hit:
    return Hit(Chunk(f"art-{article}-p1", article, 1, None, "نص"), 1.0, "bm25")


class FakeRetriever:
    """Returns a fixed ranking per question."""

    def __init__(self, rankings: dict[str, list[int]]):
        self.rankings = rankings

    def search(self, query, k=5, **_):
        return [_hit(a) for a in self.rankings[query][:k]]


def test_evaluate_hit_at_k_and_mrr():
    questions = [
        {"question": "a", "expected_articles": [1]},      # rank 1
        {"question": "b", "expected_articles": [2, 9]},   # first correct at rank 2
        {"question": "c", "expected_articles": [3]},      # rank 4
        {"question": "d", "expected_articles": [4]},      # not found
    ]
    retriever = FakeRetriever({"a": [1, 5], "b": [5, 9, 2], "c": [5, 6, 7, 3], "d": [5, 6]})
    res = evaluate(retriever, questions, mode="hybrid")
    assert res["hit@1"] == 0.25
    assert res["hit@3"] == 0.5
    assert res["hit@5"] == 0.75
    assert res["mrr"] == pytest.approx((1 + 1 / 2 + 1 / 4 + 0) / 4)
    assert [f[0] for f in res["failures"]] == ["d"]


def test_search_rejects_unknown_mode(tmp_path):
    build_index([Chunk("art-1-p1", 1, 1, None, "يستحق العامل اجازة سنوية")], tmp_path, embedding_model=None)
    with pytest.raises(ValueError):
        HybridRetriever(tmp_path).search("اجازة", mode="semantic")


def test_dense_mode_falls_back_to_bm25_without_embeddings(tmp_path):
    texts = ["يستحق العامل اجازة سنوية", "ساعات العمل اليومية", "اجور العمل الاضافي"]
    build_index([Chunk(f"art-{i}-p1", i, 1, None, x) for i, x in enumerate(texts, 1)], tmp_path, embedding_model=None)
    hits = HybridRetriever(tmp_path).search("اجازة سنوية", mode="dense")
    assert hits and hits[0].source == "bm25"


def test_weighted_rrf_lets_the_stronger_retriever_win(tmp_path):
    build_index([Chunk(f"art-{i}-p1", i, 1, None, "نص") for i in (1, 2)], tmp_path, embedding_model=None)
    r = HybridRetriever(tmp_path)
    # BM25 ranks article 1 first, dense ranks article 2 first.
    r._bm25_ranking = lambda q, n: [0, 1]
    r._dense_ranking = lambda q, n: [1, 0]
    r.embedder = object()  # pretend embeddings exist so hybrid mode uses both
    assert r.search("x", k=1, dense_weight=1.0)[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert r.search("x", k=1, dense_weight=2.0)[0].chunk.article == 2
    assert r.search("x", k=1, dense_weight=0.5)[0].chunk.article == 1


def _pipeline(rewrite):
    """A RAGPipeline wired to fakes, so no index, model or API key is needed."""
    pipe = RAGPipeline.__new__(RAGPipeline)
    pipe.s = SimpleNamespace(rewrite_dialect_only=True, top_k=5, dense_weight=2.0, rewrite_weight=1.0)
    pipe.rewriter = SimpleNamespace(rewrite=rewrite)
    seen = {}

    def search(question, **kw):
        seen.update(kw)
        return [_hit(59)]

    pipe.retriever = SimpleNamespace(search=search)
    pipe.generator = SimpleNamespace(answer=lambda q, hits: "الجواب [المادة 59]")
    return pipe, seen


def test_failed_rewrite_still_answers_and_is_logged(caplog):
    def broken(_):
        raise TimeoutError("LLM timed out")

    pipe, seen = _pipeline(broken)
    with caplog.at_level(logging.WARNING, logger="rag.pipeline"):
        res = pipe.ask("شو نسبة أجر الساعة الإضافية؟")
    assert res.rewritten is None and seen["extra_queries"] is None
    assert "[المادة 59]" in res.answer
    assert "TimeoutError" in caplog.text


def test_msa_questions_skip_the_rewrite():
    calls = []
    pipe, _ = _pipeline(lambda q: calls.append(q) or "x")
    pipe.ask("ما هي مدة إجازة الأمومة للمرأة العاملة؟")
    assert calls == []
