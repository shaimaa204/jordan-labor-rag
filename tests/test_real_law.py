"""Regression tests on the real law PDF in data/raw/ (no model download, no API key).

They protect the parts that are easy to break silently: PDF repair, article splitting,
and the link between the evaluation labels and the article numbers.
"""
import json

import pytest

from rag.arabic import normalize
from rag.config import ROOT
from rag.index import build_index
from rag.ingest import load_corpus
from rag.retrieve import HybridRetriever

RAW_DIR = ROOT / "data" / "raw"
QUESTIONS = ROOT / "eval" / "questions.jsonl"
N_ARTICLES = 142  # Labour Law No. 8 of 1996, consolidated text in data/raw/

pytestmark = pytest.mark.skipif(not any(RAW_DIR.glob("*.pdf")), reason="law PDF not in data/raw/")


@pytest.fixture(scope="module")
def chunks():
    return load_corpus(RAW_DIR, max_chars=1500, overlap=200)


@pytest.fixture(scope="module")
def by_article(chunks):
    out: dict[int, str] = {}
    for c in chunks:
        if c.article is not None:
            out[c.article] = out.get(c.article, "") + normalize(c.text)
    return out


def test_every_article_is_found_once_and_in_order(chunks):
    articles = [c.article for c in chunks if c.article is not None and c.part == 1]
    assert articles == list(range(1, N_ARTICLES + 1))
    assert len({c.id for c in chunks}) == len(chunks)


def test_long_articles_are_split_within_limit(chunks):
    assert max(len(c.text) for c in chunks) <= 1500
    assert any(c.part > 1 for c in chunks)


@pytest.mark.parametrize("article, words", [
    (29, "ترك العمل دون اشعار"),
    (59, "العمل الاضافي"),
    (70, "اجازه الامومه"),
])
def test_known_articles_have_their_titles(by_article, article, words):
    # Also checks the PDF repair: reversed lines or broken lam-alef would break these phrases.
    assert words in by_article[article]


def test_eval_labels_point_to_real_articles():
    questions = [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(questions) == 55
    for q in questions:
        assert q["expected_articles"], q["question"]
        assert all(1 <= a <= N_ARTICLES for a in q["expected_articles"]), q["question"]


def test_bm25_finds_articles_in_the_real_law(chunks, tmp_path):
    build_index(chunks, tmp_path, embedding_model=None)
    r = HybridRetriever(tmp_path)
    top = [h.chunk.article for h in r.search("إجازة الأمومة للمرأة العاملة", k=3, mode="bm25")]
    assert 70 in top
    assert r.search("ماذا تنص المادة 59؟", k=1)[0].chunk.article == 59
