"""Unit tests. The sample text below is invented test data, NOT the real law."""
from rag.arabic import normalize, tokenize
from rag.index import build_index
from rag.ingest import split_into_articles
from rag.retrieve import HybridRetriever

SAMPLE = """نص تجريبي للاختبار فقط وليس نص القانون الحقيقي.
الفصل الأول
المادة (١)
يسمى هذا النص نصاً تجريبياً لأغراض الاختبار.
المادة 2
يستحق العامل إجازة سنوية بأجر كامل.
الفصل الثاني
مادة رقم 3 -
لا يجوز تشغيل العامل ساعات إضافية دون موافقته، ويتقاضى أجراً إضافياً عنها.
المادة ٤
تستحق العاملة إجازة أمومة بأجر كامل قبل الوضع وبعده.
"""


def test_normalize_unifies_spellings():
    assert normalize("الأُجْرة") == normalize("الاجره")
    assert normalize("المادة ١٢") == "الماده 12"


def test_tokenize_strips_prefix_and_stopwords():
    toks = tokenize("في الإجازة والأجر")
    assert "في" not in toks
    assert "اجازه" in toks and "اجر" in toks


def test_split_into_articles():
    chunks = split_into_articles(SAMPLE)
    arts = [c.article for c in chunks if c.article]
    assert arts == [1, 2, 3, 4]
    by_art = {c.article: c for c in chunks}
    assert by_art[1].chapter == "الفصل الأول"
    assert by_art[3].chapter == "الفصل الثاني"
    assert "الفصل الثاني" not in by_art[2].text  # heading not glued to previous article


def test_pdf_style_headings_and_references():
    text = ") المادة1\n (\nنص المادة الأولى.\n) المادة2\n (\nكما ورد في\n) المادة1\n. ( من هذا القانون"
    chunks = split_into_articles(text)
    assert [c.article for c in chunks] == [1, 2]  # the in-text reference is not a heading


def test_fix_arabic_pdf_text():
    from rag.ingest import fix_arabic_pdf_text

    assert fix_arabic_pdf_text("ﻻ يجوز") == "لا يجوز"  # lam-alef ligature
    doc = "\n".join(["صاحب العمل ملزم بدفع الأجر"] * 5 + ["الأجر بدفع ملزم العمل صاحب"])
    assert fix_arabic_pdf_text(doc).split("\n")[-1] == "صاحب العمل ملزم بدفع الأجر"


def test_long_article_is_split():
    long = "المادة 1\n" + ("جملة طويلة عن حقوق العامل. " * 200)
    chunks = split_into_articles(long, max_chars=500, overlap=50)
    assert len(chunks) > 1 and all(c.article == 1 for c in chunks)


def test_bm25_retrieval(tmp_path):
    build_index(split_into_articles(SAMPLE), tmp_path, embedding_model=None)
    r = HybridRetriever(tmp_path)
    assert not r.has_dense
    assert r.search("إجازة الأمومة للعاملة", k=1)[0].chunk.article == 4
    assert r.search("شو بصير بالساعات الإضافية", k=1)[0].chunk.article == 3
    # explicit article reference is boosted to the top
    top = r.search("شو بتقول المادة 2؟", k=1, mode="hybrid")[0]
    assert top.chunk.article == 2 and "article-ref" in top.source


def test_multi_query_search_uses_rewrite(tmp_path):
    build_index(split_into_articles(SAMPLE), tmp_path, embedding_model=None)
    r = HybridRetriever(tmp_path)
    q = "بقدر آخذ عطلة بعد الولادة؟"  # dialect, little word overlap
    top = r.search(q, k=1, extra_queries=["إجازة الأمومة للعاملة بعد الوضع"])[0]
    assert top.chunk.article == 4


def test_rewriter_caches(tmp_path):
    from rag.rewrite import QueryRewriter

    calls = []

    def fake_complete(messages, temperature=None):
        calls.append(messages)
        return "هل يجوز فصل العامل أثناء الإجازة المرضية؟\nشرح زائد"

    rw = QueryRewriter(fake_complete, tmp_path / "cache.json")
    assert rw.rewrite("بقدر يفنشني؟") == "هل يجوز فصل العامل أثناء الإجازة المرضية؟"
    rw2 = QueryRewriter(fake_complete, tmp_path / "cache.json")
    rw2.rewrite("بقدر يفنشني؟")
    assert len(calls) == 1  # second call served from disk cache


def test_looks_dialect():
    from rag.arabic import looks_dialect

    assert looks_dialect("بقدر المدير يفنشني وأنا بإجازة مرضية؟")
    assert looks_dialect("شو نسبة أجر الساعة الإضافية؟")
    assert not looks_dialect("ما هي مدة إجازة الأمومة للمرأة العاملة؟")
