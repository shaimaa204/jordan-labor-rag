"""Web demo (Gradio). Run locally: python app.py  then open http://127.0.0.1:7860
Also runs as a Hugging Face Space (see scripts/deploy_space.py).
"""
import gradio as gr

from rag.config import settings

# On a fresh machine / Space the index doesn't exist yet: build it once at startup.
if not (settings.index_dir / "chunks.jsonl").exists():
    from rag.index import build_index
    from rag.ingest import load_corpus

    print("Building index (first start)...")
    chunks = load_corpus(settings.raw_dir, settings.max_chunk_chars, settings.chunk_overlap_chars)
    build_index(chunks, settings.index_dir, settings.embedding_model)

from rag.pipeline import RAGPipeline  # noqa: E402

pipe = RAGPipeline()

GITHUB_URL = "https://github.com/shaimaa204/jordan-labor-rag"

EXAMPLES = [
    "كم مدة الإجازة السنوية للعامل؟",
    "هل يحق لصاحب العمل فصل العاملة أثناء إجازة الأمومة؟",
    "شو نسبة أجر الساعة الإضافية؟",
    "بقدر المدير يفنشني وأنا بإجازة مرضية؟",
    "قديش لازم أعطي إشعار قبل ما أستقيل؟",
]

CSS = ".rtl, .rtl * {direction: rtl; text-align: right;}"


def respond(question: str):
    if not question or not question.strip():
        return "", ""
    try:
        res = pipe.ask(question)
    except Exception as e:  # show a friendly message instead of a crash
        return f"حدث خطأ أثناء معالجة السؤال: {type(e).__name__}", ""
    sources = "\n\n".join(
        f"**{h.chunk.label}**" + (f" — {h.chunk.chapter}" if h.chunk.chapter else "")
        + f"  `({h.source})`\n\n> " + h.chunk.text[:600].replace("\n", " ")
        for h in res.hits
    )
    stats = "\n\n---\n"
    if res.rewritten:
        stats += f"🔎 السؤال بعد إعادة الصياغة: {res.rewritten}\n\n"
    stats += (f"إعادة الصياغة: {res.rewrite_ms:.0f}ms · الاسترجاع: {res.retrieval_ms:.0f}ms · "
              f"التوليد: {res.generation_ms:.0f}ms")
    return res.answer + stats, sources


with gr.Blocks(title="مساعد قانون العمل الأردني") as demo:
    gr.Markdown(
        "# ⚖️ مساعد قانون العمل الأردني\n"
        "اسأل بالعربي (فصحى أو عامية أردنية) وبتجيك الإجابة مع رقم المادة من القانون.\n\n"
        f"Arabic RAG over the Jordanian Labor Law · [Code & evaluation on GitHub]({GITHUB_URL})",
        elem_classes="rtl",
    )
    q = gr.Textbox(label="سؤالك", lines=2, rtl=True, placeholder="مثلاً: كم مدة إجازة الأمومة؟")
    btn = gr.Button("اسأل", variant="primary")
    answer = gr.Markdown(elem_classes="rtl")
    with gr.Accordion("المواد المسترجعة", open=False):
        sources = gr.Markdown(elem_classes="rtl")
    gr.Examples(EXAMPLES, inputs=q)
    btn.click(respond, q, [answer, sources])
    q.submit(respond, q, [answer, sources])

if __name__ == "__main__":
    demo.launch(css=CSS)
