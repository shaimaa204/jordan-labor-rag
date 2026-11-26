"""Web demo (Gradio). Run: python app.py  then open http://127.0.0.1:7860"""
import gradio as gr

from rag.pipeline import RAGPipeline

pipe = RAGPipeline()

EXAMPLES = [
    "كم مدة الإجازة السنوية للعامل؟",
    "هل يحق لصاحب العمل فصل العاملة أثناء إجازة الأمومة؟",
    "ما هي ساعات العمل القانونية في الأسبوع؟",
    "شو بصير إذا اشتغلت ساعات إضافية؟",
]

CSS = ".rtl, .rtl * {direction: rtl; text-align: right;}"


def respond(question: str, mode: str):
    if not question.strip():
        return "", ""
    res = pipe.ask(question, mode=mode)
    sources = "\n\n".join(
        f"**{h.chunk.label}**" + (f" — {h.chunk.chapter}" if h.chunk.chapter else "")
        + f"  `({h.source})`\n\n> {h.chunk.text[:600]}"
        for h in res.hits
    )
    stats = "\n\n---\n"
    if res.rewritten:
        stats += f"🔎 السؤال بعد إعادة الصياغة: {res.rewritten}\n\n"
    stats += (f"إعادة الصياغة: {res.rewrite_ms:.0f}ms · الاسترجاع: {res.retrieval_ms:.0f}ms · "
              f"التوليد: {res.generation_ms:.0f}ms")
    return res.answer + stats, sources


with gr.Blocks(title="مساعد قانون العمل الأردني", css=CSS) as demo:
    gr.Markdown("# ⚖️ مساعد قانون العمل الأردني\nاسأل بالعربي (فصحى أو عامية) وبتجيك الإجابة مع رقم المادة.",
                elem_classes="rtl")
    with gr.Row():
        q = gr.Textbox(label="سؤالك", lines=2, rtl=True, scale=4)
        mode = gr.Radio(["hybrid", "bm25", "dense"], value="hybrid", label="طريقة البحث", scale=1)
    btn = gr.Button("اسأل", variant="primary")
    answer = gr.Markdown(elem_classes="rtl")
    with gr.Accordion("المواد المسترجعة", open=False):
        sources = gr.Markdown(elem_classes="rtl")
    gr.Examples(EXAMPLES, inputs=q)
    btn.click(respond, [q, mode], [answer, sources])
    q.submit(respond, [q, mode], [answer, sources])

if __name__ == "__main__":
    demo.launch()
