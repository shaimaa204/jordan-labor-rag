"""Answer generation with an OpenAI-compatible LLM (Groq, Gemini, OpenAI ...)."""
import sys

from openai import NotFoundError, OpenAI

from .retrieve import Hit

SYSTEM_PROMPT = """أنت مساعد متخصص في قانون العمل الأردني.
القواعد:
1. أجب فقط من النصوص القانونية المرفقة في السياق. لا تستخدم معلومات من خارجها.
2. بعد كل معلومة اذكر مصدرها بين قوسين مربعين بالشكل [المادة X].
3. إذا لم يكن الجواب موجوداً في السياق، قل بوضوح: "لم أجد نصاً في المواد المتاحة يجيب على هذا السؤال." ولا تخمّن.
4. أجب بالعربية الفصحى المبسطة، بإيجاز ووضوح، حتى لو كان السؤال باللهجة العامية.
5. لا تقدّم رأياً قانونياً شخصياً؛ اشرح ما يقوله النص فقط."""

DISCLAIMER = "⚠️ هذه المعلومات للتوعية فقط ولا تُعد استشارة قانونية."


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for h in hits:
        c = h.chunk
        header = f"[{c.label}]" + (f" — {c.chapter}" if c.chapter else "")
        blocks.append(f"{header}\n{c.text}")
    return "\n\n---\n\n".join(blocks)


class Generator:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.1):
        if not api_key:
            raise RuntimeError("LLM_API_KEY is missing. Copy .env.example to .env and add your key.")
        self.client = OpenAI(base_url=base_url, api_key=api_key, max_retries=6)
        self.model = model
        self.temperature = temperature

    def pick_available_model(self) -> str:
        """Providers retire models often. Choose the best chat model this key can use."""
        skip = ("whisper", "guard", "tts", "orpheus", "embed", "compound", "distil")
        ids = [m.id for m in self.client.models.list().data
               if not any(s in m.id.lower() for s in skip)]
        if not ids:
            raise RuntimeError("No chat models are available for this API key.")
        preferred = ("gpt-oss-120b", "llama-4-maverick", "70b", "qwen3-32b",
                     "llama-4-scout", "kimi-k2", "gpt-oss-20b")
        for pattern in preferred:
            for model_id in sorted(ids):
                if pattern in model_id.lower():
                    return model_id
        return sorted(ids)[0]

    def complete(self, messages: list[dict], temperature: float | None = None) -> str:
        """One chat call. If the configured model was retired, switch to an available one."""
        t = self.temperature if temperature is None else temperature
        try:
            resp = self.client.chat.completions.create(
                model=self.model, temperature=t, messages=messages)
        except NotFoundError:
            old, self.model = self.model, self.pick_available_model()
            print(f"[info] Model '{old}' is not available. Using '{self.model}' instead. "
                  f"Put LLM_MODEL={self.model} in .env to skip this check.", file=sys.stderr)
            resp = self.client.chat.completions.create(
                model=self.model, temperature=t, messages=messages)
        return (resp.choices[0].message.content or "").strip()

    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "لم أجد نصاً في المواد المتاحة يجيب على هذا السؤال."
        user_msg = f"السياق (نصوص من قانون العمل الأردني):\n\n{build_context(hits)}\n\nالسؤال: {question}"
        return self.complete([
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ])
