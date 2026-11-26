"""Query rewriting: turn a dialect/informal question into formal legal Arabic.

Users ask "بقدر المدير يفنشني وأنا بإجازة مرضية؟" but the law says
"لا يجوز لصاحب العمل إنهاء خدمة العامل أثناء إجازته المرضية". Asking the LLM to
restate the question in the law's vocabulary before retrieval closes that gap.

Rewrites are cached on disk so evaluation is reproducible and doesn't spend
API calls twice on the same question.
"""
import json
from collections.abc import Callable
from pathlib import Path

REWRITE_PROMPT = """أعد صياغة سؤال المستخدم التالي بالعربية الفصحى وبمصطلحات قانون العمل الأردني،
ليُستخدم في البحث داخل نصوص القانون.
- حوّل الكلمات العامية إلى المصطلح القانوني (مثلاً: يفنشني ← فصل العامل / إنهاء خدمة العامل، راتب ← أجر، المدير ← صاحب العمل).
- حافظ على المعنى تماماً ولا تضف معلومات أو إجابة.
- اكتب سؤالاً واحداً قصيراً فقط، بدون أي شرح."""


class QueryRewriter:
    def __init__(self, complete: Callable[..., str], cache_path: Path | None = None):
        # `complete` is Generator.complete, so model fallback is shared
        self.complete = complete
        self.cache_path = cache_path
        self.cache: dict[str, str] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        if self.cache_path:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self.cache, ensure_ascii=False, indent=1), encoding="utf-8"
            )

    def rewrite(self, question: str) -> str:
        if question in self.cache:
            return self.cache[question]
        out = self.complete(
            [{"role": "system", "content": REWRITE_PROMPT},
             {"role": "user", "content": question}],
            temperature=0,
        )
        text = out.strip().split("\n")[0].strip()
        rewritten = text or question
        self.cache[question] = rewritten
        self._save()
        return rewritten
