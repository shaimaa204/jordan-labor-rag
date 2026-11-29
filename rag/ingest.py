"""Load the law (PDF or TXT) and split it into one chunk per article (مادة).

Why split by article and not by fixed size? Each article is a self-contained
legal rule, and users (and our citations) refer to articles by number.
Very long articles are split further into overlapping parts.
"""
import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from .arabic import to_western_digits

# Matches heading LINES like: "المادة 12" / "المادة (12)" / "مادة رقم 12 -" / ") المادة12 ("
# The whole line must be the heading, so in-text references such as
# "المادة (5) من هذا القانون" at the start of a wrapped line are not split on.
ARTICLE_RE = re.compile(
    r"^[ \t()]*(?:ال)?مادة[ \t]*(?:رقم[ \t]*)?[(\[]?[ \t]*(\d{1,3})[ \t]*[)\](]?[ \t()\-–:.]*$",
    re.MULTILINE,
)
# Arabic PDFs often store lam-alef as one ligature glyph. NFKC decomposes it in
# visual order ("ال" instead of "لا"), so we map these glyphs ourselves first.
_LAM_ALEF = {"ﻻ": "لا", "ﻼ": "لا", "ﻷ": "لأ", "ﻸ": "لأ",
             "ﻹ": "لإ", "ﻺ": "لإ", "ﻵ": "لآ", "ﻶ": "لآ"}
_AR_WORD = re.compile(r"[؀-ۿ]+")
# Matches chapter headings like "الفصل الثالث" (kept as metadata)
CHAPTER_RE = re.compile(r"^\s*(الفصل\s+[^\n]{1,60})$", re.MULTILINE)


@dataclass
class Chunk:
    id: str
    article: int | None  # None for the preamble (text before article 1)
    part: int
    chapter: str | None
    text: str

    @property
    def label(self) -> str:
        if self.article is None:
            return "مقدمة القانون"
        return f"المادة {self.article}" + (f" (جزء {self.part})" if self.part > 1 else "")


def fix_arabic_pdf_text(text: str) -> str:
    """Repair common Arabic PDF extraction problems.

    1. Presentation-form glyphs (ﺳ ﺔ ﻻ ...) -> normal letters.
    2. Some lines come out in visual order (words reversed). We detect them with
       word-bigram statistics from the document itself: "صاحب العمل" appears far
       more often than "العمل صاحب", so a line full of backwards bigrams is flipped.
    """
    for glyph, letters in _LAM_ALEF.items():
        text = text.replace(glyph, letters)
    text = unicodedata.normalize("NFKC", text).replace("◌", "")

    lines = text.split("\n")
    bigrams: Counter = Counter()
    for line in lines:
        w = _AR_WORD.findall(line)
        bigrams.update(pairwise(w))

    def direction(words: list[str]) -> int:
        return sum(bigrams[(a, b)] - bigrams[(b, a)] for a, b in pairwise(words))

    fixed = []
    for line in lines:
        words = _AR_WORD.findall(line)
        if len(words) >= 4 and direction(words) < -2:
            line = " ".join(reversed(line.split()))
        fixed.append(line)
    return "\n".join(fixed)


def load_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        import pymupdf

        with pymupdf.open(path) as doc:
            return fix_arabic_pdf_text("\n".join(page.get_text() for page in doc))
    return path.read_text(encoding="utf-8")


def clean_text(text: str) -> str:
    text = to_western_digits(text)
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """Split on sentence/line boundaries, keeping some overlap for context."""
    if len(text) <= max_chars:
        return [text]
    pieces = re.split(r"(?<=[.؛:\n])\s*", text)
    parts, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) > max_chars:
            parts.append(current.strip())
            current = current[-overlap:]  # carry the tail into the next part
        current += piece + " "
    if current.strip():
        parts.append(current.strip())
    return parts


def split_into_articles(text: str, max_chars: int = 1500, overlap: int = 200) -> list[Chunk]:
    text = clean_text(text)
    # Keep only headings whose numbers increase. A reference like "(المادة 17) من
    # هذا القانون" can land alone on its own line inside article 31; since 17 < 31
    # we know it is not a real heading.
    matches, last = [], 0
    for m in ARTICLE_RE.finditer(text):
        if int(m.group(1)) > last:
            matches.append(m)
            last = int(m.group(1))
    chapters = [(m.start(), m.group(1).strip()) for m in CHAPTER_RE.finditer(text)]

    def chapter_at(pos: int) -> str | None:
        current = None
        for start, name in chapters:
            if start <= pos:
                current = name
        return current

    chunks: list[Chunk] = []
    if not matches:
        raise ValueError(
            "No articles found. Check that the text contains headings like 'المادة 1'. "
            "If the PDF text looks reversed or garbled, save it as .txt instead."
        )

    preamble = text[: matches[0].start()].strip()
    if len(preamble) > 50:
        chunks.append(Chunk("preamble", None, 1, None, preamble))

    seen: dict[int, int] = {}
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.start():end].strip()
        # Remove a trailing chapter heading that belongs to the next article
        body = CHAPTER_RE.sub("", body).strip()
        num = int(m.group(1))
        # Some laws have amended articles with repeated numbers; keep them unique
        seen[num] = seen.get(num, 0) + 1
        suffix = "" if seen[num] == 1 else f"-v{seen[num]}"
        for p, part_text in enumerate(_split_long(body, max_chars, overlap), start=1):
            chunks.append(
                Chunk(f"art-{num}{suffix}-p{p}", num, p, chapter_at(m.start()), part_text)
            )
    return chunks


def load_corpus(raw_dir: Path, max_chars: int, overlap: int) -> list[Chunk]:
    files = sorted(p for p in raw_dir.iterdir() if p.suffix.lower() in {".pdf", ".txt"})
    if not files:
        raise FileNotFoundError(f"Put the law file (.pdf or .txt) inside {raw_dir}")
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(split_into_articles(load_text(f), max_chars, overlap))
    return chunks


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for c in chunks:
            fh.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as fh:
        return [Chunk(**json.loads(line)) for line in fh if line.strip()]
