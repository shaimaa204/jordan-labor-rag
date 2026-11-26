"""Arabic text normalization and tokenization for keyword search (BM25).

Arabic has many spellings of the same word (أ/إ/آ/ا, ى/ي, ة/ه, diacritics,
tatweel). If we don't unify them, BM25 treats "الأجر" and "الاجر" as
different words and misses matches.
"""
import re

_DIACRITICS = re.compile(r"[ؗ-ًؚ-ْٰ]")
_TATWEEL = "ـ"
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)

# Small stopword list: very common words that carry no meaning for search.
STOPWORDS = {
    "في", "من", "على", "الى", "عن", "ان", "او", "ما", "لا", "هذا", "هذه",
    "ذلك", "التي", "الذي", "الذين", "كان", "كانت", "مع", "اذا", "كل", "اي",
    "هو", "هي", "به", "بها", "له", "لها", "ثم", "قد", "و", "ف", "ب", "ل",
    "هل", "كيف", "متى", "ماذا", "لماذا", "شو", "بدي", "عند", "بين",
}

# Light prefixes (and, the, with-the, for-the ...). We strip at most one,
# and only if a reasonable stem remains.
_PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال", "و")


def to_western_digits(text: str) -> str:
    return text.translate(_ARABIC_INDIC)


def normalize(text: str) -> str:
    """Unify Arabic spelling variants. Used on both documents and queries."""
    text = to_western_digits(text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text


def _light_stem(token: str) -> str:
    for p in _PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 3:
            return token[len(p):]
    return token


def tokenize(text: str) -> list[str]:
    """Normalize -> split -> drop stopwords -> light stemming."""
    tokens = _NON_WORD.sub(" ", normalize(text).lower()).split()
    out = []
    for t in tokens:
        if t in STOPWORDS:
            continue
        t = _light_stem(t)
        if t and t not in STOPWORDS:
            out.append(t)
    return out


# Common Jordanian/Levantine dialect words. Used to decide whether a question
# needs rewriting into formal Arabic (rewriting MSA questions only adds noise).
_DIALECT_MARKERS = re.compile(
    r"(?:^|[\s،؟?])(?:شو|بدي|بدك|بدها|بدهم|بقدر|بقدروا|بتقدر|إمتى|امتى|قديش|هسا|هلأ|مش|ليش|هيك|"
    r"عشان|برا|بضل|بستاهل|بيحقلي|بيحقله|بيحقلها|بشتغل|انصبت|انباعت|يفنشني|فنشوني|جوزي|مرتي|"
    r"راتبي|صرلي|كسرت|نايم|بصير|بيصير|الشغل|شغلي|لازم|مسموحله|مسموحلي|أخوي|اخوي|إشي|اشي)"
    r"(?=$|[\s،؟?])"
)


def looks_dialect(text: str) -> bool:
    return bool(_DIALECT_MARKERS.search(text))
