"""Light Arabic text normalization shared by training and prediction."""

import re
import unicodedata

# Harakat, tanween, shadda, sukun, superscript alef and Quranic marks.
_DIACRITICS = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_LETTER_VARIANTS = {
    "\u0622": "\u0627",  # alef with madda -> alef
    "\u0623": "\u0627",  # alef with hamza above -> alef
    "\u0625": "\u0627",  # alef with hamza below -> alef
    "\u0649": "\u064A",  # alef maqsura -> ya
}


def normalize_arabic(text: str) -> str:
    """Strip Arabic diacritics and unify the common alef and ya variants.

    Book reviews come from many different writers, so the same word shows up
    spelled with and without hamza or with a final alef maqsura. Folding those
    forms together keeps one word from being split across several features, and
    dropping the diacritics removes marks that carry no sentiment here.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text)
    text = text.replace(_TATWEEL, "")
    for source, replacement in _LETTER_VARIANTS.items():
        text = text.replace(source, replacement)
    return re.sub(r"\s+", " ", text).strip()


def normalize_documents(documents) -> list[str]:
    """Apply :func:`normalize_arabic` to every document of an iterable."""
    return [normalize_arabic(document) for document in documents]
