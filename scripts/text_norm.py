"""Turkish text normalisation for keyword search (BM25).

Turkish is agglutinative: "ücret", "ücreti", "ücretleri" and "ücretlerinden" share one root.
Instead of a full stemmer such as Zemberek, words are cut to their first 5 letters ("F5
stemming"). Can et al. (2008) found this to be close to a proper stemmer for Turkish
retrieval, and it adds no dependency.
"""

from __future__ import annotations

import re

PREFIX_LEN = 5

# str.lower() gets the Turkish I/İ pair wrong ("I" -> "i", "İ" -> "i̇")
_TR_LOWER = str.maketrans({"I": "ı", "İ": "i"})
# Users may type without Turkish letters ("ucret", "kredi karti")
_ASCII = str.maketrans("ıöüşçğâîû", "iouscgaiu")

# Numbers stay whole ("%15", "8.300", "1,14"); they matter in fee questions
_TOKEN = re.compile(r"%?\d+(?:[.,]\d+)*|[a-z]+")

STOPWORDS = {
    "ve", "ile", "bir", "bu", "su", "o", "da", "de", "ki", "mi", "mu", "icin", "gibi",
    "veya", "ya", "ne", "nedir", "nasil", "hangi", "olan", "olarak", "olup", "ise",
    "her", "en", "daha", "cok", "kadar", "var", "yok", "midir", "musunuz",
}


def fold(text: str) -> str:
    """Lower-cases the text and maps Turkish letters to ASCII."""
    return text.translate(_TR_LOWER).lower().translate(_ASCII)


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN.findall(fold(text)):
        if tok[0].isdigit() or tok[0] == "%":
            tokens.append(tok)
        elif len(tok) > 1 and tok not in STOPWORDS:
            tokens.append(tok[:PREFIX_LEN])
    return tokens
