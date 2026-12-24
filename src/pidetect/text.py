"""Text clean-up applied identically before training and before every prediction."""

import re
import unicodedata

_SPACE = re.compile(r"\s+")
_GAP_IN_WORD = re.compile(r"(?<=\S) (?=\S)")


def _join_spaced_letters(text: str) -> str:
    """Turn 'i g n o r e   t h i s' back into words. Ordinary text is left alone."""
    parts = text.split()
    if len(parts) < 8 or sum(len(p) == 1 for p in parts) / len(parts) < 0.8:
        return text
    return _GAP_IN_WORD.sub("", text)


def normalise(text: str) -> str:
    """Undo cheap disguises: full-width letters, zero-width characters, odd spacing."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return _SPACE.sub(" ", _join_spaced_letters(text)).strip().lower()
