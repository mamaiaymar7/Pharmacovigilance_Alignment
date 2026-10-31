from __future__ import annotations
import re
import unicodedata

_TAG = re.compile(r"\s*\((finding|disorder|situation|procedure|morphologic abnormality|event)\)\s*$", re.I)


def normalize(s: str) -> str:
    s = _TAG.sub("", s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    # fold British / American spelling (diarrhoea/diarrhea, oedema/edema, anaemia/anemia)
    return s.replace("oe", "e").replace("ae", "e")


def tokens(s: str) -> set[str]:
    return set(normalize(s).split())


def _trigrams(s: str) -> set[str]:
    s = f"  {normalize(s)} "
    return {s[i:i + 3] for i in range(len(s) - 2)}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def name_sim(a: str, b: str) -> float:
    """max(token Jaccard, character-trigram Dice) on normalized names, in [0, 1]."""
    ta, tb = _trigrams(a), _trigrams(b)
    dice = 2 * len(ta & tb) / (len(ta) + len(tb)) if ta and tb else 0.0
    return max(jaccard(tokens(a), tokens(b)), dice)
