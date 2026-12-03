"""M1 - candidate generation: char n-gram TF-IDF top-k (add SapBERT/FAISS neighbours for the full system)."""
from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .model import Terminology
from .text import name_sim, normalize


def _doc(t: Terminology, cid: str) -> str:
    return " | ".join(normalize(n) for n in t.names(cid))


def _anc_labels(t: Terminology, cid: str) -> list[str]:
    return [t.concepts[a].label for a in t.ancestors(cid, 2)]


def hierarchy_compatible(src: Terminology, tgt: Terminology, m: str, tgt_ids: list[str],
                         anc_cache: dict[str, list[str]], threshold: float = 0.5) -> list[str]:
    """Toy-scale version of M1(c): targets whose ancestors look like the PT's ancestors (e.g. SOC <-> top-level
    group). On real data replace by the SOC -> SNOMED top-level table learned on the training seeds."""
    am = _anc_labels(src, m)
    out = []
    for s in tgt_ids:
        at = anc_cache.setdefault(s, _anc_labels(tgt, s))
        if any(name_sim(x, y) >= threshold for x in am for y in at):
            out.append(s)
    return out


def generate_candidates(src: Terminology, tgt: Terminology, src_ids: list[str], tgt_ids: list[str],
                        k: int = 50, use_hierarchy: bool = False) -> dict[str, list[str]]:
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
    docs_s = [_doc(src, i) for i in src_ids]
    docs_t = [_doc(tgt, i) for i in tgt_ids]
    vec.fit(docs_s + docs_t)
    xs, xt = vec.transform(docs_s), vec.transform(docs_t)
    out: dict[str, list[str]] = {}
    kk = min(k, len(tgt_ids))
    for start in range(0, len(src_ids), 512):
        sims = (xs[start:start + 512] @ xt.T).toarray()
        top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        for row, idx in enumerate(top):
            idx = idx[np.argsort(-sims[row, idx])]
            out[src_ids[start + row]] = [tgt_ids[j] for j in idx]
    if use_hierarchy:
        cache: dict[str, list[str]] = {}
        for m in src_ids:
            extra = hierarchy_compatible(src, tgt, m, tgt_ids, cache)
            out[m] = list(dict.fromkeys(out[m] + extra))
    return out


def blocking_recall(cands: dict[str, list[str]], gold: dict[str, set[str]]) -> float:
    """Share of gold pairs that survive blocking: upper bound for every downstream component."""
    total = sum(len(v) for v in gold.values())
    hit = sum(len(set(cands.get(s, [])) & g) for s, g in gold.items())
    return hit / total if total else 0.0
