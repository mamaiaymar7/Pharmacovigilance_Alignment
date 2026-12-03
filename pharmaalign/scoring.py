"""M5/M6 - weighted score with masking of sim_drug, and post-processing (threshold + relative top)."""
from __future__ import annotations
import numpy as np

from .features import FeatureTable

REL_THRESHOLD = 0.9


def normalize_weights(w) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0.0, None)
    s = w.sum()
    return np.full(len(w), 1.0 / len(w)) if s == 0 else w / s


def score(ft: FeatureTable, w, k: int = 2) -> np.ndarray:
    """score = w1*lex + w2*str + w3*sem_k + w4*drug. Where drug is NaN its weight is dropped and the
    remaining three are renormalised for that pair."""
    w = normalize_weights(w)
    comps = np.column_stack([ft.lex, ft.str_, ft.sem[:, ft.hops.index(k)], ft.drug])
    mask = ~np.isnan(comps)
    ww = np.where(mask, w[None, :], 0.0)
    den = ww.sum(axis=1)
    den[den == 0] = 1.0
    return (np.nan_to_num(comps) * ww).sum(axis=1) / den


def _group_max(src_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
    _, starts, counts = np.unique(src_sorted, return_index=True, return_counts=True)
    return np.repeat(np.maximum.reduceat(s, starts), counts)


def decide(ft: FeatureTable, scores: np.ndarray, tau: float, rel: float = REL_THRESHOLD) -> np.ndarray:
    """Keep pairs >= tau that are the top candidate of their PT or within `rel` of it (1:n main setting)."""
    return (scores >= tau) & (scores >= rel * _group_max(ft.src, scores))


def one_to_one(ft: FeatureTable, scores: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Greedy 1:1 variant on score."""
    out = np.zeros_like(keep)
    used_s, used_t = set(), set()
    for i in np.argsort(-scores):
        if keep[i] and ft.src[i] not in used_s and ft.tgt[i] not in used_t:
            out[i] = True
            used_s.add(ft.src[i])
            used_t.add(ft.tgt[i])
    return out
