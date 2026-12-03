"""Light-weight, parameter-free stand-in for the M3 encoder (mean-aggregation message passing).

It is used ONLY to test the pipeline plumbing (hops k in {1,2,3}, cosine, caching). Plug in your trained
NumPy / PyTorch-Geometric GraphSAGE embeddings with the same shape {k: (n_nodes, d)} for real experiments.
"""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .model import Terminology
from .text import normalize


def lexical_features(texts_a: list[str], texts_b: list[str], dim: int = 64, seed: int = 0):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), sublinear_tf=True)
    x = vec.fit_transform(texts_a + texts_b)
    d = max(2, min(dim, x.shape[1] - 1, x.shape[0] - 1))
    z = TruncatedSVD(n_components=d, random_state=seed).fit_transform(x)
    z /= np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
    return z[: len(texts_a)], z[len(texts_a):]


def adjacency(t: Terminology, ids: list[str]) -> sp.csr_matrix:
    pos = {c: i for i, c in enumerate(ids)}
    rows, cols = [], []
    for c in ids:
        for p in t.concepts[c].parents:
            if p in pos:
                rows += [pos[c], pos[p]]
                cols += [pos[p], pos[c]]
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(ids), len(ids)))
    a.data[:] = 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    return sp.diags(1.0 / deg) @ a


def propagate(h0: np.ndarray, a_norm: sp.csr_matrix, hops=(1, 2, 3), self_weight: float = 0.5) -> dict[int, np.ndarray]:
    out, h = {}, h0
    for step in range(1, max(hops) + 1):
        h = self_weight * h + (1 - self_weight) * (a_norm @ h)
        h = h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
        if step in hops:
            out[step] = h
    return out


def embed_pair(src: Terminology, tgt: Terminology, src_ids: list[str], tgt_ids: list[str],
               hops=(1, 2, 3), dim: int = 64) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    ta = [" | ".join(normalize(n) for n in src.names(i)) for i in src_ids]
    tb = [" | ".join(normalize(n) for n in tgt.names(i)) for i in tgt_ids]
    za, zb = lexical_features(ta, tb, dim=dim)
    return (propagate(za, adjacency(src, src_ids), hops), propagate(zb, adjacency(tgt, tgt_ids), hops))
