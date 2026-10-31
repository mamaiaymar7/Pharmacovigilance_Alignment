from __future__ import annotations
import numpy as np

from .features import FeatureTable


def prf(pred: set[tuple[str, str]], gold: set[tuple[str, str]]) -> tuple[float, float, float]:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def gold_pairs(gold: dict[str, set[str]]) -> set[tuple[str, str]]:
    return {(s, t) for s, ts in gold.items() for t in ts}


def pred_pairs(ft: FeatureTable, keep: np.ndarray) -> set[tuple[str, str]]:
    return {(a, b) for a, b, k in zip(ft.src, ft.tgt, keep) if k}


def hits_and_mrr(ft: FeatureTable, scores: np.ndarray, gold: dict[str, set[str]], ks=(1, 5)):
    """Hits@k and MRR per PT (PTs with a reference only)."""
    by_src: dict[str, list[tuple[float, str]]] = {}
    for s, t, sc in zip(ft.src, ft.tgt, scores):
        by_src.setdefault(s, []).append((sc, t))
    hits = {k: 0 for k in ks}
    rr, n = 0.0, 0
    for s, g in gold.items():
        n += 1
        ranked = [t for _, t in sorted(by_src.get(s, []), key=lambda x: -x[0])]
        pos = next((i + 1 for i, t in enumerate(ranked) if t in g), None)
        if pos:
            rr += 1.0 / pos
            for k in ks:
                hits[k] += pos <= k
    return {f"hits@{k}": hits[k] / n for k in ks} | {"mrr": rr / n}


def cluster_bootstrap_f1(ft: FeatureTable, keep: np.ndarray, gold: dict[str, set[str]],
                         n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Cluster bootstrap over PTs (the PT is the sampling unit). Returns (F1, low, high) at 95%."""
    srcs = sorted(gold)
    pg = gold_pairs(gold)
    pp = pred_pairs(ft, keep)
    tp = {s: 0 for s in srcs}; npred = {s: 0 for s in srcs}; ng = {s: len(gold[s]) for s in srcs}
    for a, b in pp:
        if a in npred:
            npred[a] += 1
            tp[a] += (a, b) in pg
    arr = np.array([[tp[s], npred[s], ng[s]] for s in srcs], dtype=float)
    f1 = lambda x: 2 * x[:, 0].sum() / max(x[:, 1].sum() + x[:, 2].sum(), 1.0)
    rng = np.random.default_rng(seed)
    boots = [f1(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(n_boot)]
    return f1(arr), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
