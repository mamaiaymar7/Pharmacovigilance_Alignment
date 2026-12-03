"""M4 - the four similarity components for every candidate pair, computed once and cached."""
from __future__ import annotations
from dataclasses import dataclass
import math

import numpy as np

from .graphsage import embed_pair
from .model import Terminology
from .text import name_sim

MIN_DRUGS = 3
ANCHOR_THRESHOLD = 0.6


def sim_lex(src: Terminology, tgt: Terminology, m: str, s: str) -> float:
    """Max over labels and synonyms (swap name_sim for SapBERT cosine + Jaccard in the real system)."""
    return max(name_sim(a, b) for a in src.names(m) for b in tgt.names(s))


def sim_str(src: Terminology, tgt: Terminology, m: str, s: str, depth: int = 2) -> float:
    """Context similarity: ancestors matched through lexical anchors (symmetric best-match average)."""
    am = [src.concepts[x].label for x in src.ancestors(m, depth)]
    at = [tgt.concepts[x].label for x in tgt.ancestors(s, depth)]
    if not am or not at:
        return 0.0
    def side(a, b):
        best = [max(name_sim(x, y) for y in b) for x in a]
        return sum(v for v in best if v >= ANCHOR_THRESHOLD) / len(a)
    return 0.5 * (side(am, at) + side(at, am))


def idf_vectors(edges: dict[str, set[str]], n_concepts: int) -> dict[str, dict[str, float]]:
    """IDF weight per drug = log((N+1)/(df+1)) + 1, where df = number of concepts the drug is attached to."""
    df: dict[str, int] = {}
    for drugs in edges.values():
        for d in drugs:
            df[d] = df.get(d, 0) + 1
    return {c: {d: math.log((n_concepts + 1) / (df[d] + 1)) + 1.0 for d in drugs} for c, drugs in edges.items()}


def sim_drug(vm: dict[str, float] | None, vs: dict[str, float] | None) -> float:
    """Cosine of IDF-weighted drug vectors; NaN (masked) if either concept has fewer than 3 drugs."""
    if not vm or not vs or len(vm) < MIN_DRUGS or len(vs) < MIN_DRUGS:
        return float("nan")
    dot = sum(w * vs[d] for d, w in vm.items() if d in vs)
    nm = math.sqrt(sum(w * w for w in vm.values()))
    ns = math.sqrt(sum(w * w for w in vs.values()))
    return dot / (nm * ns) if nm and ns else 0.0


@dataclass
class FeatureTable:
    src: np.ndarray        # (n,) MedDRA ids, sorted by src
    tgt: np.ndarray        # (n,) SNOMED ids
    lex: np.ndarray        # (n,)
    str_: np.ndarray       # (n,)
    sem: np.ndarray        # (n, len(hops)) one column per k
    drug: np.ndarray       # (n,) NaN when masked
    hops: tuple[int, ...] = (1, 2, 3)

    def __len__(self) -> int:
        return len(self.src)


def build_feature_table(src: Terminology, tgt: Terminology, cands: dict[str, list[str]],
                        drug_src: dict[str, set[str]], drug_tgt: dict[str, set[str]],
                        hops=(1, 2, 3), dim: int = 64) -> FeatureTable:
    src_ids = sorted(cands)
    tgt_ids = sorted({t for v in cands.values() for t in v})
    es, et = embed_pair(src, tgt, src_ids, tgt_ids, hops=hops, dim=dim)
    ps = {c: i for i, c in enumerate(src_ids)}
    pt = {c: i for i, c in enumerate(tgt_ids)}
    vs = idf_vectors(drug_src, len(src))
    vt = idf_vectors(drug_tgt, len(tgt))
    rows = []
    for m in src_ids:
        for s in cands[m]:
            sem = [max(0.0, float(es[k][ps[m]] @ et[k][pt[s]])) for k in hops]
            rows.append((m, s, sim_lex(src, tgt, m, s), sim_str(src, tgt, m, s), sem,
                         sim_drug(vs.get(m), vt.get(s))))
    return FeatureTable(
        src=np.array([r[0] for r in rows]), tgt=np.array([r[1] for r in rows]),
        lex=np.array([r[2] for r in rows]), str_=np.array([r[3] for r in rows]),
        sem=np.array([r[4] for r in rows]), drug=np.array([r[5] for r in rows]), hops=tuple(hops))
