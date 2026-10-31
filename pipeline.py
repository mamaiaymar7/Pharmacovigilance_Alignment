from __future__ import annotations
from dataclasses import dataclass

import numpy as np

from .blocking import blocking_recall, generate_candidates
from .features import FeatureTable, build_feature_table
from .model import Terminology


@dataclass
class Prepared:
    ft: FeatureTable
    blocking_recall: float


def prepare(med: Terminology, sno: Terminology, gold: dict[str, set[str]],
            drug_m: dict[str, set[str]], drug_s: dict[str, set[str]], k_block: int = 50,
            use_hierarchy: bool = False) -> Prepared:
    pts = med.ids({"PT"})
    tgt_ids = sno.ids({"finding", "disorder"})
    cands = generate_candidates(med, sno, pts, tgt_ids, k=k_block, use_hierarchy=use_hierarchy)
    ft = build_feature_table(med, sno, cands, drug_m, drug_s)
    return Prepared(ft, blocking_recall(cands, gold))


def split_gold(gold: dict[str, set[str]], val_fraction: float = 0.5, seed: int = 0):
    srcs = sorted(gold)
    rng = np.random.default_rng(seed)
    rng.shuffle(srcs)
    n = int(len(srcs) * val_fraction)
    val = {s: gold[s] for s in srcs[:n]}
    test = {s: gold[s] for s in srcs[n:]}
    return val, test
