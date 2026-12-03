import numpy as np

from pharmaalign.scoring import decide, normalize_weights, one_to_one, score


def test_blocking_recall_target(prepared):
    assert prepared.blocking_recall >= 0.98


def test_feature_table_shapes(prepared):
    ft = prepared.ft
    n = len(ft)
    assert ft.sem.shape == (n, 3) and ft.lex.shape == (n,) and ft.drug.shape == (n,)
    assert np.all((ft.lex >= 0) & (ft.lex <= 1))
    assert np.all(np.diff(np.unique(ft.src, return_inverse=True)[1]) >= 0)


def test_weights_simplex():
    w = normalize_weights([2, 1, 1, 0])
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all()
    assert abs(normalize_weights([0, 0, 0, 0]).sum() - 1) < 1e-12


def test_masked_drug_weight_is_renormalised(prepared):
    ft = prepared.ft
    s = score(ft, [0.25, 0.25, 0.25, 0.25], k=2)
    assert np.all((s >= -1e-9) & (s <= 1 + 1e-9))
    masked = np.isnan(ft.drug)
    assert masked.any()
    i = np.where(masked)[0][0]
    assert abs(s[i] - (ft.lex[i] + ft.str_[i] + ft.sem[i, 1]) / 3) < 1e-9


def test_decide_keeps_top_candidate_of_every_pt(prepared):
    ft = prepared.ft
    keep = decide(ft, score(ft, [0.4, 0.2, 0.3, 0.1], k=2), tau=0.0)
    assert len(set(ft.src[keep])) == len(set(ft.src))


def test_one_to_one_variant(prepared):
    ft = prepared.ft
    s = score(ft, [0.4, 0.2, 0.3, 0.1], k=2)
    keep = one_to_one(ft, s, decide(ft, s, tau=0.3))
    assert len(set(ft.src[keep])) == keep.sum() == len(set(ft.tgt[keep]))
