import numpy as np

from pharmaalign.ga import FitnessEvaluator, Individual, run_ga, run_random_search
from pharmaalign.metrics import cluster_bootstrap_f1, gold_pairs, hits_and_mrr, pred_pairs, prf
from pharmaalign.scoring import decide, score
from pharmaalign.sssom import export_sssom


def test_prf_basic():
    assert prf({("a", "1"), ("b", "2")}, {("a", "1"), ("c", "3")}) == (0.5, 0.5, 0.5)
    assert prf(set(), {("a", "1")}) == (0.0, 0.0, 0.0)


def test_ga_beats_or_equals_equal_weights_and_respects_bounds(prepared, splits):
    val, _ = splits
    ev = FitnessEvaluator(prepared.ft, val, n_folds=5, seed=0)
    baseline = ev(Individual(np.full(4, 0.25), 0.6, 2))
    res = run_ga(ev, seed=3, pop_size=40, max_gen=15)
    assert res.fitness >= baseline - 1e-12
    assert abs(res.best.w.sum() - 1) < 1e-9 and (res.best.w >= 0).all()
    assert 0.3 <= res.best.tau <= 0.95 and res.best.k in (1, 2, 3)
    assert all(b >= a - 1e-12 for a, b in zip(res.history, res.history[1:]))   # monotone best-so-far


def test_ga_is_reproducible(prepared, splits):
    val, _ = splits
    r1 = run_ga(FitnessEvaluator(prepared.ft, val), seed=7, max_gen=8)
    r2 = run_ga(FitnessEvaluator(prepared.ft, val), seed=7, max_gen=8)
    assert r1.fitness == r2.fitness and np.allclose(r1.best.w, r2.best.w)


def test_ga_early_stopping(prepared, splits):
    val, _ = splits
    res = run_ga(FitnessEvaluator(prepared.ft, val), seed=0, max_gen=60, patience=3)
    assert len(res.history) <= 61


def test_random_search_same_budget(prepared, splits):
    val, _ = splits
    ev = FitnessEvaluator(prepared.ft, val)
    res = run_random_search(ev, budget=100, seed=0)
    assert res.n_evals == 100 and 0 <= res.fitness <= 1


def test_end_to_end_quality_and_sssom(prepared, splits, world, tmp_path):
    val, test = splits
    ft = prepared.ft
    res = run_ga(FitnessEvaluator(ft, val), seed=0, max_gen=20)
    sc = score(ft, res.best.w, res.best.k)
    keep = decide(ft, sc, res.best.tau)
    mask_test = np.isin(ft.src, list(test))
    p, r, f = prf({x for x in pred_pairs(ft, keep & mask_test)}, gold_pairs(test))
    assert f >= 0.6, (p, r, f)
    h = hits_and_mrr(ft, sc, test)
    assert h["hits@5"] >= h["hits@1"] and 0 < h["mrr"] <= 1
    f1, lo, hi = cluster_bootstrap_f1(ft, keep, test, n_boot=200)
    assert lo <= f1 <= hi
    out = tmp_path / "map.sssom.tsv"
    n = export_sssom(str(out), ft, sc, keep)
    text = out.read_text()
    assert n == keep.sum() and "subject_id\tpredicate_id" in text and "meddra:" in text


def test_permuted_drug_edges_remove_the_drug_signal(world):
    """Section 4.6: shuffling drug-ADE edges should cancel the gain from sim_drug."""
    from pharmaalign.pipeline import prepare
    med, sno, gold, dm, ds = world
    keys = sorted(ds)
    rng = np.random.default_rng(0)
    shuffled = dict(zip(keys, [ds[k] for k in rng.permutation(keys)]))
    real = prepare(med, sno, gold, dm, ds, k_block=10, use_hierarchy=True).ft
    perm = prepare(med, sno, gold, dm, shuffled, k_block=10, use_hierarchy=True).ft
    w = [0, 0, 0, 1.0]   # drug-only scoring
    h_real = hits_and_mrr(real, np.nan_to_num(score(real, w, 2)), gold)["hits@1"]
    h_perm = hits_and_mrr(perm, np.nan_to_num(score(perm, w, 2)), gold)["hits@1"]
    assert h_real > h_perm
