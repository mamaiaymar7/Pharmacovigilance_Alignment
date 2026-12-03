"""Ablations + baselines on the synthetic world (5 world seeds), median-GA-run protocol (Section 4.4)."""
import os, sys, copy, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharmaalign.ga import FitnessEvaluator, run_ga, run_random_search
from pharmaalign.metrics import cluster_bootstrap_f1, gold_pairs, hits_and_mrr, pred_pairs, prf
from pharmaalign.pipeline import prepare, split_gold
from pharmaalign.scoring import decide, score
from pharmaalign.synthetic import build_world

def masked(ft, drop):
    g = copy.copy(ft)
    for k in drop:
        if k == "lex": g.lex = np.full_like(ft.lex, np.nan)
        if k == "str": g.str_ = np.full_like(ft.str_, np.nan)
        if k == "sem": g.sem = np.full_like(ft.sem, np.nan)
        if k == "drug": g.drug = np.full_like(ft.drug, np.nan)
    return g

def evaluate(ft, val, test, gold_all, drop=(), ga=True, runs=10, seed=0, rs=False, fixed=None):
    g = masked(ft, drop)
    if fixed is not None:
        w, tau, k = fixed
    elif rs:
        r = run_random_search(FitnessEvaluator(g, val, seed=seed), budget=440, seed=seed); w, tau, k = r.best.w, r.best.tau, r.best.k
    else:
        rr = [run_ga(FitnessEvaluator(g, val, seed=s), seed=s + seed * 100) for s in range(runs)]
        m = sorted(rr, key=lambda r: r.fitness)[len(rr) // 2]; w, tau, k = m.best.w, m.best.tau, m.best.k
    sc = score(g, w, k); keep = decide(g, sc, tau)
    in_test = np.isin(g.src, list(test))
    p, r, f = prf(pred_pairs(g, keep & in_test), gold_pairs(test))
    h = hits_and_mrr(g, sc, test)
    return dict(P=p, R=r, F1=f, hits1=h["hits@1"], mrr=h["mrr"])

CONFIGS = {
    "Lexical only (UMLS-like baseline)": dict(drop=("str", "sem", "drug"), fixed=(np.array([1, 0, 0, 0.0]), 0.6, 2)),
    "Random search (same budget)": dict(rs=True),
    "Proposed (full, GA)": dict(),
    "- drug-context signal": dict(drop=("drug",)),
    "- GraphSAGE embeddings (sim_sem)": dict(drop=("sem",)),
    "- structural features (sim_str)": dict(drop=("str",)),
    "- GA (equal weights, tau=0.6, k=2)": dict(fixed=(np.full(4, 0.25), 0.6, 2)),
}
res = {c: [] for c in CONFIGS}; br = []
for ws in range(5):
    med, sno, gold, dm, ds = build_world(ws)
    prep = prepare(med, sno, gold, dm, ds, k_block=50, use_hierarchy=True); br.append(prep.blocking_recall)
    val, test = split_gold(gold, 0.5, seed=ws + 1)
    for name, kw in CONFIGS.items():
        res[name].append(evaluate(prep.ft, val, test, gold, seed=ws, **kw))
rows = []
for name, lst in res.items():
    row = {m: (float(np.mean([x[m] for x in lst])), float(np.std([x[m] for x in lst]))) for m in lst[0]}
    rows.append((name, row))
    print(f"{name:40s} " + " ".join(f"{m}={v[0]:.3f}±{v[1]:.3f}" for m, v in row.items()))
print("blocking recall:", np.round(br, 3))
json.dump({n: r for n, r in rows}, open("results/ablation_synthetic.json", "w"), indent=1)
