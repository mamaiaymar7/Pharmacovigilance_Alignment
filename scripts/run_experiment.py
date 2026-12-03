"""Runs the PharmaAlign experiment (blocking -> features -> GA -> test metrics -> SSSOM).

Synthetic (no data needed):   python scripts/run_experiment.py --synthetic
Real data - download first:
  MedDRA   https://www.meddra.org                                              -> --meddra-dir  (MedAscii folder)
  SNOMED   https://www.nlm.nih.gov/healthit/snomedct/international.html        -> --snomed-dir  (RF2 root)
  SIDER    http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz      -> --sider
  DrugBank https://go.drugbank.com/releases                                    -> build --snomed-drug-edges
Real data:
  python scripts/run_experiment.py --data-dir data --gold data/gold.tsv
  python scripts/run_experiment.py --data-dir D:/pharmaalign_lab/data --gold data/gold.tsv
The data directory may contain MedASCII or a four-column meddra.tsv (CUI, type, MedDRA id, label),
SNOMED CT RF2 Snapshot files, and meddra_all_se.tsv(.gz). A gold TSV is still required for evaluation.
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharmaalign import loaders  # noqa: E402
from pharmaalign.ga import FitnessEvaluator, run_ga, run_random_search  # noqa: E402
from pharmaalign.metrics import cluster_bootstrap_f1, gold_pairs, hits_and_mrr, pred_pairs, prf  # noqa: E402
from pharmaalign.pipeline import prepare, split_gold  # noqa: E402
from pharmaalign.scoring import decide, score  # noqa: E402
from pharmaalign.sssom import export_sssom  # noqa: E402
from pharmaalign.synthetic import build_world  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_data_dir = os.environ.get("PHARMAALIGN_DATA_DIR", os.path.join(root, "data"))
    ap.add_argument("--data-dir", default=default_data_dir,
                    help="directory containing MedDRA, SNOMED CT, and SIDER data")
    ap.add_argument("--meddra-dir", help="MedDRA MedASCII directory")
    ap.add_argument("--meddra-tsv", help="four-column MedDRA TSV (CUI, type, MedDRA id, label)")
    ap.add_argument("--snomed-dir", help="SNOMED CT RF2 root (defaults to --data-dir)")
    ap.add_argument("--sider", help="SIDER meddra_all_se.tsv or .tsv.gz file (auto-detected if omitted)")
    ap.add_argument("--snomed-drug-edges"); ap.add_argument("--gold")
    ap.add_argument("--k-block", type=int, default=50)
    ap.add_argument("--ga-runs", type=int, default=3, help="the article uses 30; keep small for a first test")
    ap.add_argument("--out", default="results/mapping.sssom.tsv")
    a = ap.parse_args()

    if a.synthetic:
        med, sno, gold, dm, ds = build_world(0)
        hier = True
    else:
        if a.meddra_dir and a.meddra_tsv:
            ap.error("use only one of --meddra-dir and --meddra-tsv")
        if not a.gold:
            ap.error("real-data evaluation requires --gold; the supplied source folder has no gold alignment")
        if not os.path.isfile(a.gold):
            ap.error(f"gold TSV not found: {a.gold}")

        data_dir = os.path.abspath(a.data_dir)
        if a.meddra_dir:
            med = loaders.load_meddra(a.meddra_dir)
        elif a.meddra_tsv:
            med = loaders.load_meddra_pt_tsv(a.meddra_tsv)
        elif os.path.isfile(os.path.join(data_dir, "meddra.tsv")):
            med = loaders.load_meddra_pt_tsv(os.path.join(data_dir, "meddra.tsv"))
        else:
            meddra_dirs = glob.glob(os.path.join(data_dir, "**", "pt.asc"), recursive=True)
            meddra_dir = next(
                (os.path.dirname(path) for path in meddra_dirs
                 if all(os.path.isfile(os.path.join(os.path.dirname(path), name))
                        for name in ("soc.asc", "hlt.asc", "hlt_pt.asc", "llt.asc"))),
                None,
            )
            if not meddra_dir:
                ap.error(f"MedDRA MedASCII folder or meddra.tsv not found under {data_dir}")
            med = loaders.load_meddra(meddra_dir)

        sno = loaders.load_snomed_rf2(a.snomed_dir or data_dir)
        sider_path = a.sider
        if not sider_path:
            for name in ("meddra_all_se.tsv.gz", "meddra_all_se.tsv"):
                candidate = os.path.join(data_dir, name)
                if os.path.isfile(candidate):
                    sider_path = candidate
                    break
        if sider_path:
            dm = loaders.map_edges_to_terminology(loaders.load_sider_drug_edges(sider_path), med)
        else:
            print("SIDER file not found; continuing without MedDRA-side drug edges")
            dm = {}

        drug_edges_path = a.snomed_drug_edges
        if not drug_edges_path:
            candidate = os.path.join(data_dir, "snomed_drug_edges.tsv")
            if os.path.isfile(candidate):
                drug_edges_path = candidate
        ds = loaders.load_drug_edges_tsv(drug_edges_path) if drug_edges_path else {}
        gold = loaders.load_gold_tsv(a.gold)
        hier = False
    print(f"MedDRA concepts: {len(med)} | SNOMED concepts: {len(sno)} | gold PTs: {len(gold)}")

    prep = prepare(med, sno, gold, dm, ds, k_block=a.k_block, use_hierarchy=hier)
    ft = prep.ft
    print(f"candidate pairs: {len(ft)} | blocking recall: {prep.blocking_recall:.3f}")

    val, test = split_gold(gold, 0.33 if not a.synthetic else 0.5, seed=1)
    runs = [run_ga(FitnessEvaluator(ft, val, seed=s), seed=s) for s in range(a.ga_runs)]
    fits = sorted(r.fitness for r in runs)
    median_run = sorted(runs, key=lambda r: r.fitness)[len(runs) // 2]   # median run, not the best (Section 4.4)
    print(f"GA validation fitness over {a.ga_runs} runs: median={np.median(fits):.3f} IQR=[{np.percentile(fits,25):.3f},{np.percentile(fits,75):.3f}]")
    rs = run_random_search(FitnessEvaluator(ft, val), budget=median_run.n_evals, seed=0)
    print(f"random search, same budget ({median_run.n_evals} evals): {rs.fitness:.3f}")

    b = median_run.best
    print(f"chosen config: w={np.round(b.w,3)} tau={b.tau:.3f} k={b.k}")
    sc = score(ft, b.w, b.k)
    keep = decide(ft, sc, b.tau)
    in_test = np.isin(ft.src, list(test))
    p, r, f = prf(pred_pairs(ft, keep & in_test), gold_pairs(test))
    f1, lo, hi = cluster_bootstrap_f1(ft, keep & in_test, test)
    print(f"TEST  P={p:.3f} R={r:.3f} F1={f:.3f}  95% CI=[{lo:.3f},{hi:.3f}]")
    print("TEST ranking:", {k: round(v, 3) for k, v in hits_and_mrr(ft, sc, test).items()})
    print("exported", export_sssom(a.out, ft, sc, keep), "correspondences ->", a.out)


if __name__ == "__main__":
    main()
