# PharmaAlign test bench (MedDRA - SNOMED CT - DrugBank)

## Layout
```
pharmaalign_lab/
  pharmaalign/   core package (model, text, loaders, blocking, features, graphsage, scoring, ga, metrics, sssom, pipeline, synthetic, sources)
  scripts/       run_experiment.py, run_ablation.py, download_public_data.py, prepare_real_data.py
  tests/         pytest suite (synthetic data, no licence needed) + optional real-data tests
  data/          YOUR raw downloads (SnomedCT*.zip, meddra_all_se.tsv.gz, MedDRA...) - extracted into data/snomed, data/meddra
  results/       RESULTATS.md, ablation_synthetic.json, mapping_synth.sssom.tsv
```

## Quick start (Windows, VS Code)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest                                       # synthetic tests
python scripts/run_experiment.py --synthetic
python scripts/run_ablation.py               # writes results/ablation_synthetic.json
```
VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" (.venv) -> Testing panel (flask icon).

## Real data (put the files in data/)
```
python scripts/download_public_data.py --fetch     # SIDER -> data/
# save SnomedCT_USEditionRF2_...zip (UMLS login) in data/ ; MedDRA zip or MedAscii folder too, when you have it
python scripts/prepare_real_data.py --run-tests    # extracts, counts, writes data/.env, runs pytest -m realdata
```
Only the SNOMED snapshot description/relationship files are extracted (the Full/Delta folders are skipped).
For a four-column `meddra.tsv` export (UMLS CUI, type, MedDRA id, label), the hybrid smoke test can load its PT rows directly:
```
$env:PHARMAALIGN_DATA_DIR = "C:\path\to\data"
$env:SNOMED_DIR = $env:PHARMAALIGN_DATA_DIR
$env:SIDER_FILE = Join-Path $env:PHARMAALIGN_DATA_DIR "meddra_all_se.tsv.gz"
pytest -m realdata
```
This TSV contains no MedDRA hierarchy, so hierarchy-based structural features are unavailable for that input.
The full GA experiment auto-loads these sources from `--data-dir`, but also requires a gold alignment TSV:
```
python scripts/run_experiment.py --data-dir "C:\path\to\data" --gold "C:\path\to\gold.tsv"
```
Where to download everything: `python scripts/download_public_data.py` (list) or `pharmaalign/sources.py`.

Gold file format: TSV with header `meddra_id<TAB>snomed_id` (1:n allowed).
SNOMED-side drug edges (article 3.5 ii): TSV `sctid<TAB>drugbank_id`, produced by your own entity linker.

## Stand-ins to replace for the full system
- `graphsage.py`: parameter-free stand-in; provide your trained embeddings as {k: matrix}.
- `features.sim_lex`: trigram/Jaccard; swap in SapBERT cosine.
- `blocking.py`: TF-IDF only; add SapBERT/FAISS neighbours and the learned SOC compatibility table.
