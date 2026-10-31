# PharmaAlign test bench (MedDRA - SNOMED CT - DrugBank)

## Quick start (Windows, VS Code)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pytest                                   # 22 tests on synthetic data, no licence needed
python scripts/run_experiment.py --synthetic
```
In VS Code: Ctrl+Shift+P -> "Python: Select Interpreter" (.venv) -> Testing panel (flask icon) -> run.

## Data sources
| Resource (article section) | Link | Access |
|---|---|---|
| MedDRA ASCII (3.3) | https://www.meddra.org | Subscription; check academic / low-income eligibility |
| SNOMED CT International RF2 (3.3) | https://www.nlm.nih.gov/healthit/snomedct/international.html , https://mlds.ihtsdotools.org | Free affiliate licence (UMLS account) |
| UMLS Metathesaurus: MRCONSO/MRREL/MRSTY (3.3) | https://www.nlm.nih.gov/research/umls/licensedcontent/umlsknowledgesources.html | Free licence |
| DrugBank XML (3.3) | https://go.drugbank.com/releases | Free academic licence, request needed |
| SIDER 4.1 (3.5) | http://sideeffects.embl.de/download/ , https://zenodo.org/records/7877720 | Open (academic) |
| FAERS (3.3, 4.7) | https://open.fda.gov/data/downloads/ , FDA quarterly files page | Open |
| TAC 2017 ADR (4.7) | https://bionlp.nlm.nih.gov/tac2017adversereactions/ ; SPL-ADR-200db: doi 10.1038/sdata.2018.1 | Open |
| n2c2 2018 track 2 (4.7) | https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/ | Data use agreement |
| OAEI LargeBio (4.2) | https://www.cs.ox.ac.uk/isg/projects/SEALS/oaei/ ; https://oaei.ontologymatching.org | Open |
| MELT (4.2, 4.3) | https://github.com/dwslab/melt | Open |
| OHDSI Athena vocabularies (MedDRA, SNOMED, RxNorm, ATC) | https://athena.ohdsi.org | Free account; MedDRA needs licence |
| RxNorm (3.1) | https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html | Free |
| ATC | https://www.whocc.no/atc_ddd_index/ | Open lookup |
| OMOP / EU-ADR reference sets (4.7) | https://github.com/OHDSI/MethodEvaluation (OMOP set); EU-ADR: Coloma et al. 2013 | Verify exact files |
| SapBERT (3.4, 3.7) | https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext | Open |
| BioPortal (2.3 gap check) | https://bioportal.bioontology.org | Free account |
| SSSOM (3.10) | https://mapping-commons.github.io/sssom/ | Spec |

## Real-data tests
```
set MEDDRA_DIR=D:\meddra\MedAscii
set SNOMED_DIR=D:\SnomedCT_InternationalRF2
set SIDER_FILE=D:\data\meddra_all_se.tsv.gz
pytest -m realdata -v
```
Gold file format: TSV with header `meddra_id<TAB>snomed_id` (1:n allowed).
SNOMED-side drug edges (Section 3.5 ii): TSV `sctid<TAB>drugbank_id`, produced by your own entity linker.

## Replace the stand-ins for the full system
- `graphsage.py` is a parameter-free stand-in: provide your trained embeddings as {k: matrix}.
- `features.sim_lex` uses trigram/Jaccard: swap in SapBERT cosine.
- `blocking.py` is TF-IDF only: add SapBERT/FAISS neighbours and the learned SOC compatibility table.
