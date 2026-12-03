"""Where to obtain every dataset used in the article. `access` tells what you must do before downloading."""
from __future__ import annotations

DATA_SOURCES: dict[str, dict] = {
    "sider": {
        "name": "SIDER 4.1 (drug-ADR edges, MedDRA PT names)",
        "env": "SIDER_FILE",
        "download": "http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz",
        "page": "http://sideeffects.embl.de/download/",
        "mirror": "https://zenodo.org/records/7877720",
        "access": "open",
        "file": "meddra_all_se.tsv.gz",
    },
    "snomed": {
        "name": "SNOMED CT International Edition, RF2",
        "env": "SNOMED_DIR",
        "page": "https://www.nlm.nih.gov/healthit/snomedct/international.html",
        "alt": "https://mlds.ihtsdotools.org",
        "account": "https://uts.nlm.nih.gov/uts/signup-login",
        "access": "free UMLS account / affiliate licence",
    },
    "meddra": {
        "name": "MedDRA English ASCII (MedAscii folder)",
        "env": "MEDDRA_DIR",
        "page": "https://www.meddra.org",
        "access": "licensed subscription (check academic eligibility)",
    },
    "umls": {
        "name": "UMLS Metathesaurus (MRCONSO, MRREL, MRSTY)",
        "page": "https://www.nlm.nih.gov/research/umls/licensedcontent/umlsknowledgesources.html",
        "access": "free licence",
    },
    "drugbank": {
        "name": "DrugBank full-database XML",
        "page": "https://go.drugbank.com/releases",
        "access": "free academic licence, on request",
    },
    "faers": {
        "name": "FAERS quarterly data / openFDA",
        "page": "https://open.fda.gov/data/downloads/",
        "access": "open",
    },
    "tac2017": {
        "name": "TAC 2017 ADR extraction (SPL-ADR-200db)",
        "page": "https://bionlp.nlm.nih.gov/tac2017adversereactions/",
        "access": "open",
    },
    "n2c2_2018": {
        "name": "n2c2 2018 track 2 (ADE and medication extraction)",
        "page": "https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/",
        "access": "data use agreement",
    },
    "oaei_largebio": {
        "name": "OAEI LargeBio track",
        "page": "https://www.cs.ox.ac.uk/isg/projects/SEALS/oaei/",
        "alt": "https://oaei.ontologymatching.org",
        "access": "open",
    },
    "melt": {"name": "MELT matching framework", "page": "https://github.com/dwslab/melt", "access": "open"},
    "athena": {"name": "OHDSI Athena vocabularies", "page": "https://athena.ohdsi.org",
               "access": "free account (MedDRA needs licence)"},
    "rxnorm": {"name": "RxNorm", "page": "https://www.nlm.nih.gov/research/umls/rxnorm/docs/rxnormfiles.html",
               "access": "free"},
    "omop_reference": {"name": "OMOP reference set (OHDSI MethodEvaluation)",
                       "page": "https://github.com/OHDSI/MethodEvaluation", "access": "open"},
    "sapbert": {"name": "SapBERT (PubMedBERT)",
                "page": "https://huggingface.co/cambridgeltl/SapBERT-from-PubMedBERT-fulltext", "access": "open"},
    "bioportal": {"name": "BioPortal", "page": "https://bioportal.bioontology.org", "access": "free account"},
    "sssom": {"name": "SSSOM specification", "page": "https://mapping-commons.github.io/sssom/", "access": "open"},
}


def print_sources() -> None:
    for key, s in DATA_SOURCES.items():
        print(f"[{key}] {s['name']}  ({s['access']})")
        for field in ("download", "page", "mirror", "alt", "account"):
            if field in s:
                print(f"    {field}: {s[field]}")
        if "env" in s:
            print(f"    set {s['env']}=<path>")
