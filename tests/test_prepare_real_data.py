"""Tests for preparing real-data files and running the hybrid on a real-data slice."""
import glob
import gzip
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

from pharmaalign.blocking import generate_candidates
from pharmaalign.features import build_feature_table
from pharmaalign.loaders import (
    load_drug_edges_tsv,
    load_meddra,
    load_meddra_pt_tsv,
    load_sider_drug_edges,
    load_snomed_rf2,
    map_edges_to_terminology,
)
from pharmaalign.scoring import decide, score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SCRIPT = os.path.join(ROOT, "scripts", "prepare_real_data.py")
DATA_DIR = os.environ.get("PHARMAALIGN_DATA_DIR", os.path.join(ROOT, "data"))
DESC = "id\teffectiveTime\tactive\tmoduleId\tconceptId\tlanguageCode\ttypeId\tterm\tcaseSignificanceId\n"
REL = "id\teffectiveTime\tactive\tmoduleId\tsourceId\tdestinationId\trelationshipGroup\ttypeId\tcharacteristicTypeId\tmodifierId\n"


def test_prepare_extracts_snomed_zip_and_finds_sider(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    base = "SnomedCT_USEditionRF2_PRODUCTION_20220901T120000Z/Snapshot/Terminology/"
    with zipfile.ZipFile(data / "SnomedCT_USEditionRF2_PRODUCTION_20220901T120000Z.zip", "w") as z:
        z.writestr(base + "sct2_Description_Snapshot-en_INT_20220901.txt",
                   DESC + "1\t1\t1\t9\t42\ten\t900000000000003001\tNausea (finding)\t0\n"
                          "2\t1\t1\t9\t42\ten\t900000000000013009\tNausea\t0\n")
        z.writestr(base + "sct2_Relationship_Snapshot_INT_20220901.txt", REL)
        z.writestr(base.replace("Snapshot", "Full") + "sct2_Description_Full-en_INT_20220901.txt", DESC)  # must be skipped
    with gzip.open(data / "meddra_all_se.tsv.gz", "wt") as f:
        f.write("CID1\tCID2\tC1\tPT\tC1\tNausea\n")
    r = subprocess.run([sys.executable, SCRIPT, "--data-dir", str(data)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "SNOMED CT OK : 1 finding" in r.stdout
    assert "SIDER OK" in r.stdout and "MedDRA       : not found" in r.stdout
    env = (data / ".env").read_text()
    assert "SNOMED_DIR=" in env and "SIDER_FILE=" in env and "MEDDRA_DIR" not in env
    assert not list((data / "snomed").rglob("*Full*"))


@pytest.mark.realdata
def test_hybrid_approach_on_real_data_in_data_folder():
    meddra_dirs = {
        os.path.dirname(path)
        for path in glob.glob(os.path.join(DATA_DIR, "**", "pt.asc"), recursive=True)
    }
    meddra_dir = next(
        (
            path
            for path in sorted(meddra_dirs)
            if all(os.path.isfile(os.path.join(path, name)) for name in
                   ("soc.asc", "hlt.asc", "hlt_pt.asc", "llt.asc"))
        ),
        None,
    )
    descriptions = glob.glob(
        os.path.join(DATA_DIR, "**", "sct2_Description_Snapshot-en*.txt"), recursive=True
    )
    relationships = glob.glob(
        os.path.join(DATA_DIR, "**", "sct2_Relationship_Snapshot*.txt"), recursive=True
    )
    meddra_tsv = os.path.join(DATA_DIR, "meddra.tsv")
    if not (meddra_dir or os.path.isfile(meddra_tsv)) or not descriptions or not relationships:
        pytest.skip(
            "MedDRA PT data and SNOMED CT snapshot files are not present in the selected data folder."
        )

    med = load_meddra(meddra_dir) if meddra_dir else load_meddra_pt_tsv(meddra_tsv)
    sno = load_snomed_rf2(DATA_DIR)
    med_ids = sorted(med.ids({"PT"}))[:64]
    sno_ids = sno.ids({"finding", "disorder"})
    assert med_ids and sno_ids

    candidates = generate_candidates(med, sno, med_ids, sno_ids, k=50)
    drug_med = {}
    sider_files = glob.glob(
        os.path.join(DATA_DIR, "**", "meddra_all_se.tsv*"), recursive=True
    )
    if sider_files:
        drug_med = map_edges_to_terminology(
            load_sider_drug_edges(sider_files[0]), med
        )
    drug_snomed = {}
    snomed_drug_file = os.path.join(DATA_DIR, "snomed_drug_edges.tsv")
    if os.path.isfile(snomed_drug_file):
        drug_snomed = load_drug_edges_tsv(snomed_drug_file)

    ft = build_feature_table(med, sno, candidates, drug_med, drug_snomed)
    scores = score(ft, [0.35, 0.2, 0.35, 0.1], k=2)
    keep = decide(ft, scores, tau=0.0)

    assert len(ft) > 0
    assert np.isfinite(ft.lex).all()
    assert np.isfinite(ft.str_).all()
    assert np.isfinite(ft.sem).all()
    assert np.isfinite(scores).all()
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert set(ft.src[keep]) == set(med_ids)
