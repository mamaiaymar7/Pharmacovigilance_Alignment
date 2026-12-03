"""Run only when you have the real files (python scripts/prepare_real_data.py sets them up):
   MedDRA   https://www.meddra.org
   SNOMED   https://www.nlm.nih.gov/healthit/snomedct/international.html
   SIDER    http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz
"""
import os

import pytest

from pharmaalign.loaders import (
    load_meddra,
    load_meddra_pt_tsv,
    load_sider_drug_edges,
    load_snomed_rf2,
    map_edges_to_terminology,
)

pytestmark = pytest.mark.realdata
DATA_DIR = os.getenv("PHARMAALIGN_DATA_DIR", "")
MEDDRA_TSV = os.path.join(DATA_DIR, "meddra.tsv")
HAS_MEDDRA_DATA = bool(os.getenv("MEDDRA_DIR")) or os.path.isfile(MEDDRA_TSV)


def _load_real_meddra():
    if os.getenv("MEDDRA_DIR"):
        return load_meddra(os.environ["MEDDRA_DIR"])
    return load_meddra_pt_tsv(MEDDRA_TSV)


@pytest.mark.skipif(not HAS_MEDDRA_DATA, reason="MedDRA source data not set")
def test_real_meddra_counts():
    t = _load_real_meddra()
    assert 20_000 < len(t.ids({"PT"})) < 40_000
    if os.getenv("MEDDRA_DIR"):
        assert len(t.ids({"SOC"})) == 27


@pytest.mark.skipif(not os.getenv("SNOMED_DIR"), reason="SNOMED_DIR not set")
def test_real_snomed_counts():
    assert len(load_snomed_rf2(os.environ["SNOMED_DIR"])) > 50_000


@pytest.mark.skipif(not os.getenv("SIDER_FILE"), reason="SIDER_FILE not set")
def test_real_sider_parses():
    assert len(load_sider_drug_edges(os.environ["SIDER_FILE"])) > 1000


@pytest.mark.skipif(not (os.getenv("SIDER_FILE") and HAS_MEDDRA_DATA), reason="SIDER_FILE/MedDRA data not set")
def test_sider_coverage_on_meddra():
    t = _load_real_meddra()
    edges = map_edges_to_terminology(load_sider_drug_edges(os.environ["SIDER_FILE"]), t)
    assert len(edges) > 1000
