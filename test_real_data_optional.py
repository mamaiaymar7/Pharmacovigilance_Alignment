"""Run only when you have the real files:
   MedDRA   https://www.meddra.org
   SNOMED   https://www.nlm.nih.gov/healthit/snomedct/international.html
   SIDER    http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz
   set MEDDRA_DIR=C:\\data\\meddra_28\\MedAscii   SNOMED_DIR=C:\\data\\SnomedCT_Intl   SIDER_FILE=C:\\data\\meddra_all_se.tsv.gz
"""
import os

import pytest

from pharmaalign.loaders import load_meddra, load_sider_drug_edges, load_snomed_rf2, map_edges_to_terminology

pytestmark = pytest.mark.realdata


@pytest.mark.skipif(not os.getenv("MEDDRA_DIR"), reason="MEDDRA_DIR not set")
def test_real_meddra_counts():
    t = load_meddra(os.environ["MEDDRA_DIR"])
    pts = t.ids({"PT"})
    assert 20_000 < len(pts) < 40_000            # about 2.5e4 PTs expected (article, Section 3.4)
    assert len(t.ids({"SOC"})) == 27


@pytest.mark.skipif(not os.getenv("SNOMED_DIR"), reason="SNOMED_DIR not set")
def test_real_snomed_counts():
    t = load_snomed_rf2(os.environ["SNOMED_DIR"])
    assert len(t) > 50_000


@pytest.mark.skipif(not (os.getenv("SIDER_FILE") and os.getenv("MEDDRA_DIR")), reason="SIDER_FILE/MEDDRA_DIR not set")
def test_sider_coverage_on_meddra():
    t = load_meddra(os.environ["MEDDRA_DIR"])
    edges = map_edges_to_terminology(load_sider_drug_edges(os.environ["SIDER_FILE"]), t)
    assert len(edges) > 1000                      # SIDER 4.1 has ~5.9k ADR terms
