import gzip

from pharmaalign.loaders import (
    load_gold_tsv,
    load_meddra,
    load_meddra_pt_tsv,
    load_sider_drug_edges,
    load_snomed_rf2,
)

DESC_HDR = "id\teffectiveTime\tactive\tmoduleId\tconceptId\tlanguageCode\ttypeId\tterm\tcaseSignificanceId\n"
REL_HDR = ("id\teffectiveTime\tactive\tmoduleId\tsourceId\tdestinationId\trelationshipGroup\ttypeId\t"
           "characteristicTypeId\tmodifierId\n")


def test_meddra_ascii(tmp_path):
    (tmp_path / "soc.asc").write_text("10017947$Gastrointestinal disorders$GIST$1$$\n", encoding="cp1252")
    (tmp_path / "hlt.asc").write_text("10028817$Nausea and vomiting symptoms$$\n", encoding="cp1252")
    (tmp_path / "pt.asc").write_text("10028813$Nausea$$10017947$$$$$$$$\n", encoding="cp1252")
    (tmp_path / "hlt_pt.asc").write_text("10028817$10028813$\n", encoding="cp1252")
    (tmp_path / "llt.asc").write_text("10028814$Feeling sick$10028813$$$$$$$Y$\n", encoding="cp1252")
    t = load_meddra(str(tmp_path))
    pt = t.concepts["10028813"]
    assert pt.label == "Nausea" and "Feeling sick" in pt.synonyms
    assert set(pt.parents) == {"10017947", "10028817"}


def test_meddra_pt_tsv(tmp_path):
    p = tmp_path / "meddra.tsv"
    p.write_text(
        "C0000727\tPT\t10000647\tAcute abdomen\n"
        "C0000727\tLT\t10000648\tAcute abdominal pain\n"
    )
    t = load_meddra_pt_tsv(str(p))
    assert t.ids({"PT"}) == ["10000647"]
    assert t.concepts["10000647"].label == "Acute abdomen"


def test_snomed_rf2(tmp_path):
    d = tmp_path / "Snapshot" / "Terminology"
    d.mkdir(parents=True)
    rows = [
        "1\t20240101\t1\t9\t422587007\ten\t900000000000003001\tNausea (finding)\t0",
        "2\t20240101\t1\t9\t422587007\ten\t900000000000013009\tNausea\t0",
        "3\t20240101\t1\t9\t422587007\ten\t900000000000013009\tFeeling sick\t0",
        "4\t20240101\t1\t9\t404684003\ten\t900000000000003001\tClinical finding (finding)\t0",
        "5\t20240101\t1\t9\t404684003\ten\t900000000000013009\tClinical finding\t0",
        "6\t20240101\t1\t9\t999\ten\t900000000000003001\tAspirin (substance)\t0",
    ]
    (d / "sct2_Description_Snapshot-en_INT_20240101.txt").write_text(DESC_HDR + "\n".join(rows) + "\n")
    rr = "10\t20240101\t1\t9\t422587007\t404684003\t0\t116680003\t900000000000011006\t900000000000451002"
    (d / "sct2_Relationship_Snapshot_INT_20240101.txt").write_text(REL_HDR + rr + "\n")
    t = load_snomed_rf2(str(tmp_path))
    assert set(t.concepts) == {"422587007", "404684003"}  # substance filtered out
    assert t.concepts["422587007"].parents == ["404684003"]


def test_snomed_us_edition_reads_int_and_extension_files(tmp_path):
    d = tmp_path / "Snapshot" / "Terminology"
    d.mkdir(parents=True)
    int_rows = ["1\t20220901\t1\t9\t422587007\ten\t900000000000003001\tNausea (finding)\t0",
                "2\t20220901\t1\t9\t422587007\ten\t900000000000013009\tNausea\t0"]
    us_rows = ["3\t20220901\t1\t8\t111111\ten\t900000000000003001\tUS only finding (finding)\t0",
               "4\t20220901\t1\t8\t111111\ten\t900000000000013009\tUS only finding\t0"]
    (d / "sct2_Description_Snapshot-en_INT_20220901.txt").write_text(DESC_HDR + "\n".join(int_rows) + "\n")
    (d / "sct2_Description_Snapshot-en_US1000124_20220901.txt").write_text(DESC_HDR + "\n".join(us_rows) + "\n")
    (d / "sct2_Relationship_Snapshot_INT_20220901.txt").write_text(REL_HDR)
    (d / "sct2_Relationship_Snapshot_US1000124_20220901.txt").write_text(
        REL_HDR + "10\t20220901\t1\t8\t111111\t422587007\t0\t116680003\t900000000000011006\t900000000000451002\n")
    t = load_snomed_rf2(str(tmp_path))
    assert set(t.concepts) == {"422587007", "111111"}
    assert t.concepts["111111"].parents == ["422587007"]


def test_sider_pt_rows_only(tmp_path):
    p = tmp_path / "meddra_all_se.tsv.gz"
    lines = ["CID100000085\tCID000010917\tC0000737\tPT\tC0000737\tAbdominal pain\n",
             "CID100000085\tCID000010917\tC0000737\tLLT\tC0000737\tStomach ache\n",
             "CID100000090\tCID000010918\tC0000737\tPT\tC0000737\tAbdominal pain\n"]
    with gzip.open(p, "wt", encoding="utf-8") as f:
        f.writelines(lines)
    assert load_sider_drug_edges(str(p)) == {"abdominal pain": {"CID100000085", "CID100000090"}}


def test_gold_tsv(tmp_path):
    p = tmp_path / "gold.tsv"
    p.write_text("meddra_id\tsnomed_id\n1\tA\n1\tB\n2\tC\n")
    assert load_gold_tsv(str(p)) == {"1": {"A", "B"}, "2": {"C"}}
