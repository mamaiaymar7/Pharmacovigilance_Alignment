"""Parsers for the real data files (MedDRA ASCII, SNOMED CT RF2, SIDER, DrugBank XML, gold TSV).

Where to download them: see pharmaalign/sources.py (or run scripts/download_public_data.py).
  MedDRA  https://www.meddra.org | SNOMED CT  https://www.nlm.nih.gov/healthit/snomedct/international.html
  SIDER   http://sideeffects.embl.de/download/ | DrugBank  https://go.drugbank.com/releases
"""
from __future__ import annotations
import glob
import gzip
import os
import re
from collections import defaultdict

import pandas as pd

from .model import Concept, Terminology
from .text import normalize

IS_A = "116680003"
FSN = "900000000000003001"
SYNONYM = "900000000000013009"


def _read_asc(path: str) -> list[list[str]]:
    """MedDRA .asc files: '$'-separated, latin-1/cp1252, one trailing '$'."""
    rows = []
    with open(path, encoding="cp1252", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                rows.append(line.split("$"))
    return rows


def load_meddra(directory: str) -> Terminology:
    """Reads soc.asc, hlt.asc, hlt_pt.asc, pt.asc, llt.asc from the MedDRA 'MedAscii' folder."""
    t = Terminology("MedDRA")
    p = lambda n: os.path.join(directory, n)
    for r in _read_asc(p("soc.asc")):
        t.add(Concept(r[0], r[1], kind="SOC"))
    for r in _read_asc(p("hlt.asc")):
        t.add(Concept(r[0], r[1], kind="HLT"))
    for r in _read_asc(p("pt.asc")):  # pt_code$pt_name$null$pt_soc_code$...
        parents = [r[3]] if len(r) > 3 and r[3] else []
        t.add(Concept(r[0], r[1], parents=parents, kind="PT"))
    for r in _read_asc(p("hlt_pt.asc")):  # hlt_code$pt_code$
        if r[1] in t.concepts and r[0] in t.concepts:
            t.concepts[r[1]].parents.append(r[0])
    for r in _read_asc(p("llt.asc")):  # llt_code$llt_name$pt_code$...
        if r[2] in t.concepts and r[1] != t.concepts[r[2]].label:
            t.concepts[r[2]].synonyms.append(r[1])
    return t


def load_meddra_pt_tsv(path: str) -> Terminology:
    """Reads PT rows from a four-column UMLS/MedDRA TSV: CUI, type, MedDRA id, label."""
    df = pd.read_csv(path, sep="\t", header=None, dtype=str, usecols=[1, 2, 3])
    df = df[df[1] == "PT"]
    t = Terminology("MedDRA")
    for cid, label in zip(df[2], df[3]):
        t.add(Concept(cid, label, kind="PT"))
    return t


def load_snomed_rf2(directory: str, tags=("finding", "disorder")) -> Terminology:
    """Reads sct2_Description_Snapshot-en and sct2_Relationship_Snapshot (is-a only)."""
    desc = glob.glob(os.path.join(directory, "**", "sct2_Description_Snapshot-en*.txt"), recursive=True)
    rel = glob.glob(os.path.join(directory, "**", "sct2_Relationship_Snapshot*.txt"), recursive=True)
    if not desc or not rel:
        raise FileNotFoundError("RF2 snapshot description/relationship files not found")
    # The US Edition zip holds the International (INT) AND the US-extension files: read them all.
    d = pd.concat([pd.read_csv(f, sep="\t", dtype=str, quoting=3) for f in sorted(desc)], ignore_index=True)
    d = d.drop_duplicates(subset="id", keep="last")
    d = d[d["active"] == "1"]
    tag_re = re.compile(r"\(([^()]+)\)\s*$")
    t = Terminology("SNOMED CT")
    fsn = d[d["typeId"] == FSN]
    keep: dict[str, str] = {}
    for cid, term in zip(fsn["conceptId"], fsn["term"]):
        m = tag_re.search(term)
        if m and m.group(1).lower() in tags:
            keep[cid] = tag_re.sub("", term).strip()
    syn = d[(d["typeId"] == SYNONYM) & (d["conceptId"].isin(keep))]
    syn_map: dict[str, list[str]] = defaultdict(list)
    for cid, term in zip(syn["conceptId"], syn["term"]):
        syn_map[cid].append(term)
    for cid, label in keep.items():
        names = syn_map.get(cid, [])
        t.add(Concept(cid, names[0] if names else label,
                      synonyms=(names[1:] + [label]) if names else [], kind="finding"))
    r = pd.concat([pd.read_csv(f, sep="\t", dtype=str, quoting=3) for f in sorted(rel)], ignore_index=True)
    r = r.drop_duplicates(subset="id", keep="last")
    r = r[(r["active"] == "1") & (r["typeId"] == IS_A)]
    for s, dst in zip(r["sourceId"], r["destinationId"]):
        if s in t.concepts and dst in t.concepts:
            t.concepts[s].parents.append(dst)
    return t


def load_sider_drug_edges(meddra_all_se: str) -> dict[str, set[str]]:
    """SIDER meddra_all_se.tsv(.gz) -> {normalized MedDRA PT name: {STITCH drug ids}}.
    Columns: stitch_flat, stitch_stereo, cui_label, concept_type (LLT/PT), cui_meddra, name."""
    opener = gzip.open if meddra_all_se.endswith(".gz") else open
    edges: dict[str, set[str]] = defaultdict(set)
    with opener(meddra_all_se, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 6 and parts[3] == "PT":
                edges[normalize(parts[5])].add(parts[0])
    return dict(edges)


def map_edges_to_terminology(by_name: dict[str, set[str]], t: Terminology,
                             kinds=("PT", "finding")) -> dict[str, set[str]]:
    """Attach name-keyed drug edges to concept ids by exact normalized name match."""
    idx: dict[str, str] = {}
    for cid, c in t.concepts.items():
        if c.kind in kinds:
            idx.setdefault(normalize(c.label), cid)
    return {idx[n]: d for n, d in by_name.items() if n in idx}


def load_drug_edges_tsv(path: str) -> dict[str, set[str]]:
    """Two-column TSV (concept_id <TAB> drug_id), e.g. SNOMED-side edges you derived from DrugBank text."""
    out: dict[str, set[str]] = defaultdict(set)
    for line in open(path, encoding="utf-8"):
        a = line.rstrip("\n").split("\t")
        if len(a) >= 2 and not a[0].startswith("#"):
            out[a[0]].add(a[1])
    return dict(out)


def iter_drugbank_toxicity(xml_path: str):
    """Streams (drugbank_id, name, toxicity_text) from the DrugBank full-database XML."""
    import xml.etree.ElementTree as ET
    ns = "{http://www.drugbank.ca}"
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if el.tag == ns + "drug" and el.find(ns + "drugbank-id") is not None:
            ids = [e for e in el.findall(ns + "drugbank-id") if e.get("primary") == "true"]
            if ids:
                yield ids[0].text, el.findtext(ns + "name", ""), el.findtext(ns + "toxicity", "") or ""
            el.clear()


def load_gold_tsv(path: str) -> dict[str, set[str]]:
    """Reference alignment: TSV with columns meddra_id, snomed_id (header required), 1:n allowed."""
    df = pd.read_csv(path, sep="\t", dtype=str)
    gold: dict[str, set[str]] = defaultdict(set)
    for a, b in zip(df.iloc[:, 0], df.iloc[:, 1]):
        gold[a].add(b)
    return dict(gold)
