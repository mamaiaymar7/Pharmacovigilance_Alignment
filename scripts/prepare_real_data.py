"""Finds, extracts and checks the real data placed in the project's data/ folder.

    python scripts/prepare_real_data.py                # uses <project>/data
    python scripts/prepare_real_data.py --data-dir "C:\\...\\pharmaalign_lab\\data" --run-tests

What it does (everything stays inside data-dir):
  SNOMED CT : data/SnomedCT*.zip  -> data/snomed/   (only the Snapshot description/relationship files are extracted)
  MedDRA    : data/MedDRA*.zip or any folder holding pt.asc/llt.asc/soc.asc -> data/meddra/ if zipped
  SIDER     : data/meddra_all_se.tsv(.gz)
Then it loads each resource, prints counts, writes data/.env (MEDDRA_DIR, SNOMED_DIR, SIDER_FILE) and
optionally runs `pytest -m realdata`.
"""
from __future__ import annotations
import argparse
import glob
import os
import subprocess
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
from pharmaalign import loaders  # noqa: E402

NEEDED = ("sct2_description_snapshot-en", "sct2_relationship_snapshot_")


def extract_snomed(data_dir: str) -> str | None:
    target = os.path.join(data_dir, "snomed")
    if glob.glob(os.path.join(target, "**", "sct2_Description_Snapshot-en*.txt"), recursive=True):
        return target
    zips = sorted(glob.glob(os.path.join(data_dir, "SnomedCT*.zip")) + glob.glob(os.path.join(data_dir, "*snomed*.zip")))
    if not zips:
        return None
    n = 0
    with zipfile.ZipFile(zips[0]) as z:
        for name in z.namelist():
            low = os.path.basename(name).lower()
            if "snapshot" in name.lower() and low.endswith(".txt") and low.startswith(NEEDED):
                z.extract(name, target)
                n += 1
    print(f"SNOMED: extracted {n} snapshot files from {os.path.basename(zips[0])}")
    return target if n else None


def find_meddra(data_dir: str) -> str | None:
    def search():
        for p in glob.glob(os.path.join(data_dir, "**", "pt.asc"), recursive=True):
            d = os.path.dirname(p)
            if all(os.path.exists(os.path.join(d, f)) for f in ("soc.asc", "llt.asc", "hlt.asc", "hlt_pt.asc")):
                return d
        return None
    found = search()
    if found:
        return found
    zips = glob.glob(os.path.join(data_dir, "*edra*.zip")) + glob.glob(os.path.join(data_dir, "*EDRA*.zip"))
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(os.path.join(data_dir, "meddra"))
        return search()
    return None


def find_sider(data_dir: str) -> str | None:
    for pat in ("meddra_all_se.tsv.gz", "meddra_all_se.tsv", "**/meddra_all_se.tsv*"):
        hit = glob.glob(os.path.join(data_dir, pat), recursive=True)
        if hit:
            return hit[0]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--run-tests", action="store_true")
    a = ap.parse_args()
    data_dir = os.path.abspath(a.data_dir)
    print("data dir:", data_dir)
    env: dict[str, str] = {}

    sn = extract_snomed(data_dir)
    if sn:
        t = loaders.load_snomed_rf2(sn)
        print(f"SNOMED CT OK : {len(t):,} finding/disorder concepts  ({sn})")
        env["SNOMED_DIR"] = sn
    else:
        print("SNOMED CT    : not found (put SnomedCT*.zip in data/)")

    md = find_meddra(data_dir)
    t_med = None
    if md:
        t_med = loaders.load_meddra(md)
        print(f"MedDRA OK    : {len(t_med.ids({'PT'})):,} PT, {len(t_med.ids({'SOC'}))} SOC  ({md})")
        env["MEDDRA_DIR"] = md
    else:
        print("MedDRA       : not found (needs the licensed MedAscii folder or MedDRA*.zip in data/)")

    sd = find_sider(data_dir)
    if sd:
        edges = loaders.load_sider_drug_edges(sd)
        msg = f"SIDER OK     : {len(edges):,} ADR terms with drug edges  ({sd})"
        if t_med:
            mapped = loaders.map_edges_to_terminology(edges, t_med)
            msg += f" | {len(mapped):,} matched to MedDRA PTs by name"
        print(msg)
        env["SIDER_FILE"] = sd
    else:
        print("SIDER        : not found (python scripts/download_public_data.py --fetch)")

    if env:
        path = os.path.join(data_dir, ".env")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"{k}={v}\n" for k, v in env.items())
        print("\nwritten:", path)
        print("PowerShell:")
        for k, v in env.items():
            print(f'  $env:{k} = "{v}"')
    if a.run_tests and env:
        sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-m", "realdata", "-v"], cwd=ROOT, env={**os.environ, **env}))


if __name__ == "__main__":
    main()
