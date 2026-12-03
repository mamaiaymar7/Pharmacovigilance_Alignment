"""Data helper.

    python scripts/download_public_data.py              # list every source with its link
    python scripts/download_public_data.py --fetch      # download SIDER (open) into data/
    python scripts/download_public_data.py --open meddra snomed drugbank   # open the registration pages in the browser
"""
import argparse
import os
import sys
import urllib.request
import webbrowser

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pharmaalign.sources import DATA_SOURCES, print_sources  # noqa: E402

# Direct links (also in pharmaalign/sources.py)
SIDER_URL = "http://sideeffects.embl.de/media/download/meddra_all_se.tsv.gz"
SIDER_MIRROR = "https://zenodo.org/records/7877720"
MEDDRA_URL = "https://www.meddra.org"
SNOMED_URL = "https://www.nlm.nih.gov/healthit/snomedct/international.html"
UMLS_SIGNUP_URL = "https://uts.nlm.nih.gov/uts/signup-login"
DRUGBANK_URL = "https://go.drugbank.com/releases"
FAERS_URL = "https://open.fda.gov/data/downloads/"
TAC2017_URL = "https://bionlp.nlm.nih.gov/tac2017adversereactions/"
OAEI_LARGEBIO_URL = "https://www.cs.ox.ac.uk/isg/projects/SEALS/oaei/"

OUT = os.path.join(os.path.dirname(__file__), "..", "data")


def fetch(key: str) -> None:
    s = DATA_SOURCES[key]
    os.makedirs(OUT, exist_ok=True)
    dest = os.path.join(OUT, s["file"])
    if os.path.exists(dest):
        print("already there:", dest)
        return
    print("downloading", s["download"])
    try:
        urllib.request.urlretrieve(s["download"], dest)
        print("saved", os.path.abspath(dest))
        print(f"set {s['env']}={os.path.abspath(dest)}")
    except Exception as e:
        print(f"  failed ({e}); download manually from {s['page']} or {s['mirror']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download the open files (SIDER)")
    ap.add_argument("--open", nargs="*", metavar="KEY", help="open source pages in the browser")
    a = ap.parse_args()
    if a.fetch:
        fetch("sider")
    elif a.open is not None:
        for k in a.open or DATA_SOURCES:
            webbrowser.open(DATA_SOURCES[k]["page"])
    else:
        print_sources()


if __name__ == "__main__":
    main()
