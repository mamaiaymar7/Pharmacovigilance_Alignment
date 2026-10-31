from __future__ import annotations
import numpy as np

from .features import FeatureTable


def export_sssom(path: str, ft: FeatureTable, scores: np.ndarray, keep: np.ndarray,
                 subject_prefix: str = "meddra", object_prefix: str = "snomed") -> int:
    """Code-to-code correspondences only (no licensed labels), SSSOM/TSV with a minimal YAML header."""
    header = [
        "#curie_map:",
        "#  meddra: https://identifiers.org/meddra/",
        "#  snomed: http://snomed.info/id/",
        "#  skos: http://www.w3.org/2004/02/skos/core#",
        "#  semapv: https://w3id.org/semapv/vocab/",
        "#mapping_set_id: https://example.org/pharmaalign/mapping-set",
        "#license: https://creativecommons.org/licenses/by/4.0/",
    ]
    n = 0
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(header) + "\n")
        f.write("subject_id\tpredicate_id\tobject_id\tmapping_justification\tconfidence\n")
        for s, t, sc, k in zip(ft.src, ft.tgt, scores, keep):
            if k:
                f.write(f"{subject_prefix}:{s}\tskos:closeMatch\t{object_prefix}:{t}\tsemapv:CompositeMatching\t{sc:.4f}\n")
                n += 1
    return n
