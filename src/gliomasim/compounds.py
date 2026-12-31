"""Seed set of glioblastoma-relevant compounds.

IMPORTANT: these descriptor values were entered by hand as a starting
point and have NOT been checked against a reference database. Before
using any score quantitatively, either recompute the descriptors from
SMILES with `descriptors_from_smiles` (needs RDKit) or pull them from
ChEMBL or PubChem.

logD and pKa are left as None for most entries, which makes the score
fall back to ClogP and skip the basicity term.
"""

from .pharmacology import Descriptors

SEED = [
    # name, mw, clogp, clogd, tpsa, hbd, pka
    Descriptors("temozolomide", 194.15, -0.28, -0.28, 105.9, 1),
    Descriptors("lomustine", 233.70, 2.83, 2.83, 61.8, 2),
    Descriptors("carmustine", 214.05, 1.53, 1.53, 61.8, 2),
    Descriptors("erlotinib", 393.44, 3.20, 3.20, 74.7, 1, pka=5.4),
    Descriptors("everolimus", 958.20, 5.69, 5.69, 204.7, 3),
    Descriptors("regorafenib", 482.82, 4.71, 4.71, 92.4, 3),
]


def by_name(name: str) -> Descriptors:
    for d in SEED:
        if d.name == name:
            return d
    raise KeyError(name)
