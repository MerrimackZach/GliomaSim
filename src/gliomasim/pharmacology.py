"""Linking molecular properties to spatial drug effect.

A compound only kills cells it reaches. In the enhancing tumour core the
blood-brain barrier is disrupted and most drugs get in; at the invasive
margin the barrier is largely intact, so only CNS-penetrant compounds
reach the cells that cause recurrence.

This module turns molecular descriptors into a spatially varying kill
term for the tissue-scale model.

Descriptor calculation needs RDKit:  pip install rdkit
Everything else here works without it.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


# --------------------------------------------------------------------
# Molecular descriptors
# --------------------------------------------------------------------

@dataclass
class Descriptors:
    """The six properties the CNS MPO score is built from.

    mw    : molecular weight, daltons
    clogp : calculated lipophilicity
    clogd : lipophilicity at pH 7.4
    tpsa  : topological polar surface area, square angstroms
    hbd   : hydrogen-bond donor count
    pka   : most basic pKa (None if the compound has no basic centre)
    """

    name: str
    mw: float
    clogp: float
    clogd: float
    tpsa: float
    hbd: int
    pka: Optional[float] = None
    smiles: Optional[str] = None


def descriptors_from_smiles(name: str, smiles: str, clogd=None, pka=None):
    """Compute descriptors with RDKit.

    RDKit gives MW, ClogP, TPSA and HBD directly. It does NOT compute
    logD or pKa, which depend on ionisation state — supply those from a
    reference source, or leave them out and the score will use ClogP as a
    stand-in for ClogD and skip the pKa term.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import Crippen, Descriptors as D, rdMolDescriptors
    except ImportError as exc:                      # pragma: no cover
        raise ImportError(
            "descriptors_from_smiles needs RDKit: pip install rdkit"
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES for {name}: {smiles}")

    clogp = Crippen.MolLogP(mol)
    return Descriptors(
        name=name,
        mw=D.MolWt(mol),
        clogp=clogp,
        clogd=clogp if clogd is None else clogd,
        tpsa=rdMolDescriptors.CalcTPSA(mol),
        hbd=rdMolDescriptors.CalcNumHBD(mol),
        pka=pka,
        smiles=smiles,
    )


# --------------------------------------------------------------------
# CNS MPO score
# --------------------------------------------------------------------
#
# Each descriptor is mapped to a desirability value in [0, 1] and the six
# are summed, giving 0 to 6. Higher means more CNS-drug-like.
#
# NOTE: these breakpoints approximate the published CNS MPO desirability
# functions (Wager et al., ACS Chem Neurosci 2010). Check them against the
# paper before quoting any score as a literature-comparable value.

def _ramp_down(x, good, bad):
    """1.0 at or below `good`, 0.0 at or above `bad`, linear between."""
    if x <= good:
        return 1.0
    if x >= bad:
        return 0.0
    return (bad - x) / (bad - good)


def _plateau(x, rise_start, rise_end, fall_start, fall_end):
    """Trapezoid: 0 outside, 1.0 across the plateau, linear on the flanks."""
    if x <= rise_start or x >= fall_end:
        return 0.0
    if rise_end <= x <= fall_start:
        return 1.0
    if x < rise_end:
        return (x - rise_start) / (rise_end - rise_start)
    return (fall_end - x) / (fall_end - fall_start)


def cns_mpo_score(d: Descriptors) -> float:
    """CNS multiparameter optimisation score, 0 to 6.

    A score of 4 or above is the usual rule of thumb for a compound
    likely to reach useful brain concentrations.
    """
    terms = [
        _ramp_down(d.clogp, 3.0, 5.0),
        _ramp_down(d.clogd, 2.0, 4.0),
        _ramp_down(d.mw, 360.0, 500.0),
        _plateau(d.tpsa, 20.0, 40.0, 90.0, 120.0),
        _ramp_down(d.hbd, 0.5, 3.5),
    ]
    if d.pka is not None:
        terms.append(_ramp_down(d.pka, 8.0, 10.0))
    else:
        # No basic centre: this term is not penalising, so give full credit.
        terms.append(1.0)
    return float(sum(terms))


def unbound_brain_fraction(score: float, floor=0.01, ceiling=0.8) -> float:
    """Crude map from CNS MPO score to the fraction of drug reaching
    tissue behind an intact blood-brain barrier.

    This stands in for Kp,uu — the ratio of unbound brain to unbound
    plasma concentration — which is measured, not predicted. Treat the
    output as a ranking, not a pharmacokinetic estimate.
    """
    frac = np.clip(score / 6.0, 0.0, 1.0)
    return float(floor + (ceiling - floor) * frac**2)


# --------------------------------------------------------------------
# Spatial delivery
# --------------------------------------------------------------------

def delivery_field(c, score, disruption_threshold=0.6, core_fraction=0.9,
                   smooth=None):
    """Fraction of systemic drug effect delivered at each point.

    Where tumour density is above `disruption_threshold` the barrier is
    taken as broken and delivery is `core_fraction`. Elsewhere — which
    includes the entire invasive margin — delivery falls to whatever the
    compound's CNS penetration allows.

    This is what makes a non-penetrant drug look effective on imaging
    while failing to touch the cells that drive recurrence.
    """
    periphery = unbound_brain_fraction(score)
    field = np.where(c >= disruption_threshold, core_fraction, periphery)
    if smooth:
        from scipy import ndimage
        field = ndimage.gaussian_filter(field, smooth)
    return field


def spatial_survival(c, k, score, **kwargs):
    """Surviving fraction at each point for one dose of a drug.

    `k` is the log-kill the compound would achieve with full exposure.
    The delivered kill is scaled pointwise by the delivery field.
    """
    return np.exp(-k * delivery_field(c, score, **kwargs))
