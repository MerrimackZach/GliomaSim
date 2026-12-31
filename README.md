# GliomaSim

A computational model of glioblastoma growth and treatment response, used
to compare treatment schedules in silico.

## Motivation

Glioblastoma recurs almost universally at the margin of the resection
cavity, because tumour cells migrate beyond the region visible on MRI.
This project models that invasion explicitly and asks how different
treatment schedules affect the outcome.

![Untreated invasion](figures/growth_snapshots.png)

The cyan contour is the imaging detection threshold. The faint halo
outside it is modelled cells that exist but would not appear on a scan —
the reason a resection to the visible margin leaves disease behind.

## Model structure

**Invasion.** A Fisher-KPP reaction-diffusion model,

```
dc/dt = D * laplacian(c) + rho * c * (1 - c)
```

where `c` is cell density normalised to carrying capacity, `D` is the
migration coefficient and `rho` the net proliferation rate.

**Anisotropic invasion.** `D` generalises to a tensor field, so migration
follows white-matter fibres:

```
dc/dt = div(D(x) grad c) + rho * c * (1 - c)
D = D_perp * I + (D_parallel - D_perp) * (v outer v)
```

**Treatment.** Radiotherapy uses the linear-quadratic model,
`S = exp(-(alpha*d + beta*d^2))`, applied inside a planning target volume.
Temozolomide is a systemic log-kill scaled by MGMT promoter methylation
status.

**Resistance.** Two coupled populations — treatment-sensitive and
stem-like resistant — sharing one carrying capacity. The resistant
population divides more slowly but largely survives treatment, so
maximal therapy selects for it.

**Drug delivery.** Molecular descriptors are scored for central-nervous-
system penetration, and that score sets how much drug effect reaches
tissue behind an intact blood-brain barrier. In the enhancing core the
barrier is disrupted and delivery is high; across the invasive margin it
falls to whatever the compound's penetration allows.

## Status

**v1 — isotropic invasion and standard of care — complete**

- [x] Fisher-KPP solver with zero-flux boundaries
- [x] Validated against the analytic wave speed `v = 2*sqrt(D*rho)`
- [x] Radiotherapy (linear-quadratic) and temozolomide with MGMT status
- [x] Protocol variants: hypofractionated, dose-dense, extended adjuvant
- [x] Radiation margin sweep

**v2 — anatomy and focal therapy — partly complete**

- [x] Diffusion-tensor field with white-matter tracts
- [x] Tract-following invasion, validated by principal-axis orientation
- [ ] Load real DTI data in place of synthetic tracts
- [ ] Laser interstitial thermal therapy (LITT) with fibre placement search
- [ ] Three-dimensional domain

**v3 — resistance and in-silico trials — partly complete**

- [x] Resistant stem-like compartment with shared carrying capacity
- [x] Adaptive therapy controller with hysteresis band
- [ ] Virtual patient cohort
- [ ] Sensitivity analysis across the parameter ranges

**v4 — molecular screening — partly complete**

- [x] CNS MPO scoring from molecular descriptors
- [x] Descriptors computed from SMILES with RDKit, cross-checked
      against reference molecular weights
- [x] Barrier-limited, spatially varying drug delivery
- [ ] P-glycoprotein efflux prediction
- [ ] Target potency from ChEMBL bioactivity data

## Findings so far

These are model outputs under the stated assumptions, not clinical
claims. See Limitations.

**Radiation margins saturate.** Expanding the planning target beyond
about 10 mm adds no benefit, because a 10 mm margin already encloses
99.4% of tumour cells at planning time. Going from 10 mm to 20 mm buys
0.6 percentage points of coverage and triples the healthy tissue
irradiated (552 to 1742 mm^2).

**MGMT status changes which protocol wins.** Extended adjuvant
temozolomide gains 108 days over standard Stupp for methylated tumours
and essentially nothing for unmethylated ones.

![Schedule experiments](figures/schedule_experiments.png)

**Invasion follows white matter.** With a tensor diffusion field the
tumour elongates to an axis ratio of 2.75, oriented within two degrees of
the fibre direction, against 1.00 for the isotropic model.

![Anisotropic invasion](figures/anisotropic_invasion.png)

**Adaptive therapy spares drug rather than extending control.** Holding
tumour burden in a band instead of dosing continuously gave 23% fewer
temozolomide days for 18 days' longer control — a small gain in time, a
substantial reduction in exposure. The trend is monotone across three
containment thresholds.

![Adaptive therapy](figures/adaptive_therapy.png)

**Penetration predicts which drugs work, and the model recovers that
without being told.** Scoring five compounds on molecular descriptors
alone, then running each through the tissue model with barrier-limited
delivery:

| compound | CNS MPO | time to progression |
|---|---|---|
| carmustine | 5.83 | 340 d |
| lomustine | 5.71 | 333 d |
| temozolomide | 5.21 | 308 d |
| erlotinib | 4.68 | 286 d |
| regorafenib | 2.21 | 194 d |
| *uniform delivery (barrier ignored)* | *--* | *389 d* |

The three compounds at the top are the drugs actually used in
glioblastoma; the two below them are agents that failed in trials. The
model is given only molecular weight, lipophilicity, polar surface area
and hydrogen-bond donor count. Every compound underperforms the
barrier-free baseline, because the invasive margin never receives full
exposure.

Erlotinib is a deliberate false positive and the most informative entry:
it scores well on passive-diffusion grounds yet failed clinically,
because it is a P-glycoprotein efflux substrate. CNS MPO cannot see
transporters. It is kept in the set for exactly that reason.

![Drug screening](figures/drug_screening.png)

A note on method: anisotropy was expected to make the radiation margin
matter, measured by time to progression. It did not — both models
saturate at 10 mm, because a uniform margin expands in every direction
and still covers an elongated tumour. The effect appears only when the
metric changes to healthy tissue irradiated. The original prediction was
wrong and the first metric was the wrong one.

## Limitations

- Parameters are plausible literature-scale estimates, **not calibrated
  fits**. No quantitative result here should be taken at face value until
  the sensitivity analysis is done.
- The domain is a two-dimensional slice. Tract-following invasion and any
  focal therapy are inherently three-dimensional.
- White-matter tracts are synthetic, not patient DTI.
- No immune compartment, no oedema, no mass effect, no angiogenesis.
- CNS MPO models passive diffusion only. It is blind to efflux
  transporters, active uptake and metabolism, and the mapping from score
  to brain exposure here is a ranking heuristic, not a
  pharmacokinetic estimate.
- This model predicts *relative* outcomes between schedules for virtual
  patients built from population-level parameters. It is a research and
  educational project. It is **not clinical decision support** and is not
  calibrated to any individual patient.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python3 -m pytest tests/ -q            # 24 tests

python scripts/run_growth.py           # growth + wave-speed validation
python scripts/make_animations.py      # 2D and 3D-surface animations
python scripts/compare_treatments.py   # standard of care scenarios
python scripts/schedule_experiments.py # protocol and margin comparison
python scripts/anisotropic_invasion.py # tract-following invasion
python scripts/adaptive_therapy.py     # adaptive vs continuous dosing
python scripts/drug_screening.py       # CNS penetration and delivery
python scripts/rebuild_compounds.py    # recompute descriptors from SMILES
```

`rebuild_compounds.py` regenerates `src/gliomasim/compounds.py` from
`reference/compounds.csv`. Edit the CSV, not the module. Add `--write`
to apply; it refuses to write while any compound fails its mass check.

Figures are written to `figures/`.

## Repository layout

```
src/gliomasim/
    grid.py          spatial domain, millimetre coordinates
    growth.py        Fisher-KPP solver, isotropic and tensor
    tissue.py        diffusion tensors and white-matter tracts
    treatment.py     linear-quadratic radiotherapy, temozolomide, schedules
    protocols.py     named protocol variants, biologically effective dose
    populations.py   two-population resistance model and controllers
    pharmacology.py  CNS MPO scoring and barrier-limited delivery
    compounds.py     generated compound set (do not edit by hand)
    simulation.py    growth and treatment combined
    metrics.py       burden, visible area, equivalent radius
    viz.py           animations
reference/           compound SMILES and reference masses
scripts/             runnable experiments
tests/               property tests for the solver and treatment models
```

## Licence

MIT
