# GliomaSim

A computational model of glioblastoma growth and treatment response,
used to compare treatment schedules in silico.

## Motivation

Glioblastoma recurs almost universally at the margin of the resection
cavity, because tumour cells migrate beyond the region visible on MRI.
This project models that invasion explicitly and asks how different
treatment schedules affect the outcome.

## Model structure

The model has three layers:

1. **Invasion** — a reaction-diffusion model of tumour cell
   proliferation and migration.
2. **Treatment response** — radiation kill via the linear-quadratic
   model, and temozolomide kill scaled by MGMT promoter methylation
   status.
3. **Repopulation** — a treatment-resistant stem-like cell
   compartment that regrows between treatment fractions.

## Roadmap

- [ ] **v1** — isotropic invasion, radiation and temozolomide kill,
      validated against published growth rates
- [ ] **v2** — anisotropic diffusion along white matter tracts;
      laser interstitial thermal therapy (LITT) with placement search
- [ ] **v3** — stem-cell compartment; in-silico comparison of
      treatment schedules with sensitivity analysis

## Scope and limitations

This model predicts *relative* outcomes between treatment schedules
for virtual patients built from population-level parameters. It is a
research and educational project. It is not clinical decision support
and is not calibrated to any individual patient.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Licence

MIT
