"""Named treatment protocols to compare against standard of care."""

from .treatment import Event, stupp_schedule


def biologically_effective_dose(dose_per_fraction, n_fractions, alpha_beta=10.0):
    """BED = n*d*(1 + d/(alpha/beta)), in Gy_alpha/beta.

    Lets you compare radiotherapy schedules with different fraction sizes
    on a common scale, since total dose alone is misleading.
    """
    return n_fractions * dose_per_fraction * (1 + dose_per_fraction / alpha_beta)


def protocols() -> dict[str, list[Event]]:
    """Schedule variants, all starting four weeks after surgery."""
    return {
        "standard Stupp": stupp_schedule(),
        "hypofractionated RT": stupp_schedule(
            rt_dose_gy=2.67, rt_fractions=15
        ),
        "dose-dense TMZ": stupp_schedule(
            adjuvant_days_on=21, cycle_days=28.0
        ),
        "extended adjuvant": stupp_schedule(adjuvant_cycles=12),
        "RT only": [e for e in stupp_schedule() if e.kind == "rt"],
        "TMZ only": [e for e in stupp_schedule() if e.kind == "tmz"],
    }
