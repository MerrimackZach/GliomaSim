"""Two-population model: treatment-sensitive and treatment-resistant cells.

Glioblastoma contains a stem-like subpopulation that divides more slowly
but survives radiotherapy and chemotherapy far better. Modelling only one
population lets enough treatment eradicate the tumour, which real
glioblastoma essentially never does. Two populations fix that, and they
make competition between them explicit, which is what adaptive therapy
exploits.
"""

from dataclasses import dataclass, field

import numpy as np

from .growth import laplacian, tensor_divergence


@dataclass
class PopulationParams:
    """Growth and resistance of the two compartments.

    rho_s, rho_r : proliferation rates, 1/day. Stem-like cells cycle more
                   slowly, which is part of why they survive treatment
                   aimed at dividing cells.
    D_s, D_r     : migration coefficients, mm^2/day.
    resistant_fraction : share of cells that are stem-like at diagnosis.
    rt_sensitivity, tmz_sensitivity : what fraction of the sensitive
                   population's kill exponent applies to resistant cells.
                   0 means fully resistant, 1 means no difference.
    differentiation : rate at which resistant cells produce sensitive
                   daughters, 1/day.
    """

    rho_s: float = 0.030
    rho_r: float = 0.012
    D_s: float = 0.150
    D_r: float = 0.150
    resistant_fraction: float = 0.01
    rt_sensitivity: float = 0.30
    tmz_sensitivity: float = 0.10
    differentiation: float = 0.002


@dataclass
class State:
    """The two density fields. `total` is what imaging would see."""

    S: np.ndarray
    R: np.ndarray

    @property
    def total(self) -> np.ndarray:
        return self.S + self.R

    @property
    def resistant_fraction(self) -> float:
        t = self.total.sum()
        return float(self.R.sum() / t) if t > 0 else 0.0

    def copy(self) -> "State":
        return State(self.S.copy(), self.R.copy())


def initial_state(c0, p: PopulationParams) -> State:
    """Split an initial density field into the two compartments."""
    return State(S=c0 * (1 - p.resistant_fraction), R=c0 * p.resistant_fraction)


def max_stable_dt(p: PopulationParams, dx: float, tensor=None,
                  safety: float = 0.3) -> float:
    if tensor is not None:
        d_max = tensor.max_eigenvalue
        safety = min(safety, 0.2)
    else:
        d_max = max(p.D_s, p.D_r)
    return safety * dx**2 / (4.0 * d_max)


def step(state: State, p: PopulationParams, dt: float, dx: float,
         tensor=None) -> State:
    """One forward-Euler step for both populations.

    The two share one carrying capacity: the logistic brake uses the
    *combined* density. That coupling is the whole point. Sensitive cells
    crowd out resistant ones, so wiping out the sensitive population
    releases the brake and lets the resistant one expand.
    """
    total = state.S + state.R
    crowding = 1.0 - total

    if tensor is not None:
        diff_s = tensor_divergence(state.S, tensor, dx)
        diff_r = tensor_divergence(state.R, tensor, dx)
    else:
        diff_s = p.D_s * laplacian(state.S, dx)
        diff_r = p.D_r * laplacian(state.R, dx)

    transfer = p.differentiation * state.R

    dS = diff_s + p.rho_s * state.S * crowding + transfer
    dR = diff_r + p.rho_r * state.R * crowding - transfer

    return State(
        S=np.clip(state.S + dt * dS, 0.0, 1.0),
        R=np.clip(state.R + dt * dR, 0.0, 1.0),
    )


def apply_kill(state: State, sf_sensitive: float, resistance: float,
               mask=None) -> State:
    """Apply a kill with reduced effect on the resistant population.

    If sensitive cells survive at fraction S = exp(-k), resistant cells
    survive at exp(-k * resistance) = S ** resistance. A resistance of 0
    means completely spared; 1 means equally killed.
    """
    sf_resistant = sf_sensitive**resistance
    if mask is None:
        return State(state.S * sf_sensitive, state.R * sf_resistant)
    return State(
        np.where(mask, state.S * sf_sensitive, state.S),
        np.where(mask, state.R * sf_resistant, state.R),
    )


# --------------------------------------------------------------------
# Running the two-population model under treatment
# --------------------------------------------------------------------

@dataclass
class PopResult:
    times: np.ndarray
    burden: np.ndarray
    radius: np.ndarray
    resistant_fraction: np.ndarray
    tmz_days: list
    frames: list
    frame_times: np.ndarray

    def time_to_progression(self, baseline_radius, growth_mm=5.0):
        over = np.where(self.radius >= baseline_radius + growth_mm)[0]
        return float(self.times[over[0]]) if len(over) else None


def simulate_populations(state0, p, patient, dx, days, events=None,
                         controller=None, tensor=None, dt=None,
                         record_every_days=10.0, drug_score=None):
    """Run both populations forward under treatment.

    Two ways to drive treatment:

    `events`     — a fixed schedule, as in the single-population model.
    `controller` — a function called once a day with
                   (day, state, baseline_burden) that returns True to give
                   temozolomide that day. This is how adaptive therapy is
                   expressed: dosing responds to tumour burden instead of
                   following a calendar.

    `drug_score` — a CNS MPO score. When given, chemotherapy kill varies
                   in space according to blood-brain-barrier penetration
                   instead of acting uniformly everywhere.
    """
    from .metrics import burden as burden_of, equivalent_radius
    from .pharmacology import spatial_survival
    from .treatment import lq_survival, planning_target_mask, tmz_survival

    def chemo_survival(state):
        """Uniform, or spatially varying when a drug score is supplied."""
        if drug_score is None:
            return tmz_survival(patient.tmz)
        return spatial_survival(state.total, patient.tmz.k, drug_score)

    events = events or []
    if dt is None:
        dt = max_stable_dt(p, dx, tensor)

    pending = sorted(events, key=lambda e: e.day)
    ei = 0

    n_steps = int(np.ceil(days / dt))
    record_every = max(1, int(round(record_every_days / dt)))

    st = state0.copy()
    baseline_burden = burden_of(st.total, dx)
    baseline_cells = float(st.total.sum())   # raw units for the controller
    target = None
    last_decision_day = -1
    tmz_days = []

    times, burdens, radii, rfrac = [0.0], [baseline_burden], [
        equivalent_radius(st.total, dx)
    ], [st.resistant_fraction]
    frames, frame_times = [st.total.copy()], [0.0]

    for i in range(1, n_steps + 1):
        t = i * dt
        st = step(st, p, dt, dx, tensor)

        # scheduled events
        while ei < len(pending) and pending[ei].day <= t:
            ev = pending[ei]
            if ev.kind == "rt":
                if target is None:
                    target = planning_target_mask(st.total, dx,
                                                  patient.margin_mm)
                st = apply_kill(
                    st, lq_survival(ev.dose_gy, patient.radiation),
                    p.rt_sensitivity, mask=target,
                )
            elif ev.kind == "tmz":
                st = apply_kill(st, chemo_survival(st), p.tmz_sensitivity)
            ei += 1

        # feedback-driven dosing, decided once per whole day
        if controller is not None:
            day = int(t)
            if day > last_decision_day:
                last_decision_day = day
                if controller(day, st, baseline_cells):
                    st = apply_kill(st, chemo_survival(st), p.tmz_sensitivity)
                    tmz_days.append(day)

        times.append(t)
        burdens.append(burden_of(st.total, dx))
        radii.append(equivalent_radius(st.total, dx))
        rfrac.append(st.resistant_fraction)
        if i % record_every == 0 or i == n_steps:
            frames.append(st.total.copy())
            frame_times.append(t)

    return PopResult(
        times=np.array(times),
        burden=np.array(burdens),
        radius=np.array(radii),
        resistant_fraction=np.array(rfrac),
        tmz_days=tmz_days,
        frames=frames,
        frame_times=np.array(frame_times),
    )


def adaptive_controller(start_day=28.0, upper=1.0, lower=0.5):
    """Adaptive therapy: dose only while burden is above a target band.

    Treat when burden rises above `upper` times its starting value; stop
    once it falls below `lower` times. The aim is not maximum kill but
    keeping a sensitive population alive to compete with the resistant
    one, so the resistant population never gets a free run.
    """
    state = {"on": False}

    def decide(day, st, baseline):
        if day < start_day:
            return False
        return _band(state, float(st.total.sum()), baseline, upper, lower)

    return decide


def _band(state, current, baseline, upper, lower):
    """Hysteresis: switch on above `upper`, off below `lower`."""
    ratio = current / baseline if baseline else 0.0
    if state["on"] and ratio < lower:
        state["on"] = False
    elif not state["on"] and ratio > upper:
        state["on"] = True
    return state["on"]


def continuous_controller(start_day=28.0):
    """Maximum-tolerated-dose comparator: treat every day, always."""
    def decide(day, st, baseline):
        return day >= start_day
    return decide
