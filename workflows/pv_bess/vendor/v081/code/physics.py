"""Hypothetical horizontal PV and AC-coupled BESS; all powers in kW.

PVWatts v5 DC and inverter equations, with explicitly assumed temperature/losses.
This is a research replay, not an identified or commissioned real plant.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from math import sqrt
import numpy as np

@dataclass(frozen=True)
class Plant:
    pdc_kw: float = 1200.0
    pac_kw: float = 1000.0
    losses: float = 0.14
    gamma: float = -0.004
    eta_nom: float = 0.96
    eta_ref: float = 0.9637
    ambient_c: float = 20.0
    noct_c: float = 45.0

@dataclass(frozen=True)
class Battery:
    capacity_kwh: float = 500.0
    power_kw: float = 500.0
    soc_min: float = 0.20
    soc_max: float = 0.80
    soc_initial: float = 0.50
    eta_roundtrip: float = 0.90

    def __post_init__(self):
        values = asdict(self)
        if not all(np.isfinite(v) for v in values.values()):
            raise ValueError('Nonfinite battery specification')
        if self.capacity_kwh <= 0 or self.power_kw <= 0:
            raise ValueError('Battery energy and power must be positive')
        if not 0 <= self.soc_min <= self.soc_initial <= self.soc_max <= 1:
            raise ValueError('Invalid SOC specification')
        if not 0 < self.eta_roundtrip <= 1:
            raise ValueError('Invalid battery efficiency')


def pv_ac_kw(ghi, plant: Plant = Plant()):
    """Use GHI as effective POA only for the declared horizontal-array model."""
    raw = np.asarray(ghi, dtype=float)
    if not np.all(np.isfinite(raw)):
        raise ValueError('Nonfinite GHI; no silent imputation')
    g = np.maximum(raw, 0.0)
    tc = plant.ambient_c + (plant.noct_c - 20.0) * g / 800.0
    pdc = np.maximum(0.0, plant.pdc_kw * g / 1000.0 *
                     (1.0 + plant.gamma * (tc - 25.0)) * (1.0-plant.losses))
    pdc0 = plant.pac_kw / plant.eta_nom
    z = pdc / pdc0
    # Algebraic equivalent of eta(z)*Pdc, avoiding the removable z=0 singularity.
    pac = (plant.eta_nom / plant.eta_ref) * (
        -0.0162 * pdc * z - 0.0059 * pdc0 + 0.9858 * pdc)
    return np.clip(pac, 0.0, plant.pac_kw)


class BatteryState:
    def __init__(self, config: Battery = Battery(), energy_kwh: float | None = None):
        self.cfg = config
        self.energy_kwh = (config.capacity_kwh * config.soc_initial
                           if energy_kwh is None else float(energy_kwh))
        if not np.isfinite(self.energy_kwh) or not (
            config.capacity_kwh*config.soc_min-1e-8 <= self.energy_kwh <=
            config.capacity_kwh*config.soc_max+1e-8):
            raise ValueError('Invalid initial or restored battery state')

    @property
    def soc(self):
        return self.energy_kwh / self.cfg.capacity_kwh

    def step(self, pv_kw: float, target_kw: float, dt_h: float = 1/60):
        """Ideal sampled feedback, no import or simultaneous charge/discharge."""
        if not all(np.isfinite(v) for v in (pv_kw, target_kw, dt_h)):
            raise ValueError('Nonfinite feedback input')
        if pv_kw < 0 or target_kw < 0 or dt_h <= 0:
            raise ValueError('Invalid feedback input')
        b = self.cfg
        eta = sqrt(b.eta_roundtrip)
        before = self.energy_kwh
        c = d = curt = short = 0.0
        if pv_kw >= target_kw:
            c = max(0.0, min(pv_kw-target_kw, b.power_kw,
                (b.soc_max*b.capacity_kwh-before)/(eta*dt_h)))
            curt = max(0.0, pv_kw-target_kw-c)
            grid = pv_kw-c-curt
        else:
            d = max(0.0, min(target_kw-pv_kw, b.power_kw,
                (before-b.soc_min*b.capacity_kwh)*eta/dt_h))
            grid = pv_kw+d
            short = max(0.0, target_kw-grid)
        self.energy_kwh = before + (eta*c-d/eta)*dt_h
        loss = ((1-eta)*c+(1/eta-1)*d)*dt_h
        res_p = pv_kw+d-grid-c-curt
        res_e = before+(pv_kw-grid-curt)*dt_h-loss-self.energy_kwh
        if abs(res_p)>1e-7 or abs(res_e)>1e-7:
            raise AssertionError('Physical conservation failure')
        if not b.soc_min-1e-10 <= self.soc <= b.soc_max+1e-10:
            raise AssertionError('SOC limit failure')
        if min(c,d)>1e-7 or c>pv_kw+1e-7:
            raise AssertionError('Grid charging or simultaneous flows')
        return dict(grid_kw=float(grid), charge_kw=float(c), discharge_kw=float(d),
            curtailed_kw=float(curt), shortfall_kw=float(short),
            energy_start_kwh=float(before), energy_end_kwh=float(self.energy_kwh),
            soc=float(self.soc), loss_kwh=float(loss),
            power_residual_kw=float(res_p), energy_residual_kwh=float(res_e))


def terminal_adjustment(energy_kwh: float, b: Battery):
    """AC equivalent terminal credit/debit, NOT a physical restoration action."""
    delta = energy_kwh-b.capacity_kwh*b.soc_initial
    eta = sqrt(b.eta_roundtrip)
    return delta*eta if delta>=0 else delta/eta
