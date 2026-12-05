"""E-SPIKE-X v0.8: transparent PV and BESS physical replay primitives.

Research simulation only. No controller or operational result is implied.
No hidden SOC reset, grid charging, or energy creation is allowed.
"""
from dataclasses import dataclass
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

def pv_ac_kw(ghi, plant=Plant()):
    """Illustrative horizontal-array PVWatts-like GHI->AC conversion.

    Uses assumed ambient/cell temperature; not a measured plant model.
    """
    g = np.maximum(np.asarray(ghi, dtype=float), 0.)
    if not np.all(np.isfinite(g)):
        raise ValueError("Non-finite GHI")
    tc = plant.ambient_c + (plant.noct_c - 20.) * g / 800.
    pdc = np.maximum(0., plant.pdc_kw * (g / 1000.) *
                     (1. + plant.gamma * (tc - 25.)) * (1. - plant.losses))
    pdc0 = plant.pac_kw / plant.eta_nom
    zeta = pdc / pdc0
    # PVWatts inverter expression; zero irradiance has zero AC output.
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = plant.eta_nom / plant.eta_ref * (
            -0.0162 * zeta - 0.0059 / zeta + 0.9858)
    pac = np.where(zeta > 0., pdc * eta, 0.)
    return np.minimum(plant.pac_kw, np.maximum(0., pac))

class BatteryState:
    """AC-coupled storage state; every step has explicit energy accounting."""
    def __init__(self, config=Battery()):
        self.cfg = config
        self.energy_kwh = config.capacity_kwh * config.soc_initial
        self.charge_kwh = 0.
        self.discharge_kwh = 0.
        self.loss_kwh = 0.

    @property
    def soc(self):
        return self.energy_kwh / self.cfg.capacity_kwh

    def step(self, pv_kw, target_kw, dt_h=1./60.):
        """Track a nonnegative grid target using PV, battery, and curtailment.

        Returns realized grid, battery AC flows, curtailed PV, shortfall, SOC.
        Cannot charge from grid; cannot charge and discharge simultaneously.
        """
        cfg = self.cfg
        if not all(np.isfinite(v) for v in (pv_kw, target_kw, dt_h)):
            raise ValueError("Non-finite step input")
        if pv_kw < 0 or target_kw < 0 or dt_h <= 0:
            raise ValueError("Invalid step input")
        eta = sqrt(cfg.eta_roundtrip)
        e0 = self.energy_kwh
        charge = discharge = curtail = shortfall = 0.
        if pv_kw >= target_kw:
            charge = min(pv_kw - target_kw, cfg.power_kw,
                         (cfg.soc_max * cfg.capacity_kwh - e0) / (eta * dt_h))
            charge = max(0., charge)
            curtail = pv_kw - target_kw - charge
            grid = target_kw
            self.energy_kwh += eta * charge * dt_h
            self.charge_kwh += charge * dt_h
            self.loss_kwh += (1. - eta) * charge * dt_h
        else:
            discharge = min(target_kw - pv_kw, cfg.power_kw,
                            (e0 - cfg.soc_min * cfg.capacity_kwh) * eta / dt_h)
            discharge = max(0., discharge)
            grid = pv_kw + discharge
            shortfall = target_kw - grid
            self.energy_kwh -= discharge * dt_h / eta
            self.discharge_kwh += discharge * dt_h
            self.loss_kwh += (1. / eta - 1.) * discharge * dt_h
        tol = 1e-7
        if not cfg.soc_min - tol <= self.soc <= cfg.soc_max + tol:
            raise AssertionError("SOC bounds violated")
        if abs((pv_kw + discharge) - (grid + charge + curtail)) > tol:
            raise AssertionError("AC power conservation violated")
        if abs(self.energy_kwh - (e0 + eta*charge*dt_h -
                                   discharge*dt_h/eta)) > tol:
            raise AssertionError("Stored energy conservation violated")
        return dict(grid_kw=grid, charge_kw=charge, discharge_kw=discharge,
                    curtailed_kw=curtail, shortfall_kw=shortfall,
                    soc=self.soc, energy_kwh=self.energy_kwh)

def minute_ramp_excess(grid_kw, limit_kw_per_min):
    p = np.asarray(grid_kw, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)):
        raise ValueError("Grid series must be finite 1-D")
    if limit_kw_per_min < 0:
        raise ValueError("Invalid ramp limit")
    return np.maximum(np.abs(np.diff(p)) - limit_kw_per_min, 0.)

def terminal_energy_adjustment_ac_kwh(state):
    """Informational AC-equivalent energy debit/credit, not grid charging."""
    delta = state.energy_kwh - state.cfg.capacity_kwh * state.cfg.soc_initial
    eta = sqrt(state.cfg.eta_roundtrip)
    return delta * eta if delta >= 0 else delta / eta
