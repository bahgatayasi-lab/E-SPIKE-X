"""Fixed 6 x 10-minute MILP controller; only the forecast changes across methods."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from math import sqrt
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from physics import Plant, Battery, pv_ac_kw

@dataclass(frozen=True)
class Control:
    horizon_steps: int = 6
    step_minutes: int = 10
    ramp_weight: float = 1000.0
    shortfall_weight: float = 1000.0
    curtailment_weight: float = 1.0
    throughput_weight: float = 0.01
    terminal_weight: float = 0.25
    mip_rel_gap: float = 1e-8
    solver_time_limit_seconds: float = 60.0
    feasibility_tolerance_pu: float = 2e-6


def planning_blocks(current_ghi: float, four_predictions, plant=Plant()):
    """Explicit interpolation assumption, not a verified 1-minute forecast.

    Minute-block midpoints preserve the endpoint-average convention in the MPC.
    No future measured GHI is an argument to this function.
    """
    nodes=np.asarray([current_ghi, *four_predictions], dtype=float)
    if nodes.shape != (5,) or not np.isfinite(nodes).all():
        raise ValueError('Need current GHI and four finite forecast nodes')
    path=np.interp(np.arange(60,dtype=float)+.5, [0,10,20,30,60], nodes)
    return pv_ac_kw(path,plant).reshape(6,10).mean(axis=1)


class MPC:
    """Endpoint targets, block-average energy, soft ramp and shortfall constraints.

    Variables per step: grid endpoint g, AC charge c, discharge d, curtailment u,
    tracking shortfall s, stored energy e, ramp-up a, ramp-down b, binary z.
    Power in p.u. of plant AC capacity; energy in kWh / kW_AC.
    """
    def __init__(self, battery=Battery(), ramp_kw_per_min=10.0,
                 plant=Plant(), control=Control()):
        self.battery, self.plant, self.control=battery,plant,control
        if not np.isfinite(ramp_kw_per_min) or ramp_kw_per_min<=0:
            raise ValueError('Invalid ramp limit')
        self.ramp=float(ramp_kw_per_min)
        n=control.horizon_steps
        if n!=6 or control.step_minutes!=10:
            raise ValueError('The locked protocol requires six 10-minute blocks')
        self.n=n; self.nvar=9*n+1
        self.ix={key:np.arange(j*n,(j+1)*n) for j,key in enumerate('gcdus eabz'.replace(' ',''))}
        self.terminal=9*n
        self.dt=control.step_minutes/60
        self.eta=sqrt(battery.eta_roundtrip)
        self.scale=plant.pac_kw
        self.power=battery.power_kw/self.scale
        self.emin=battery.capacity_kwh*battery.soc_min/self.scale
        self.emax=battery.capacity_kwh*battery.soc_max/self.scale
        self.eref=battery.capacity_kwh*battery.soc_initial/self.scale
        self.objective=np.zeros(self.nvar)
        for key,weight in [('a',control.ramp_weight),('b',control.ramp_weight),
            ('s',control.shortfall_weight*self.dt),('u',control.curtailment_weight*self.dt),
            ('c',control.throughput_weight*self.dt),('d',control.throughput_weight*self.dt)]:
            self.objective[self.ix[key]]=weight
        self.objective[self.terminal]=control.terminal_weight
        self.low=np.zeros(self.nvar); self.high=np.full(self.nvar,np.inf)
        self.high[self.ix['g']]=1.; self.high[self.ix['c']]=self.power
        self.high[self.ix['d']]=self.power; self.high[self.ix['z']]=1.
        self.low[self.ix['e']]=self.emin; self.high[self.ix['e']]=self.emax
        self.integrality=np.zeros(self.nvar,dtype=int);self.integrality[self.ix['z']]=1
        # Constraint matrices are assembled once; dynamic right-hand sides below.
        rows=[]; lower=[]; upper=[]; self.dynamic=[]
        def row(entries,lb=-np.inf,ub=np.inf,kind=None,k=None):
            r=np.zeros(self.nvar)
            for idx,v in entries:r[idx]+=v
            rows.append(r);lower.append(lb);upper.append(ub)
            if kind:self.dynamic.append((len(rows)-1,kind,k))
        I=self.ix
        for k in range(n):
            # mean grid target - shortfall = PV + discharge - charge - curtailment
            terms=[(I['g'][k],.5),(I['s'][k],-1),(I['d'][k],-1),
                   (I['c'][k],1),(I['u'][k],1)]
            if k:terms.append((I['g'][k-1],.5))
            row(terms,0,0,'balance',k)
            terms=[(I['e'][k],1),(I['c'][k],-self.dt*self.eta),
                   (I['d'][k],self.dt/self.eta)]
            if k:terms.append((I['e'][k-1],-1))
            row(terms,0,0,'energy',k)
            row([(I['c'][k],1),(I['z'][k],-self.power)],ub=0)
            row([(I['d'][k],1),(I['z'][k],self.power)],ub=self.power)
            row([(I['c'][k],1),(I['u'][k],1)],ub=0,kind='pv_available',k=k)
            terms=[(I['s'][k],1),(I['g'][k],-.5)]
            if k:terms.append((I['g'][k-1],-.5))
            row(terms,ub=0,kind='shortfall',k=k)
            terms=[(I['g'][k],1),(I['a'][k],-1)]
            if k:terms.append((I['g'][k-1],-1))
            row(terms,ub=0,kind='rampup',k=k)
            terms=[(I['g'][k],-1),(I['b'][k],-1)]
            if k:terms.append((I['g'][k-1],1))
            row(terms,ub=0,kind='rampdown',k=k)
        row([(I['e'][-1],1),(self.terminal,-1)],ub=self.eref)
        row([(I['e'][-1],-1),(self.terminal,-1)],ub=-self.eref)
        self.A=np.stack(rows);self.lb=np.asarray(lower);self.ub=np.asarray(upper)

    def solve(self, forecast_block_pv_kw, energy_kwh, previous_grid_kw):
        pv=np.asarray(forecast_block_pv_kw,dtype=float)/self.scale
        e=float(energy_kwh)/self.scale;p=float(previous_grid_kw)/self.scale
        if pv.shape!=(6,) or not np.isfinite(pv).all() or np.any(pv < -1e-10) or np.any(pv>1+1e-10):
            raise ValueError('Invalid six-block modeled PV forecast')
        if not np.isfinite(e) or not self.emin-1e-9<=e<=self.emax+1e-9:
            raise ValueError('MPC initial energy out of bounds')
        if not np.isfinite(p) or not -1e-10<=p<=1+1e-10:
            raise ValueError('MPC previous grid out of bounds')
        lb=self.lb.copy();ub=self.ub.copy()
        R=self.ramp*10/self.scale
        for idx,kind,k in self.dynamic:
            if kind=='balance':lb[idx]=ub[idx]=pv[k]-(.5*p if k==0 else 0)
            elif kind=='energy':lb[idx]=ub[idx]=e if k==0 else 0.
            elif kind=='pv_available':ub[idx]=pv[k]
            elif kind=='shortfall':ub[idx]=.5*p if k==0 else 0.
            elif kind=='rampup':ub[idx]=R+(p if k==0 else 0.)
            elif kind=='rampdown':ub[idx]=R-(p if k==0 else 0.)
        result=milp(c=self.objective,integrality=self.integrality,
                    bounds=Bounds(self.low,self.high),constraints=LinearConstraint(self.A,lb,ub),
                    options={'disp':False,'presolve':True,'mip_rel_gap':self.control.mip_rel_gap,
                             'time_limit':self.control.solver_time_limit_seconds})
        if not result.success or result.status!=0 or result.x is None:
            raise RuntimeError('MPC solve failed; no silent fallback: '+str(result.message))
        x=np.asarray(result.x);ax=self.A@x
        residual=max(float(np.max(np.maximum(lb-ax,0))),float(np.max(np.maximum(ax-ub,0))),
                     float(np.max(np.maximum(self.low-x,0))),float(np.max(np.maximum(x-self.high,0))))
        z=x[self.ix['z']]
        if residual>self.control.feasibility_tolerance_pu or np.max(abs(z-np.rint(z)))>1e-5:
            raise RuntimeError('MPC returned an infeasible/integrality-invalid solution')
        g=np.clip(x[self.ix['g']]*self.scale,0,self.scale)
        # Midpoint sampling matches the mean-of-endpoint energy convention exactly.
        target=previous_grid_kw+(g[0]-previous_grid_kw)*(np.arange(10)+.5)/10
        return dict(target_kw=target, grid_endpoints_kw=g,
            planned_charge_kw=x[self.ix['c']]*self.scale,
            planned_discharge_kw=x[self.ix['d']]*self.scale,
            planned_curtailment_kw=x[self.ix['u']]*self.scale,
            planned_shortfall_kw=x[self.ix['s']]*self.scale,
            planned_energy_kwh=x[self.ix['e']]*self.scale,
            ramp_slack_sum_kw=float(np.sum(x[self.ix['a']]+x[self.ix['b']])*self.scale),
            planned_shortfall_kwh=float(np.sum(x[self.ix['s']])*self.scale*self.dt),
            objective=float(result.fun),max_feasibility_residual_pu=residual,
            mip_gap=float(getattr(result,'mip_gap',0.0)),solver_status=int(result.status))
