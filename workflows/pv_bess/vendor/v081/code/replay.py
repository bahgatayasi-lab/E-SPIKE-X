"""Continuous one-minute replay with immutable daily commit points."""
from __future__ import annotations
from pathlib import Path
import os, time, zipfile, shutil
import numpy as np
import pandas as pd
from common import *
from physics import Plant, Battery, BatteryState, pv_ac_kw, terminal_adjustment
from mpc import MPC, Control, planning_blocks

TRACE_COLUMNS=['pv_kw','target_kw','grid_kw','charge_kw','discharge_kw','curtailed_kw',
 'shortfall_kw','energy_start_kwh','energy_end_kwh','soc','loss_kwh','power_residual_kw',
 'energy_residual_kwh','previous_grid_kw','ramp_delta_kw','ramp_excess_kw',
 'ramp_transition_valid','supported_window','forecast_used','fallback_used']
PLAN_COLUMNS=['objective','max_feasibility_residual_pu','mip_gap','ramp_slack_sum_kw',
              'planned_shortfall_kwh','forecast_used']
PLAN_COLUMNS += [f'endpoint_{k}m_kw' for k in [10,20,30,40,50,60]]
PLAN_COLUMNS += [f'planned_energy_{k}m_kwh' for k in [10,20,30,40,50,60]]


def load_prepared(out):
    stamp=read_json(Path(out)/'audit/prepare_complete.json')
    for rel,h in stamp['prepared_files'].items():
        if sha256(Path(out)/rel)!=h:raise RuntimeError('Frozen prepared file changed: '+rel)
    with np.load(Path(out)/'inputs/prepared.npz',allow_pickle=False) as z:
        data={k:z[k].copy() for k in z.files}
    data['pv_kw']=pv_ac_kw(data['ghi'])
    data['issue_lookup']={int(t):i for i,t in enumerate(data['issue_ns'])}
    data['method_lookup']={str(s):i for i,s in enumerate(data['method_ids'])}
    return data


def forecast_at(data,method_id,global_index):
    """Exact issue match only. Current observation is the only fallback input."""
    t=int(data['time_ns'][global_index]);j=data['issue_lookup'].get(t)
    if method_id in data['method_lookup'] and j is not None:
        return data['forecasts'][data['method_lookup'][method_id],j].copy(),True
    return np.repeat(float(data['ghi'][global_index]),4),False


def simulate_day(data,method,scenario,initial_state,day_index,plant=Plant(),control=Control()):
    """One complete local day. Future measurements are used only by feedback at t."""
    b=Battery(capacity_kwh=scenario['capacity_kwh'],power_kw=scenario['power_kw'])
    batt=BatteryState(b,initial_state['energy_kwh'])
    prev=float(initial_state['previous_grid_kw'])
    start=day_index*1440;stop=min(start+1440,len(data['time_ns']))
    if stop-start!=1440 or initial_state['next_index']!=start:
        raise ValueError('Replay requires full contiguous days and matching state boundary')
    model=MPC(b,scenario['ramp_kw_per_min'],plant,control) if method['policy']=='mpc' else None
    rows=[];plans=[];plan_times=[];targets=None;used=False
    for i in range(start,stop):
        pv=float(data['pv_kw'][i]);before=batt.energy_kwh
        if method['policy']=='mpc':
            if i%10==0:
                forecast,used=forecast_at(data,method['id'],i)
                solved=model.solve(planning_blocks(data['ghi'][i],forecast,plant),before,prev)
                targets=solved['target_kw']
                plans.append([solved[k] for k in PLAN_COLUMNS[:5]]+[float(used)]+
                    solved['grid_endpoints_kw'].tolist()+solved['planned_energy_kwh'].tolist())
                plan_times.append(int(data['time_ns'][i]))
            target=float(targets[i%10]);r=batt.step(pv,target)
        elif method['policy']=='reactive':
            target=float(np.clip(pv,max(0,prev-scenario['ramp_kw_per_min']),
                                 min(plant.pac_kw,prev+scenario['ramp_kw_per_min'])))
            r=batt.step(pv,target);used=False
        elif method['policy']=='unbuffered':
            target=pv;used=False
            r=dict(grid_kw=pv,charge_kw=0.,discharge_kw=0.,curtailed_kw=0.,shortfall_kw=0.,
                   energy_start_kwh=before,energy_end_kwh=before,soc=batt.soc,loss_kwh=0.,
                   power_residual_kw=0.,energy_residual_kwh=0.)
        else:raise ValueError('Unknown policy')
        if not -1e-7<=r['grid_kw']<=plant.pac_kw+1e-7:raise AssertionError('POI bound violation')
        valid=i>0;change=r['grid_kw']-prev if valid else 0.
        excess=max(abs(change)-scenario['ramp_kw_per_min'],0.) if valid else 0.
        row=dict(pv_kw=pv,target_kw=target,**r,previous_grid_kw=prev,ramp_delta_kw=change,
                 ramp_excess_kw=excess,ramp_transition_valid=float(valid),
                 supported_window=float(data['supported'][i]),forecast_used=float(used),
                 fallback_used=float(method['policy']=='mpc' and not used))
        rows.append([row[k] for k in TRACE_COLUMNS]);prev=r['grid_kw']
    return dict(time_ns=data['time_ns'][start:stop],columns=np.asarray(TRACE_COLUMNS),
                values=np.asarray(rows,float),plan_time_ns=np.asarray(plan_times,dtype=np.int64),
                plan_columns=np.asarray(PLAN_COLUMNS),plans=np.asarray(plans,float).reshape(-1,len(PLAN_COLUMNS))),\
           dict(energy_kwh=float(batt.energy_kwh),previous_grid_kw=float(prev),next_index=stop)


def frame_from_trace(trace):
    return pd.DataFrame(trace['values'],columns=list(trace['columns']))


def audit_trace(trace,scenario,initial,final,start_index,expected_times=None):
    """Independently check exported state/power accounting; ramp slack is reported."""
    df=frame_from_trace(trace)
    if list(df.columns)!=TRACE_COLUMNS or len(df)!=1440 or not np.isfinite(df.to_numpy()).all():
        raise AssertionError('Incomplete/nonfinite daily trace')
    times=trace['time_ns']
    if np.any(np.diff(times)!=MINUTE_NS):raise AssertionError('Minute cadence changed')
    if expected_times is not None and not np.array_equal(times,expected_times):raise AssertionError('Trace timestamp drift')
    b=Battery(capacity_kwh=scenario['capacity_kwh'],power_kw=scenario['power_kw']);eta=np.sqrt(b.eta_roundtrip)
    delta=(eta*df.charge_kw-df.discharge_kw/eta)/60
    residuals={
       'ac_power_kw':float(np.max(abs(df.pv_kw+df.discharge_kw-df.grid_kw-df.charge_kw-df.curtailed_kw))),
       'stored_energy_kwh':float(np.max(abs(df.energy_end_kwh-df.energy_start_kwh-delta))),
       'loss_kwh':float(np.max(abs(df.loss_kwh-((1-eta)*df.charge_kw+(1/eta-1)*df.discharge_kw)/60))),
       'soc':float(np.max(abs(df.soc-df.energy_end_kwh/b.capacity_kwh))),
       'state_chain_kwh':float(np.max(abs(df.energy_start_kwh.iloc[1:].to_numpy()-df.energy_end_kwh.iloc[:-1].to_numpy()))),
       'grid_chain_kw':float(np.max(abs(df.previous_grid_kw.iloc[1:].to_numpy()-df.grid_kw.iloc[:-1].to_numpy()))),
    }
    if max(residuals.values())>1e-6:raise AssertionError('Conservation/continuity check failed: '+str(residuals))
    if min(df.charge_kw.min(),df.discharge_kw.min(),df.curtailed_kw.min(),df.shortfall_kw.min(),df.grid_kw.min()) < -1e-7:
        raise AssertionError('Negative physical flow')
    if df.grid_kw.max()>1000+1e-6 or max(df.charge_kw.max(),df.discharge_kw.max())>b.power_kw+1e-6:
        raise AssertionError('Power bound failure')
    if np.maximum(0,np.minimum(df.charge_kw,df.discharge_kw)).max()>1e-6:raise AssertionError('Simultaneous charge/discharge')
    if (df.charge_kw+df.curtailed_kw-df.pv_kw).max()>1e-6:raise AssertionError('Non-PV charge or curtailment')
    if df.soc.min()<.2-1e-9 or df.soc.max()>.8+1e-9:raise AssertionError('SOC range failure')
    if abs(df.energy_start_kwh.iloc[0]-initial['energy_kwh'])>1e-7 or abs(df.previous_grid_kw.iloc[0]-initial['previous_grid_kw'])>1e-7:
        raise AssertionError('State was reset at day boundary')
    if abs(df.energy_end_kwh.iloc[-1]-final['energy_kwh'])>1e-7 or abs(df.grid_kw.iloc[-1]-final['previous_grid_kw'])>1e-7:
        raise AssertionError('Final state mismatch')
    if final['next_index']!=start_index+1440:raise AssertionError('Wrong resume index')
    valid=np.ones(1440,dtype=bool)
    if start_index==0:valid[0]=False
    d=df.grid_kw.to_numpy()-df.previous_grid_kw.to_numpy();d[~valid]=0
    exc=np.maximum(abs(d)-scenario['ramp_kw_per_min'],0);exc[~valid]=0
    if np.max(abs(d-df.ramp_delta_kw))>1e-7 or np.max(abs(exc-df.ramp_excess_kw))>1e-7:
        raise AssertionError('Ramp arithmetic mismatch')
    if not np.array_equal(valid,df.ramp_transition_valid.astype(bool)):raise AssertionError('Wrong ramp denominator mask')
    return residuals


def summarize_frame(df,b,scope):
    mask=np.ones(len(df),dtype=bool)
    if scope=='supported':mask=df.supported_window.to_numpy().astype(bool)
    elif scope=='fallback':mask=~df.supported_window.to_numpy().astype(bool)
    elif scope!='all':raise ValueError('Unknown summary scope')
    d=df.loc[mask];valid=d.ramp_transition_valid.astype(bool)
    denom=int(valid.sum());excess=d.loc[valid,'ramp_excess_kw'];violations=int((excess>1e-5).sum())
    pv=float(d.pv_kw.sum()/60);curt=float(d.curtailed_kw.sum()/60)
    charge=float(d.charge_kw.sum()/60);discharge=float(d.discharge_kw.sum()/60);eta=np.sqrt(b.eta_roundtrip)
    result=dict(scope=scope,minutes=len(d),ramp_transitions=denom,ramp_violations=violations,
       ramp_violation_fraction=violations/denom if denom else None,
       ramp_excess_sum_kw=float(excess.sum()),max_ramp_excess_kw=float(excess.max()) if denom else 0.,
       pv_available_kwh=pv,export_kwh=float(d.grid_kw.sum()/60),curtailment_kwh=curt,
       curtailment_fraction=curt/pv if pv else None,charge_ac_kwh=charge,discharge_ac_kwh=discharge,
       throughput_ac_kwh=charge+discharge,equivalent_full_cycles=(eta*charge+discharge/eta)/(2*b.capacity_kwh),
       battery_loss_kwh=float(d.loss_kwh.sum()),target_shortfall_kwh=float(d.shortfall_kw.sum()/60),
       min_soc=float(d.soc.min()) if len(d) else None,max_soc=float(d.soc.max()) if len(d) else None,
       forecast_minutes=int(d.forecast_used.sum()),fallback_used_minutes=int(d.fallback_used.sum()),
       max_power_residual_kw=float(d.power_residual_kw.abs().max()) if len(d) else 0.,
       max_energy_residual_kwh=float(d.energy_residual_kwh.abs().max()) if len(d) else 0.)
    if scope=='all':
        e0=float(df.energy_start_kwh.iloc[0]);e1=float(df.energy_end_kwh.iloc[-1]);change=e1-e0
        adj=change*eta if change>=0 else change/eta
        result.update(initial_energy_kwh=e0,final_energy_kwh=e1,stored_energy_change_kwh=change,
            terminal_ac_adjustment_kwh=adj,terminal_adjusted_export_kwh=result['export_kwh']+adj,
            global_energy_balance_residual_kwh=e0+pv-result['export_kwh']-curt-result['battery_loss_kwh']-e1)
    return result


def run_trajectory(data,locked,out,scenario,method,max_days=None):
    """max_days is a local integration-test cap, never a successful full campaign."""
    out=Path(out);rd=out/'runs'/scenario['name']/method['id'];daysdir=rd/'days';daysdir.mkdir(parents=True,exist_ok=True)
    b=Battery(capacity_kwh=scenario['capacity_kwh'],power_kw=scenario['power_kw'])
    state=dict(energy_kwh=b.capacity_kwh*b.soc_initial,previous_grid_kw=0.0,next_index=0)
    total_days=len(data['time_ns'])//1440
    run_id=canonical_hash({'locked_identity':locked['identity'],'scenario':scenario,'method':method})
    frames=[];daily_rows=[];checks=[];commit_hashes={}
    for day in range(total_days):
        if max_days is not None and day>=max_days:break
        label=pd.Timestamp(int(data['time_ns'][day*1440]),tz='UTC').tz_convert(TZ).strftime('%Y-%m-%d')
        npz=daysdir/(label+'.npz');marker=daysdir/(label+'.json');initial=dict(state)
        if marker.exists():
            m=read_json(marker)
            if m['identity']!=run_id or m['initial_state']!=initial or sha256(npz)!=m['trace_sha256']:
                raise RuntimeError('Day commit/state/trace mismatch: '+str(marker))
            with np.load(npz,allow_pickle=False) as z:trace={k:z[k] for k in z.files}
            state=m['final_state'];disposition='REUSE'
        else:
            if npz.exists():
                # A trace without its commit marker is not accepted as completed.
                quarantine=out/'audit/uncommitted';quarantine.mkdir(exist_ok=True,parents=True)
                os.replace(npz,quarantine/(scenario['name']+'__'+method['id']+'__'+label+'__'+str(time.time_ns())+'.npz'))
            t0=time.perf_counter()
            trace,state=simulate_day(data,method,scenario,initial,day)
            audit_trace(trace,scenario,initial,state,day*1440,data['time_ns'][day*1440:(day+1)*1440])
            atomic_npz(npz,**trace)
            atomic_json(marker,{'identity':run_id,'initial_state':initial,'final_state':state,
                'trace_sha256':sha256(npz),'elapsed_seconds':time.perf_counter()-t0})
            disposition='SAVE'
        residuals=audit_trace(trace,scenario,initial,state,day*1440,data['time_ns'][day*1440:(day+1)*1440])
        checks.append(residuals);df=frame_from_trace(trace);frames.append(df)
        for scope in ['all','supported','fallback']:
            daily_rows.append({'scenario':scenario['name'],'method':method['id'],'family':method['family'],
                               'seed':method['seed'],'local_date':label,**summarize_frame(df,b,scope)})
        commit_hashes[str(marker.relative_to(rd))]=sha256(marker)
        log(f'{disposition} {scenario["name"]}/{method["id"]} day {day+1}/{total_days} {label}; '
            f'SOC={state["energy_kwh"]/b.capacity_kwh:.4f}')
        atomic_json(out/'audit/status.json',{'status':'running','scenario':scenario['name'],'method':method['id'],
                    'completed_days_this_trajectory':day+1,'total_days_this_trajectory':total_days,
                    'updated_utc':pd.Timestamp.now(tz='UTC').isoformat()})
    combined=pd.concat(frames,ignore_index=True)
    summaries=[{'scenario':scenario['name'],'method':method['id'],'family':method['family'],
                'seed':method['seed'],'policy':method['policy'],**summarize_frame(combined,b,s)}
                for s in ['all','supported','fallback']]
    balance=summaries[0]['global_energy_balance_residual_kwh']
    if abs(balance)>1e-5:raise AssertionError('Whole-replay conservation failure')
    if state['next_index']==len(data['time_ns']):
        pd.DataFrame(daily_rows).to_csv(rd/'daily_metrics.csv',index=False)
        pd.DataFrame(summaries).to_csv(rd/'metrics.csv',index=False)
        completion={'identity':run_id,'days':total_days,'minutes':len(data['time_ns']),
            'final_state':state,'global_energy_balance_residual_kwh':balance,
            'max_constraint_residuals':{k:max(r[k] for r in checks) for k in checks[0]},
            'day_commit_hashes':commit_hashes,'metrics_sha256':sha256(rd/'metrics.csv'),
            'daily_metrics_sha256':sha256(rd/'daily_metrics.csv')}
        atomic_json(rd/'complete.json',completion)
        return summaries
    log('LOCAL INTEGRATION CAP: incomplete trajectory, no complete.json emitted')
    return None


def summarize_campaign(out,locked):
    out=Path(out);reports=out/'reports';reports.mkdir(exist_ok=True)
    records=[];daily=[];identities={}
    for sc in locked['plan']['scenarios']:
        for method in locked['plan']['methods']:
            rd=out/'runs'/sc['name']/method['id']
            cp=rd/'complete.json'
            if not cp.is_file():raise RuntimeError('Incomplete campaign: '+str(rd))
            c=read_json(cp);identity=canonical_hash({'locked_identity':locked['identity'],'scenario':sc,'method':method})
            if c['identity']!=identity or sha256(rd/'metrics.csv')!=c['metrics_sha256'] or sha256(rd/'daily_metrics.csv')!=c['daily_metrics_sha256']:
                raise RuntimeError('Trajectory identity/metric hash failure')
            for rel,h in c['day_commit_hashes'].items():
                marker=rd/rel
                if sha256(marker)!=h:raise RuntimeError('Daily completion record changed')
                m=read_json(marker)
                if sha256(marker.with_suffix('.npz'))!=m['trace_sha256']:raise RuntimeError('Daily trace changed')
            identities[str(cp.relative_to(out))]=sha256(cp)
            records.append(pd.read_csv(rd/'metrics.csv'));daily.append(pd.read_csv(rd/'daily_metrics.csv'))
    table=pd.concat(records,ignore_index=True);dt=pd.concat(daily,ignore_index=True)
    table.to_csv(reports/'metrics_by_trajectory.csv',index=False);dt.to_csv(reports/'daily_metrics.csv',index=False)
    metrics=['ramp_violation_fraction','curtailment_fraction','max_ramp_excess_kw','export_kwh',
       'terminal_adjusted_export_kwh','throughput_ac_kwh','equivalent_full_cycles',
       'target_shortfall_kwh','battery_loss_kwh','stored_energy_change_kwh']
    table.groupby(['scenario','family','policy','scope'])[metrics].agg(['mean','std','count']).to_csv(reports/'summary_by_family.csv')
    # Same-controller paired differences vs the matched numerical seed, never best-seed picking.
    paired=[]
    for _,row in table[table.policy.eq('mpc') & table.seed.notna()].iterrows():
        mask=(table.scenario.eq(row.scenario)&table.scope.eq(row.scope)&table.family.eq('numeric_cloud')&table.seed.eq(row.seed))
        ref=table.loc[mask].iloc[0]
        for metric in metrics:
            if pd.notna(row[metric]) and pd.notna(ref[metric]):
                paired.append({'scenario':row.scenario,'family':row.family,'seed':int(row.seed),'scope':row.scope,
                    'metric':metric,'method_minus_numeric':float(row[metric]-ref[metric])})
    pd.DataFrame(paired).to_csv(reports/'paired_differences_vs_numeric.csv',index=False)
    count=len(records)
    if count!=105:raise RuntimeError('Expected exactly 105 complete trajectories')
    report=("# PV-BESS replay: completion and interpretation\n\n"
            "All 105 declared trajectories completed. Minute-level balances and bounds were checked.\n\n"
            "This is a retrospective simulation of a hypothetical horizontal-PV, idealized BESS and sampled feedback system. "
            "Do not interpret the results as measured plant performance, grid-code compliance, equipment sizing or independent forecast validation.\n\n"
            "Compare forecast methods only within the same scenario and MPC policy. Reactive and unbuffered are contextual policies. "
            "Keep all three seeds and all five scenarios. Report ramp violations alongside curtailment, throughput, losses and terminal energy. "
            "Summary 'supported' denotes the common availability mask, including for persistence/contextual policies; it is not a reset experiment. "
            "A lower ramp fraction alone is not an operational benefit if it requires unacceptable curtailment or storage depletion.\n\n"
            "Raw export and AC-equivalent terminal-adjusted export are both retained. The adjustment is accounting, not a simulated restoration operation. "
            "No confidence interval or significance claim is automatically made for these SOC-dependent trajectories.\n")
    (reports/'READ_RESULTS.md').write_text(report,encoding='utf-8')
    atomic_json(out/'audit/campaign_complete.json',{'status':'complete','trajectories_completed':count,
        'expected_trajectories':105,'locked_identity':locked['identity'],'trajectory_commit_hashes':identities})
    atomic_json(out/'audit/status.json',{'status':'complete','trajectories_completed':count,'expected_trajectories':105})
    log('COMPLETE 105/105: reports saved; no superiority claim is generated')
    return table


def export_evidence(out):
    out=Path(out)
    c=read_json(out/'audit/campaign_complete.json')
    if c.get('trajectories_completed')!=105:raise RuntimeError('Do not export a partial campaign as complete')
    target=out/'reports/E_SPIKE_X_v08_PV_BESS_Evidence.zip'
    temp=target.with_suffix('.tmp')
    files=[p for p in out.rglob('*') if p.is_file() and p not in [target,temp]
           and p.name!='RUNNING.json' and '.tmp.' not in p.name and p.suffix!='.zip'
           and 'uncommitted' not in p.parts and '__pycache__' not in p.parts]
    manifest={}
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            # A log can still be receiving stdout. Hash the exact snapshot written,
            # not a separate earlier read of that potentially changing file.
            raw=p.read_bytes();relative=str(p.relative_to(out))
            manifest[relative]=hashlib.sha256(raw).hexdigest()
            z.writestr(relative,raw)
        z.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2,sort_keys=True))
    with zipfile.ZipFile(temp) as z:
        if z.testzip() is not None:raise RuntimeError('Evidence archive integrity failure')
    os.replace(temp,target)
    log('EVIDENCE SAVED: '+str(target))
    return target
