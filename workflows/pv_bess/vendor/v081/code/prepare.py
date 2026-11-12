"""Immutable common-cohort and continuous minute-data preparation."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import csv, json, shutil
import numpy as np
import pandas as pd
from common import *
from physics import Plant, Battery
from mpc import Control

SCENARIOS=[
 {'name':'primary','capacity_kwh':500.0,'power_kw':500.0,'ramp_kw_per_min':10.0},
 {'name':'energy_small','capacity_kwh':250.0,'power_kw':500.0,'ramp_kw_per_min':10.0},
 {'name':'energy_large','capacity_kwh':1000.0,'power_kw':500.0,'ramp_kw_per_min':10.0},
 {'name':'ramp_tight','capacity_kwh':500.0,'power_kw':500.0,'ramp_kw_per_min':5.0},
 {'name':'ramp_relaxed','capacity_kwh':500.0,'power_kw':500.0,'ramp_kw_per_min':20.0},
]
FAMILIES=[
 ('numeric_cloud','v03_gpu','image_numeric_snn_events_ghi_cloud_point_seed{seed}'),
 ('cnn_rgb','v03_gpu','image_direct_fusion_cnn_rgb_ghi_cloud_point_seed{seed}'),
 ('snn_joint_gated','v03_gpu','image_residual_gated_snn_events_ghi_cloud_point_seed{seed}'),
 ('wacnn_adapted','v06_external_gate','wacnn_adapted_lr0.0003_seed{seed}'),
 ('tmmf_adapted','v06_external_gate','tmmf_adapted_lr0.001_seed{seed}'),
 ('snn_frozen_no_penalty_p50','v06_external_gate','frozen_quantile_penalty0_seed{seed}'),
]


def fixed_plan():
    methods=[]
    for family,stage,template in FAMILIES:
        for seed in [0,1,2]:
            methods.append({'id':family+'_seed'+str(seed),'family':family,'seed':seed,
                            'stage':stage,'source_run':template.format(seed=seed),'policy':'mpc'})
    methods += [{'id':x,'family':x,'seed':None,'policy':p} for x,p in
                [('persistence','mpc'),('reactive','reactive'),('unbuffered','unbuffered')]]
    return dict(version=VERSION,plant=asdict(Plant()),battery_base=asdict(Battery()),
        control=asdict(Control()),scenarios=SCENARIOS,methods=methods,
        expected_trajectories=105,expected_test_issues=971,expected_split_counts=
        {'train':5720,'validation':613,'calibration':651,'test':971},
        actual_ghi_column=GHI_COLUMN,actual_valid_range_wm2=[-20,2000],
        target_tolerance_wm2=.001,timezone=TZ,initial_grid_kw=0.0,
        replay_scope='Whole local calendar days, continuous across nights; no SOC resets',
        actual_time_convention='Record at t represents minute [t,t+1); zero latency assumed, not verified',
        target_sampling='Ten midpoint targets per applied 10-minute linear segment',
        planning_interpolation='GHI at future minute-block midpoints; nonlinear PV then block mean',
        forecast_fallback='Current measured GHI persistence at exact issue times lacking forecasts',
        inference='Retrospective; no independent confirmation, equipment or regulatory validation')


def clean_minute_records(frame):
    """Duplicate policy: agree-valid values only, no interpolation or nearest fill."""
    if not {'time_ns','ghi'}<=set(frame.columns):raise ValueError('Missing minute record columns')
    frame=frame.sort_values('time_ns').copy()
    rows=[];duplicates=[]
    for t,g in frame.groupby('time_ns',sort=True):
        v=g.ghi.to_numpy(float);ok=np.isfinite(v)&(v>=-20)&(v<=2000)
        valid=v[ok]
        if len(valid)>1 and np.max(valid)-np.min(valid)>1e-9:
            raise ValueError('Conflicting valid GHI duplicates at '+str(pd.Timestamp(int(t),tz='UTC')))
        value=float(valid[0]) if len(valid) else float('nan')
        rows.append((int(t),value))
        if len(v)>1:duplicates.append({'time_ns':int(t),'records':len(v),'valid_records':int(ok.sum())})
    # groupby has intentional validation above; no aggregation of conflicting observations.
    result=pd.DataFrame(rows,columns=['time_ns','ghi'])
    return result,duplicates


def read_raw_ghi(paths):
    records=[];file_audit=[]
    for path in paths:
        path=Path(path)
        with path.open(newline='',encoding='utf-8-sig') as f:
            reader=csv.reader(f);header=next(reader)
            for key in ['Year','DOY','MST',GHI_COLUMN]:
                if header.count(key)!=1:raise ValueError('Missing or ambiguous column '+key+' in '+str(path))
            iy,idoy,it,ig=[header.index(key) for key in ['Year','DOY','MST',GHI_COLUMN]]
            extracted=[]
            for line,row in enumerate(reader,start=2):
                if len(row)!=len(header):raise ValueError(f'Truncated/malformed CSV {path.name}, row {line}')
                try:
                    datevals=[float(row[k]) for k in (iy,idoy,it)]
                    if not all(np.isfinite(x) and x==int(x) for x in datevals):raise ValueError('Invalid clock')
                    year,doy,hhmm=map(int,datevals)
                    if not 1900<=year<=2200 or not 1<=doy<=366 or not 0<=hhmm<=2359 or hhmm%100>59:
                        raise ValueError('Out-of-range clock')
                    value=float(row[ig]) if row[ig].strip() else np.nan
                except ValueError as e:raise ValueError(f'{path.name}:{line}: {e}') from e
                extracted.append((year,doy,hhmm,value))
        a=np.asarray(extracted,dtype=float)
        base=pd.to_datetime(a[:,0].astype(int).astype(str),format='%Y')
        times=base+pd.to_timedelta(a[:,1]-1,unit='D')+pd.to_timedelta((a[:,2]//100)*60+a[:,2]%100,unit='m')
        if not np.array_equal(times.year,a[:,0].astype(int)):raise ValueError('Invalid year/day combination')
        ns=times.tz_localize(TZ).tz_convert('UTC').asi8
        records.append(pd.DataFrame({'time_ns':ns,'ghi':a[:,3]}))
        file_audit.append({'name':path.name,'rows':len(a),'columns':len(header),
            'first_utc':str(pd.Timestamp(int(ns[0]),tz='UTC')),'last_utc':str(pd.Timestamp(int(ns[-1]),tz='UTC'))})
    merged=pd.concat(records,ignore_index=True)
    # Fast no-duplicate path avoids a Python group iteration for every minute.
    if merged.time_ns.duplicated().any():cleaned,dups=clean_minute_records(merged)
    else:
        cleaned=merged.sort_values('time_ns').reset_index(drop=True)
        bad=~np.isfinite(cleaned.ghi)|(cleaned.ghi < -20)|(cleaned.ghi > 2000)
        cleaned.loc[bad,'ghi']=np.nan;dups=[]
    return cleaned,{'files':file_audit,'duplicates':dups,'invalid_in_source_files':int(cleaned.ghi.isna().sum())}


def regular_replay(frame,issue_ns):
    local=pd.to_datetime(issue_ns,utc=True).tz_convert(TZ)
    start=local.min().normalize().tz_convert('UTC').value
    end=(local.max().normalize()+pd.Timedelta(days=1)).tz_convert('UTC').value
    expected=np.arange(start,end,MINUTE_NS,dtype=np.int64)
    series=frame.set_index('time_ns').ghi.reindex(expected)
    if series.isna().any():
        missing=expected[series.isna().to_numpy()]
        raise ValueError('Missing/invalid measured minutes; no interpolation permitted: '+
            ', '.join(str(pd.Timestamp(int(t),tz='UTC')) for t in missing[:10]))
    return expected,series.to_numpy(float)


def parse_predictions(path,expected_ns,expected_y):
    d=pd.read_csv(path)
    required=['issue_time','split']+[f'{prefix}_{h}m' for h in HORIZONS for prefix in ['y','prediction']]
    if not set(required)<=set(d):raise ValueError('Missing prediction columns: '+str(path))
    if len(d)!=len(expected_ns) or not d.split.eq('test').all():raise ValueError('Wrong prediction split or count')
    # Explicit timezone: never interpret a naive issue_time using the host locale.
    if not d.issue_time.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():
        raise ValueError('Prediction timestamps require explicit timezone')
    ns=pd.to_datetime(d.issue_time,utc=True).astype('int64').to_numpy()
    if len(set(ns))!=len(ns) or not np.array_equal(ns,expected_ns):
        raise ValueError('Common timestamp/order mismatch: '+str(path))
    y=d[[f'y_{h}m' for h in HORIZONS]].to_numpy(float)
    p=d[[f'prediction_{h}m' for h in HORIZONS]].to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('Nonfinite prediction or target')
    diff=float(np.max(np.abs(y-expected_y)))
    if diff>.001:raise ValueError('Target mismatch: '+str(path))
    if all(f'q50_{h}m' in d for h in HORIZONS):
        q=d[[f'q50_{h}m' for h in HORIZONS]].to_numpy(float)
        if np.max(abs(q-p))>.001:raise ValueError('Point prediction is not saved P50')
    return p,{'max_target_difference_wm2':diff,'prediction_min_wm2':float(p.min()),
              'prediction_max_wm2':float(p.max()),'negative_forecast_nodes':int((p<0).sum())}


def raw_path(project,month):
    choices=[project/'data/csv'/f'GHI-{month}-2026.csv',project/'data/csv'/f'GHI-{month:02d}-2026.csv']
    candidates=list(dict.fromkeys(p for p in choices if p.is_file()))
    if not candidates:raise FileNotFoundError('Expected '+str(choices[0]))
    if len(candidates)>1 and len({sha256(p) for p in candidates})>1:
        raise ValueError('Two different candidate raw GHI files; resolve explicitly: '+str(candidates))
    return candidates[0]


def preparation(project,out):
    project=Path(project).resolve();out=Path(out).resolve()
    for stage in ['v03_gpu','v06_external_gate','v07_visual_controls']:
        old=(project/'revisions'/stage).resolve()
        if out==old or out.is_relative_to(old):raise ValueError('Output cannot be a historical source folder')
    out.mkdir(parents=True,exist_ok=True)
    plan=fixed_plan();code=code_identity();env=environment()
    stamp=out/'audit/prepare_complete.json'
    if stamp.exists():
        lock=read_json(out/'audit/locked_plan.json')
        if lock['plan']!=plan or lock['code']!=code or lock['environment']!=env:
            raise RuntimeError('Locked plan/code/environment differs. Do not mix campaigns; inspect before proceeding.')
        for entry in lock['sources']:
            p=project/entry['relative_path']
            if not p.is_file() or sha256(p)!=entry['sha256']:
                raise RuntimeError('Historical source changed or unavailable: '+str(p))
        for rel,h in read_json(stamp)['prepared_files'].items():
            if sha256(out/rel)!=h:raise RuntimeError('Prepared/snapshot file changed: '+rel)
        log('Prepared inputs verified; no preprocessing or source overwrite')
        return lock
    # Write a declaration BEFORE any operational metric is generated.
    declaration={'plan':plan,'code':code,'environment':env}
    dpath=out/'audit/declaration.json'
    if dpath.exists() and read_json(dpath)!=declaration:raise RuntimeError('Existing declaration differs')
    atomic_json(dpath,declaration)
    source_entries=[]
    def register(path):
        path=Path(path);entry={'relative_path':str(path.relative_to(project)),
            'sha256':sha256(path),'bytes':path.stat().st_size};source_entries.append(entry);return entry
    source=project/'revisions/v03_gpu/image_cohort/image_matched.npz'
    if not source.is_file():raise FileNotFoundError(str(source))
    if register(source)['sha256']!=DATASET_SHA:raise RuntimeError('Common cohort SHA256 mismatch')
    with np.load(source,allow_pickle=False) as z:
        splits=z['split'];ix=np.flatnonzero(splits=='test');issue=z['issue_ns'][ix].copy();truth=z['Y'][ix].astype(float)
        counts={str(v):int(np.sum(splits==v)) for v in np.unique(splits)}
        if counts!=plan['expected_split_counts']:raise ValueError('Dataset split count mismatch')
        if not np.array_equal(z['horizons'],HORIZONS):raise ValueError('Horizon mismatch')
    if len(issue)!=971 or not (np.diff(issue)>0).all() or np.any(issue%(10*MINUTE_NS)):
        raise ValueError('Issue timestamps must be unique, chronological and on 10-minute grid')
    selection_path=project/'revisions/v06_external_gate/audit/selection.json'
    register(selection_path);selection=read_json(selection_path)
    if selection.get('selection_split')!='validation' or selection['choices']!={'tmmf_adapted':.001,'wacnn_adapted':.0003}:
        raise ValueError('External-model validation selection differs from locked choices')
    values=[];checks=[];snaps=[]
    for method in plan['methods'][:18]:
        rd=project/'revisions'/method['stage']/'runs'/method['source_run']
        p=rd/'predictions_test.csv';cfg=rd/'config.json'
        register(p)
        if cfg.exists():register(cfg)
        if method['stage']=='v06_external_gate' and method['source_run'] not in selection['selected_runs']:
            raise ValueError('Attempt to evaluate an unselected external fit')
        pred,check=parse_predictions(p,issue,truth);values.append(pred)
        checks.append({'method':method['id'],**check})
        snapshot=out/'inputs/predictions'/method['id']/'predictions_test.csv'
        snapshot.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,snapshot)
        snaps.append(snapshot)
    rawfiles=[raw_path(project,m) for m in [4,5]]
    for p in rawfiles:register(p)
    raw,audit=read_raw_ghi(rawfiles)
    times,ghi=regular_replay(raw,issue)
    # Match each exact target to the original sensor record, not a shifted row.
    sensor=raw.set_index('time_ns').ghi
    differences=[]
    for j,h in enumerate(HORIZONS):
        y=sensor.reindex(issue+h*MINUTE_NS).to_numpy(float)
        if not np.isfinite(y).all():raise ValueError('Invalid target minute in raw GHI')
        diff=float(np.max(abs(y-truth[:,j])))
        if diff>.001:raise ValueError('Raw measurement does not match saved targets')
        differences.append(diff)
    offsets=((issue-times[0])//MINUTE_NS).astype(np.int64)
    support=np.zeros(len(times),dtype=bool)
    for i in offsets:support[i:i+10]=True
    prepared=out/'inputs/prepared.npz'
    atomic_npz(prepared,time_ns=times,ghi=ghi,issue_ns=issue,forecasts=np.stack(values),
        issue_offsets=offsets,supported=support,targets=truth,
        method_ids=np.array([m['id'] for m in plan['methods'][:18]]))
    raw_export=out/'inputs/actual_ghi.csv.gz'
    pd.DataFrame({'time_utc':pd.to_datetime(times,utc=True).astype(str),'ghi_wm2':ghi}).to_csv(raw_export,index=False,compression='gzip')
    audit.update({'replay_minutes':len(times),'calendar_days':len(times)//1440,
        'first_utc':str(pd.Timestamp(int(times[0]),tz='UTC')),'last_utc':str(pd.Timestamp(int(times[-1]),tz='UTC')),
        'actual_negative_minutes_clipped_only_in_pv_model':int((ghi<0).sum()),
        'actual_min_wm2':float(ghi.min()),'actual_max_wm2':float(ghi.max()),
        'forecast_issues':len(issue),'supported_minutes':int(support.sum()),
        'fallback_minutes':int((~support).sum()),'raw_target_max_differences_wm2':differences,
        'forecast_checks':checks,'latency':'unverified; offline record-time assumption'})
    atomic_json(out/'audit/data_audit.json',audit)
    lock={'plan':plan,'code':code,'environment':env,'sources':source_entries}
    lock['identity']=canonical_hash(lock)
    atomic_json(out/'audit/locked_plan.json',lock)
    shutil.copyfile(selection_path,out/'inputs/external_selection.json')
    prepared_files={str(p.relative_to(out)):sha256(p) for p in [prepared,raw_export,out/'inputs/external_selection.json',*snaps]}
    atomic_json(stamp,{'identity':lock['identity'],'prepared_files':prepared_files})
    log(f'INPUTS PASS: {len(times)} measured minutes, 971 common issues, 18 fitted forecasts; '
        f'{support.sum()} supported minutes, {(~support).sum()} fallback minutes')
    return lock
