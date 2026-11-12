"""Frozen-engine, continuous June/July PV-BESS operational replay.

No learning, no GPU and no policy retuning. Original six v0.8.1 modules
are vendored verbatim; only input preparation and reporting are adapted.
"""
from __future__ import annotations
import bootstrap
from bootstrap import ROOT, LEGACY
from pathlib import Path, PurePosixPath
import csv, hashlib, io, json, os, shutil, sys, zipfile, platform
import numpy as np
import pandas as pd
from common import (TZ, MINUTE_NS, HORIZONS, GHI_COLUMN, sha256, canonical_hash,
                    atomic_json, atomic_npz, read_json, environment, log)
from physics import Plant, Battery, pv_ac_kw
from mpc import Control
from prepare import fixed_plan
from replay import (load_prepared, run_trajectory, summarize_campaign,
                    summarize_frame, frame_from_trace, audit_trace)

VERSION = '0.13.0'
MONTHS = ('2026-06', '2026-07')
ISSUES = {'2026-06': 1568, '2026-07': 1566}
DAYS = {'2026-06': 30, '2026-07': 31}
EXPECTED_MINUTES = 87840
EXPECTED_DAYS = 61
EXPECTED_TRAJECTORIES = 105
THERMAL_SUFFIX = ['Globe Temp [deg C]', 'Natural Wet Bulb Temp [deg C]',
                  'Psychom Wet Bulb Temp [deg C]', 'Wet Bulb Globe Temp [deg C]']
METRICS = ['ramp_violation_fraction','curtailment_fraction','max_ramp_excess_kw',
           'export_kwh','terminal_adjusted_export_kwh','throughput_ac_kwh',
           'equivalent_full_cycles','target_shortfall_kwh','battery_loss_kwh',
           'stored_energy_change_kwh']


def references():
    return read_json(ROOT/'reference/identities.json'), read_json(ROOT/'reference/v08_locked_plan.json')


def package_identity():
    """Identity covers executable adapter, tests, frozen engine and protocol."""
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(ROOT.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts
            and (p.suffix in ('.py','.json','.md','.txt'))
            and p.name not in ('PACKAGE_MANIFEST.json','LOCAL_VERIFICATION.json','LOCAL_VERIFICATION.md','LOCAL_TESTS.log')
            and 'local_verification' not in p.parts}


def assert_engine_unchanged():
    identity, ref = references()
    if sha256(ROOT/'reference/v08_locked_plan.json') != identity['v08_lock_sha256']:
        raise RuntimeError('Bundled historical protocol identity changed')
    observed = {p.name:sha256(p) for p in LEGACY.glob('*.py')}
    if observed != identity['legacy_code_sha256']:
        raise RuntimeError('Frozen v0.8.1 engine changed; do not retune this campaign')
    if fixed_plan() != ref['plan']:
        raise RuntimeError('Frozen scientific plan does not reproduce historical plan')
    return identity, ref


def temporal_plan():
    _, ref = assert_engine_unchanged()
    plan = json.loads(json.dumps(ref['plan']))
    plan['version'] = VERSION
    plan.pop('expected_split_counts')
    plan['expected_test_issues'] = sum(ISSUES.values())
    plan['expected_issue_counts'] = ISSUES
    plan['months'] = list(MONTHS)
    plan['calendar_days'] = EXPECTED_DAYS
    plan['minute_records'] = EXPECTED_MINUTES
    plan['period_start_local'] = '2026-06-01 00:00:00'
    plan['period_stop_exclusive_local'] = '2026-08-01 00:00:00'
    plan['replay_scope'] = '61 continuous local days; initialize once; carry SOC and previous grid across July boundary'
    plan['report_periods'] = ['2026-06','2026-07','2026-06+07']
    plan['inference'] = ('Same-site later-period operational replay. Forecast scores already examined; '
                         'engine, six model families and settings fixed from prior study; '
                         'July inherits June storage state, not an independent operating trial.')
    for k in ['plant','battery_base','control','scenarios','methods','target_tolerance_wm2',
              'actual_valid_range_wm2','timezone','initial_grid_kw','planning_interpolation',
              'actual_time_convention','forecast_fallback','target_sampling']:
        if plan[k] != ref['plan'][k]:raise AssertionError('Scientific setting changed: '+k)
    return plan


def ns_from_times(values):
    s=pd.Series(values).astype(str)
    if not s.str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():
        raise ValueError('Timestamps must explicitly specify timezone')
    return pd.DatetimeIndex(pd.to_datetime(s,utc=True,errors='raise')).as_unit('ns').asi8


def expected_minute_times():
    start=pd.Timestamp('2026-06-01',tz=TZ).tz_convert('UTC').value
    end=pd.Timestamp('2026-08-01',tz=TZ).tz_convert('UTC').value
    return np.arange(start,end,MINUTE_NS,dtype=np.int64)


def read_confirmed_raw(path, month):
    """Read only original clock and GHI fields; acknowledge one known suffix mismatch.

    Raw-file SHA must have been checked first. No missing-minute interpolation,
    file rewriting, value averaging or model-specific sample rejection occurs.
    """
    rows=[];widths={};accepted_suffix=0
    with Path(path).open(newline='',encoding='utf-8-sig') as f:
        r=csv.reader(f);header=next(r)
        keys=['Year','DOY','MST',GHI_COLUMN]
        if any(header.count(k)!=1 for k in keys):raise ValueError('Ambiguous GHI source columns')
        idx=[header.index(k) for k in keys]
        for line, row in enumerate(r,start=2):
            widths[len(row)]=widths.get(len(row),0)+1
            if len(row)!=len(header):
                if not (len(header)==257 and len(row)==253 and header[253:]==THERMAL_SUFFIX and max(idx)<253):
                    raise ValueError(f'{path}:{line}: unsupported header/data width mismatch')
                accepted_suffix+=1
            v=[float(row[i]) for i in idx]
            if not np.isfinite(v).all():raise ValueError(f'Nonfinite raw GHI/clock at row {line}')
            y,d,t=v[:3]
            if any(a!=int(a) for a in [y,d,t]) or int(y)!=2026 or not 1<=d<=366 or not 0<=t<=2359 or t%100>59:
                raise ValueError(f'Invalid original timestamp at row {line}')
            if not -20<=v[3]<=2000:raise ValueError('GHI outside previously declared valid range')
            rows.append(v)
    a=np.asarray(rows,float)
    if a.ndim!=2 or a.shape[1]!=4:raise ValueError('Empty/malformed GHI file')
    base=pd.to_datetime(a[:,0].astype(int).astype(str),format='%Y')
    times=(base+pd.to_timedelta(a[:,1]-1,unit='D')+
           pd.to_timedelta((a[:,2]//100)*60+a[:,2]%100,unit='m'))
    if not np.all(times.strftime('%Y-%m')==month):raise ValueError('Unexpected source month')
    ns=times.tz_localize(TZ).tz_convert('UTC').as_unit('ns').asi8
    if len(np.unique(ns))!=len(ns):raise ValueError('Duplicate raw minutes; no new resolution policy is allowed')
    result=pd.DataFrame({'time_ns':ns,'ghi':a[:,3]}).sort_values('time_ns').reset_index(drop=True)
    local_start=pd.Timestamp(month+'-01',tz=TZ)
    exp=pd.date_range(local_start,periods=DAYS[month]*1440,freq='min').tz_convert('UTC').as_unit('ns').asi8
    if not np.array_equal(result.time_ns,exp):raise ValueError('Missing/reordered source minute coverage')
    return result,{'month':month,'rows':len(result),'header_fields':len(header),
                   'row_width_counts':widths,'known_unused_suffix_rows':accepted_suffix,
                   'raw_sha256':sha256(path),'invalid_minutes':0,'missing_minutes':0}


def audit_archive(archive):
    ident,_=references()
    if sha256(archive)!=ident['temporal_evidence_sha256']:
        raise RuntimeError('Temporal evidence ZIP differs from the reviewed release; do not substitute/re-export silently')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Duplicate ZIP entries')
        for n in names:
            pp=PurePosixPath(n)
            if pp.is_absolute() or '..' in pp.parts or '\\' in n:raise ValueError('Unsafe archive member')
        manifest=json.loads(z.read('MANIFEST.json'))
        for n,h in manifest.items():
            if hashlib.sha256(z.read(n)).hexdigest()!=h:raise RuntimeError('Archive hash mismatch: '+n)
        comp=json.loads(z.read('audit/completion.json'))
        if comp.get('status')!='complete' or comp.get('new_month_model_evaluations')!=96 or comp.get('new_training_runs')!=0:
            raise RuntimeError('Temporal confirmation not complete')
    return manifest


def selected_paths(plan):
    paths=['audit/source_lock.json','audit/source_quality.json','audit/completion.json',
           'audit/preparation_complete.json','audit/inference_complete.json',
           'audit/historical_compatibility_complete.json','data/ghi_verified.csv.gz']
    for month in MONTHS:
        paths.append(f'data/manifest_{month}.csv.gz')
        for m in plan['methods'][:18]:
            paths += [f'predictions/{month}/{m["source_run"]}/{name}'
                      for name in ['predictions.csv','identity.json','complete.json']]
    return sorted(set(paths))


def verify_prediction(path, month, method, issue_ns, expected_y, snapshot, source_lock, ref):
    old=pd.read_csv(path,float_precision='round_trip')
    cols=[f'y_{h}m' for h in HORIZONS];pcols=[f'prediction_{h}m' for h in HORIZONS]
    if not {'issue_time',*cols,*pcols}<=set(old):raise ValueError('Prediction columns missing')
    if not np.array_equal(ns_from_times(old.issue_time),issue_ns):raise ValueError('Prediction issue/order mismatch')
    y=old[cols].to_numpy(float);pred=old[pcols].to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError('Nonfinite prediction/target')
    err=float(np.max(abs(y-expected_y)))
    if err>ref['plan']['target_tolerance_wm2']:raise ValueError('Prediction targets disagree with original GHI')
    if method['family']=='snn_frozen_no_penalty_p50':
        qcols=[f'q50_{h}m' for h in HORIZONS]
        if not set(qcols)<=set(old) or not np.isfinite(old[qcols].to_numpy(float)).all():raise ValueError('Missing median output')
        if np.max(abs(old[qcols].to_numpy(float)-pred))>.001:raise ValueError('Point output is not frozen P50')
    meta=read_json(path.parent/'identity.json');complete=read_json(path.parent/'complete.json')
    historic_key=f'revisions/{method["stage"]}/runs/{method["source_run"]}/best.pt'
    cp=source_lock['historical_sources'][historic_key]['sha256']
    if meta['checkpoint_sha256']!=cp or meta['month']!=month or meta['seed']!=method['seed']:
        raise ValueError('Wrong checkpoint/month/seed')
    cfg_key=f'revisions/{method["stage"]}/runs/{method["source_run"]}/config.json'
    historic={s['relative_path']:s['sha256'] for s in ref['sources']}
    if cfg_key not in historic or source_lock['historical_sources'][cfg_key]['sha256']!=historic[cfg_key]:
        raise ValueError('Forecast configuration differs from previous operational comparison')
    if complete['identity']!=meta or complete['n']!=len(issue_ns) or complete['status']!='frozen_inference_complete':
        raise ValueError('Incomplete/wrong forecast completion record')
    for n in ['predictions.csv','identity.json']:
        if sha256(path.parent/n)!=complete['artifacts'][n]:raise ValueError('Run source changed')
    return pred,{'method':method['id'],'month':month,'n':len(issue_ns),'checkpoint_sha256':cp,
                 'max_target_difference_wm2':err,'negative_forecast_nodes':int((pred<0).sum())}


def validate_output(project,out,archive,source):
    project,out,source=Path(project).resolve(),Path(out).resolve(),Path(source).resolve()
    protected=[project/'data',project/'cache']+[project/'revisions'/s for s in
        ['v03_gpu','v04_validation_diagnostics','v06_external_gate','v07_visual_controls',
         'v08_pv_bess','v11_temporal_confirmation','v11_1_temporal_confirmation']]
    if out==project or out==project/'revisions' or any(out==p.resolve() or out.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('Output must not overwrite previous data/campaigns')
    if out==source or out.is_relative_to(source) or Path(archive).resolve().is_relative_to(out):
        raise ValueError('Output cannot contain its source input tree/archive')


def prepare_temporal(project, archive, source, out):
    project,archive,source,out=map(lambda p:Path(p).resolve(),[project,archive,source,out])
    validate_output(project,out,archive,source)
    ident,ref=assert_engine_unchanged();plan=temporal_plan();out.mkdir(parents=True,exist_ok=True)
    required_env={'numpy':'2.3.5','pandas':'2.2.3','scipy':'1.17.0'}
    if any(environment()[k]!=v for k,v in required_env.items()):raise RuntimeError('Use the pinned isolated CPU environment')
    original=project/'revisions/v08_pv_bess'
    if sha256(original/'audit/locked_plan.json')!=ident['v08_lock_sha256']:
        raise RuntimeError('Previous PV-BESS locked plan changed')
    for name,h in ident['legacy_code_sha256'].items():
        if sha256(original/'execution_code'/name)!=h:raise RuntimeError('Previous engine source changed: '+name)
    declaration={'plan':plan,'adapter_and_protocol':package_identity(),'environment':environment(),
                 'temporal_evidence_sha256':ident['temporal_evidence_sha256'],
                 'v08_lock_sha256':ident['v08_lock_sha256']}
    dp=out/'audit/declaration.json'
    if dp.exists() and read_json(dp)!=declaration:raise RuntimeError('Existing declaration differs; never mix environments/configurations')
    if not dp.exists():atomic_json(dp,declaration)
    stamp=out/'audit/prepare_complete.json'
    if stamp.exists():
        lock=read_json(out/'audit/locked_plan.json')
        if lock['declaration']!=declaration:raise RuntimeError('Prepared plan differs')
        for ent in lock['sources']:
            base={'project':project,'new_source':source,'archive':archive.parent}[ent['root']]
            f=base/ent['relative_path']
            if not f.is_file() or sha256(f)!=ent['sha256']:raise RuntimeError('Frozen source changed/missing: '+str(f))
        for rel,h in read_json(stamp)['prepared_files'].items():
            if sha256(out/rel)!=h:raise RuntimeError('Prepared/snapshot content changed: '+rel)
        log('PREPARATION REUSED: all frozen input identities match')
        return lock
    manifest=audit_archive(archive)
    snap=out/'inputs/temporal_snapshot';snap.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for rel in selected_paths(plan):
            if rel not in manifest:raise ValueError('Required temporal source absent from manifest: '+rel)
            raw=z.read(rel);dest=snap/rel;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()!=manifest[rel]:raise RuntimeError('Snapshot differs: '+rel)
            if not dest.exists():dest.write_bytes(raw)
        (snap/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
    sl=read_json(snap/'audit/source_lock.json');prep=read_json(snap/'audit/preparation_complete.json')
    history=read_json(snap/'audit/historical_compatibility_complete.json')
    if history['models']!=48 or len(history['records'])!=48:raise ValueError('Historical reproduction evidence incomplete')
    sources=[{'root':'archive','relative_path':archive.name,'sha256':sha256(archive)}]
    sources.append({'root':'project','relative_path':str((original/'audit/locked_plan.json').relative_to(project)),
                    'sha256':ident['v08_lock_sha256']})
    for n,h in ident['legacy_code_sha256'].items():
        sources.append({'root':'project','relative_path':str((original/'execution_code'/n).relative_to(project)),'sha256':h})
    raw_frames=[];raw_audits=[]
    for mo in MONTHS:
        candidates=[(rel,e) for rel,e in sl['new_sources'].items() if e['kind']=='ghi' and e['month']==mo]
        if len(candidates)!=1:raise ValueError('Ambiguous original raw GHI identity')
        rel,entry=candidates[0];rp=source/rel
        if not rp.is_file() or sha256(rp)!=entry['sha256']:raise RuntimeError('Raw GHI changed/missing: '+str(rp))
        sources.append({'root':'new_source','relative_path':rel,'sha256':entry['sha256']})
        frame,check=read_confirmed_raw(rp,mo);raw_frames.append(frame);raw_audits.append(check)
    raw=pd.concat(raw_frames,ignore_index=True);times=expected_minute_times()
    if not np.array_equal(raw.time_ns.to_numpy(),times):raise ValueError('Not a complete continuous 61-day raw replay')
    normalized=pd.read_csv(snap/'data/ghi_verified.csv.gz',float_precision='round_trip')
    if not normalized.valid.eq(True).all() or not np.array_equal(ns_from_times(normalized.observed_at),times):
        raise ValueError('Frozen normalized GHI timestamp/quality mismatch')
    if not np.array_equal(normalized.ghi.to_numpy(float),raw.ghi.to_numpy(float)):
        raise ValueError('Raw and frozen normalized GHI values differ; no tolerance tuning')
    measured=pd.Series(raw.ghi.to_numpy(float),index=times);issue_parts=[];truth_parts=[];forecast_parts=[];checks=[]
    for month in MONTHS:
        cohort=pd.read_csv(snap/f'data/manifest_{month}.csv.gz',float_precision='round_trip')
        issue=ns_from_times(cohort.issue_time)
        if len(issue)!=ISSUES[month] or np.any(np.diff(issue)<=0) or np.any(issue%(10*MINUTE_NS)):
            raise ValueError('Wrong/unsorted confirmation issue grid')
        if not np.all(pd.to_datetime(issue,utc=True).tz_convert(TZ).strftime('%Y-%m')==month):raise ValueError('Issue month mismatch')
        if not cohort.eligible.eq(True).all():raise ValueError('Ineligible cohort rows')
        truth=np.stack([measured.reindex(issue+h*MINUTE_NS).to_numpy(float) for h in HORIZONS],axis=1)
        if not np.isfinite(truth).all():raise ValueError('Targets outside complete measured series')
        if not np.array_equal(truth,cohort[[f'y_{h}m' for h in HORIZONS]].to_numpy(float)):
            raise ValueError('Common cohort target disagrees with original measurement')
        for j,h in enumerate(HORIZONS):
            if not np.array_equal(ns_from_times(cohort[f'actual_target_time_{h}m']),issue+h*MINUTE_NS):
                raise ValueError('Non-exact target offset')
        vals=[]
        for method in plan['methods'][:18]:
            path=snap/f'predictions/{month}/{method["source_run"]}/predictions.csv'
            pred,check=verify_prediction(path,month,method,issue,truth,snap,sl,ref)
            vals.append(pred);checks.append(check)
        issue_parts.append(issue);truth_parts.append(truth);forecast_parts.append(np.stack(vals))
    issues=np.concatenate(issue_parts);targets=np.concatenate(truth_parts);forecasts=np.concatenate(forecast_parts,axis=1)
    offsets=((issues-times[0])//MINUTE_NS).astype(np.int64);supported=np.zeros(len(times),bool)
    for i in offsets:
        if i<0 or i+10>len(times):raise ValueError('Supported block outside replay')
        supported[i:i+10]=True
    if supported.sum()!=31340:raise ValueError('Unexpected or overlapping forecast support')
    datafile=out/'inputs/prepared.npz'
    atomic_npz(datafile,time_ns=times,ghi=raw.ghi.to_numpy(float),issue_ns=issues,
               forecasts=forecasts,targets=targets,issue_offsets=offsets,supported=supported,
               method_ids=np.asarray([m['id'] for m in plan['methods'][:18]]))
    raw.to_csv(out/'inputs/raw_ghi_minute_verification.csv.gz',index=False,compression='gzip')
    audit={'raw_files':raw_audits,'minutes':len(times),'days':61,'forecast_issues':len(issues),
           'supported_minutes':int(supported.sum()),'fallback_minutes':int((~supported).sum()),
           'forecasts_checked':checks,'normalized_vs_raw_exact':True,
           'core_engine_verbatim':True,'no_new_model_training':True,
           'scope':'Input preparation only; no operational results or ranking generated'}
    atomic_json(out/'audit/data_audit.json',audit)
    lock={'plan':plan,'declaration':declaration,'sources':sources,'environment':environment(),
          'code':package_identity(),'temporal_archive_manifest_sha256':sha256(snap/'SOURCE_MANIFEST.json')}
    lock['identity']=canonical_hash(lock);atomic_json(out/'audit/locked_plan.json',lock)
    snapshots=[p for p in (out/'inputs').rglob('*') if p.is_file()]
    atomic_json(stamp,{'identity':lock['identity'],'prepared_files':{str(p.relative_to(out)):sha256(p) for p in snapshots}})
    # Store portable exact implementation and protocol; do not overwrite former releases.
    for sub in ['code','vendor','reference','tests']:
        dest=out/'execution'/sub
        for p in (ROOT/sub).rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts:
                q=dest/p.relative_to(ROOT/sub);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    shutil.copyfile(ROOT/'docs/PROTOCOL.md',out/'execution/PROTOCOL.md')
    shutil.copyfile(ROOT/'requirements.txt',out/'execution/requirements.txt')
    log(f'PREPARED: 87840 raw-verified minutes, 3134 issues, 18 fitted forecasters; no model or controller changes')
    return lock


def period_summaries(df,b,period_labels):
    """Monthly metrics retain carried SOC and July's incoming ramp transition.

    For each whole month, terminal adjustment uses that month's ACTUAL initial
    energy, not a fresh 50% reset. The two monthly adjusted exports need not add
    to the 61-day adjusted export when the energy-change sign differs.
    """
    records=[]
    for period in ['2026-06','2026-07','2026-06+07']:
        select=np.ones(len(df),bool) if period=='2026-06+07' else np.asarray(period_labels)==period
        if not select.any():continue
        part=df.loc[select].reset_index(drop=True)
        for scope in ['all','supported','fallback']:
            rec=summarize_frame(part,b,scope);rec['period']=period
            if scope=='all':
                rec['initial_soc']=rec['initial_energy_kwh']/b.capacity_kwh
                rec['final_soc']=rec['final_energy_kwh']/b.capacity_kwh
                if abs(rec['global_energy_balance_residual_kwh'])>1e-5:raise AssertionError('Period conservation failed')
            records.append(rec)
    return records


def verify_and_report(out,lock):
    out=Path(out);data=load_prepared(out);reports=out/'reports';reports.mkdir(exist_ok=True)
    rows=[];solver=[];counts=0;max_checks={};label=pd.to_datetime(data['time_ns'],utc=True).tz_convert(TZ).strftime('%Y-%m')
    for sc in lock['plan']['scenarios']:
        b=Battery(capacity_kwh=sc['capacity_kwh'],power_kw=sc['power_kw'])
        for method in lock['plan']['methods']:
            rd=out/'runs'/sc['name']/method['id'];cp=rd/'complete.json'
            if not cp.is_file():raise RuntimeError('Incomplete trajectory: '+str(rd))
            completion=read_json(cp)
            if completion['days']!=61 or completion['minutes']!=87840:raise RuntimeError('Partial trajectory cannot be reported as full')
            identity=canonical_hash({'locked_identity':lock['identity'],'scenario':sc,'method':method})
            if completion['identity']!=identity:raise RuntimeError('Wrong run identity')
            state={'energy_kwh':b.capacity_kwh*b.soc_initial,'previous_grid_kw':0.0,'next_index':0};frames=[];nplans=0;gapcount=0;maxabs=0.;maxrel=0.
            for day in range(61):
                date=pd.Timestamp(int(data['time_ns'][day*1440]),tz='UTC').tz_convert(TZ).strftime('%Y-%m-%d')
                marker=rd/'days'/f'{date}.json';tracepath=marker.with_suffix('.npz');meta=read_json(marker)
                rel=str(marker.relative_to(rd))
                if sha256(marker)!=completion['day_commit_hashes'][rel] or sha256(tracepath)!=meta['trace_sha256']:
                    raise RuntimeError('Changed daily checkpoint/trace')
                if meta['identity']!=identity or meta['initial_state']!=state:raise RuntimeError('Broken state chain')
                with np.load(tracepath,allow_pickle=False) as z:tr={k:z[k] for k in z.files}
                residual=audit_trace(tr,sc,state,meta['final_state'],day*1440,data['time_ns'][day*1440:(day+1)*1440])
                for k,v in residual.items():max_checks[k]=max(max_checks.get(k,0),v)
                df=frame_from_trace(tr)
                if not np.array_equal(df.supported_window.astype(bool),data['supported'][day*1440:(day+1)*1440]):
                    raise ValueError('Supported-window mask changed')
                if not np.allclose(df.pv_kw,data['pv_kw'][day*1440:(day+1)*1440],rtol=0,atol=1e-7):raise ValueError('Actual PV forcing changed')
                ps=pd.DataFrame(tr['plans'],columns=list(tr['plan_columns']))
                if method['policy']=='mpc':
                    if len(ps)!=144 or not np.array_equal(tr['plan_time_ns'],tr['time_ns'][::10]):raise ValueError('Wrong MPC cadence')
                    if not np.isfinite(ps.to_numpy()).all():raise ValueError('Nonfinite solver record')
                    actual_use=np.asarray([int(t) in data['issue_lookup'] and method['id'] in data['method_lookup'] for t in tr['time_ns']],bool)
                    supported_use=np.repeat(actual_use[::10],10)
                    if not np.array_equal(df.forecast_used.astype(bool),supported_use):raise ValueError('Forecast used outside exact availability')
                    if not np.array_equal(df.fallback_used.astype(bool),~supported_use):raise ValueError('Fallback mask changed')
                    startgrid=df.previous_grid_kw.to_numpy()[::10];end=ps.endpoint_10m_kw.to_numpy()
                    target=(startgrid[:,None]+(end-startgrid)[:,None]*(np.arange(10)+.5)/10).ravel()
                    if np.max(abs(target-df.target_kw))>1e-6:raise ValueError('Wrong applied target segment')
                    if ps.max_feasibility_residual_pu.max()>Control().feasibility_tolerance_pu:raise ValueError('Solver feasibility exceeded')
                    nplans+=len(ps);gapcount+=int((ps.mip_gap>Control().mip_rel_gap).sum())
                    maxrel=max(maxrel,float(ps.mip_gap.max()));maxabs=max(maxabs,float((abs(ps.objective)*ps.mip_gap).max()))
                elif len(ps):raise ValueError('Contextual policy unexpectedly has MPC plans')
                frames.append(df);state=meta['final_state']
            if state!=completion['final_state']:raise ValueError('Final state changed')
            combined=pd.concat(frames,ignore_index=True)
            base={'scenario':sc['name'],'method':method['id'],'family':method['family'],'seed':method['seed'],'policy':method['policy']}
            rows.extend([{**base,**r} for r in period_summaries(combined,b,label)])
            solver.append({**base,'plans':nplans,'relative_gap_above_requested':gapcount,
                           'max_relative_gap':maxrel,'max_implied_absolute_gap':maxabs})
            counts+=1
            log(f'AUDIT {counts}/105: {sc["name"]}/{method["id"]}; monthly state continuity checked')
    if counts!=105:raise ValueError('Expected 105 continuous trajectories')
    # Reuse original whole-campaign report and hash checks without changing engine.
    summarize_campaign(out,lock)
    table=pd.DataFrame(rows);table.to_csv(reports/'period_metrics_by_trajectory.csv',index=False)
    table.groupby(['period','scenario','family','policy','scope'])[METRICS].agg(['mean','std','count']).to_csv(reports/'period_summary_by_family.csv')
    paired=[]
    for _,r in table[table.policy.eq('mpc')&table.seed.notna()].iterrows():
        ref=table[(table.period==r.period)&(table.scenario==r.scenario)&(table.scope==r.scope)&
                  (table.family=='numeric_cloud')&(table.seed==r.seed)].iloc[0]
        for m in METRICS:
            if pd.notna(r[m]) and pd.notna(ref[m]):paired.append({
                'period':r.period,'scenario':r.scenario,'family':r.family,'seed':int(r.seed),
                'scope':r.scope,'metric':m,'method_minus_numeric':float(r[m]-ref[m])})
    pd.DataFrame(paired).to_csv(reports/'period_paired_differences_vs_numeric.csv',index=False)
    pd.DataFrame(solver).to_csv(reports/'solver_tolerance_audit.csv',index=False)
    readme=ROOT/'docs/READ_RESULTS.md';shutil.copyfile(readme,reports/'READ_RESULTS.md')
    artifacts={str(p.relative_to(out)):sha256(p) for p in reports.iterdir() if p.is_file() and p.suffix in ('.csv','.md')}
    completion={'status':'complete','release':VERSION,'continuous_trajectories':105,'calendar_days_per_trajectory':61,
        'daily_trace_files':6405,'realized_minute_states':9223200,'mpc_plans':sum(x['plans'] for x in solver),
        'months':list(MONTHS),'july_soc_reset':False,'new_training_runs':0,
        'max_recomputed_physical_residuals':max_checks,'locked_identity':lock['identity'],
        'artifacts':artifacts,'scope':'Hypothetical same-site later-period operation; not measured PV, cross-site generalization or newly unseen forecast selection'}
    if completion['mpc_plans']!=834480:raise ValueError('Plan count does not match fixed experiment')
    atomic_json(out/'audit/temporal_campaign_complete.json',completion)
    log('COMPLETE 105/105 CONTINUOUS TRAJECTORIES; June and July reported separately without SOC reset')
    return table


def export_temporal(out):
    out=Path(out);complete=read_json(out/'audit/temporal_campaign_complete.json')
    if complete['status']!='complete' or complete['continuous_trajectories']!=105 or complete['daily_trace_files']!=6405:
        raise RuntimeError('Refuse full export of a partial campaign')
    for rel,h in complete['artifacts'].items():
        if sha256(out/rel)!=h:raise RuntimeError('Final report changed')
    target=out/'reports/E_SPIKE_X_v13_Temporal_PV_BESS_Evidence.zip';tmp=target.with_suffix('.tmp')
    files=[p for p in out.rglob('*') if p.is_file() and p not in [target,tmp] and p.suffix!='.zip'
           and p.name!='RUNNING.json' and '.tmp.' not in p.name and '__pycache__' not in p.parts
           and 'uncommitted' not in p.parts and 'local_verification' not in p.parts]
    manifest={}
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(files):
            content=f.read_bytes();rel=str(f.relative_to(out));z.writestr(rel,content);manifest[rel]=hashlib.sha256(content).hexdigest()
        z.writestr('EVIDENCE_MANIFEST.json',json.dumps(manifest,indent=2,sort_keys=True))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError('Export CRC failure')
    os.replace(tmp,target);log('EVIDENCE SAVED: '+str(target));return target
