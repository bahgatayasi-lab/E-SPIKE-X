"""Audit the complete raw CSV records and prepare a reproducible tabular cohort.

Never modifies sources. Explicit fixed MST (UTC-7), no DST inference. Input
alignment is backward-only with recorded source times; labels use exact wall time.
No interpretation of a CSV audit as sensor-calibration or image-quality validation.
"""
from __future__ import annotations
import argparse, calendar, csv, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from solar_reference import apparent_zenith, clear_ghi
from validation_core import causal_asof, targets_by_time, purged_splits

CLOUD_MAP={
 'BRBG Total Cloud Cover [%]':'BRBG_cloud',
 'CDOC Total Cloud Cover [%]':'CDOC_cloud',
 'CDOC Thick Cloud Cover [%]':'CDOC_thick',
 'CDOC Thin Cloud Cover [%]':'CDOC_thin'}
CLOUDS=list(CLOUD_MAP.values())

def sha256(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def json_save(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')

def structure(path):
    bad=[]; n=0
    with open(path,newline='',encoding='utf-8-sig') as f:
        r=csv.reader(f); header=next(r)
        for n,row in enumerate(r,1):
            if len(row)!=len(header):bad.append({'data_row':n,'field_count':len(row)})
    return {'file':Path(path).name,'bytes':Path(path).stat().st_size,'sha256':sha256(path),
            'records':n,'columns':len(header),'malformed_records':bad}

def decode_time(df,tz):
    y=pd.to_numeric(df.Year,errors='raise').to_numpy(float)
    d=pd.to_numeric(df.DOY,errors='raise').to_numpy(float)
    m=pd.to_numeric(df.MST,errors='raise').to_numpy(float)
    if not (np.isfinite(y).all() and np.isfinite(d).all() and np.isfinite(m).all()):raise ValueError('Nonfinite time fields')
    if not ((y==np.floor(y)).all() and (d==np.floor(d)).all() and (m==np.floor(m)).all()):raise ValueError('Noninteger time fields')
    y,d,m=y.astype(int),d.astype(int),m.astype(int)
    lim=np.array([366 if calendar.isleap(a) else 365 for a in y])
    if ((d<1)|(d>lim)|(m<0)|(m//100>23)|(m%100>59)).any():raise ValueError('Invalid DOY/HHMM value; no heuristic conversion allowed')
    base=pd.to_datetime(y.astype(str),format='%Y')+pd.to_timedelta(d-1,unit='D')
    t=base+pd.to_timedelta(m//100,unit='h')+pd.to_timedelta(m%100,unit='m')
    return pd.DatetimeIndex(t).tz_localize(tz).tz_convert('UTC')

def resolve_duplicates(df,values):
    discarded=[]; keep=[]
    for t,g in df.groupby('observed_at',sort=False):
        if len(g)==1:keep.append(g.index[0]);continue
        good=g[g['valid']]
        if len(good)>1 and not np.allclose(good[values].to_numpy(float),good[values].iloc[0].to_numpy(float),rtol=0,atol=0,equal_nan=True):
            raise ValueError(f'Conflicting valid duplicate at {t}')
        chosen=(good if len(good) else g).index[0]
        keep.append(chosen)
        for i,row in g.iterrows():
            if i!=chosen:
                v=row.to_dict();v['resolution']='invalid duplicate excluded' if not row['valid'] else 'identical duplicate excluded'
                discarded.append(v)
    return df.loc[keep].sort_values('observed_at').reset_index(drop=True),discarded

def audit_sources(raw_dir,out,protocol):
    audit_dir=out/'audit'; data_dir=out/'data'
    audit_dir.mkdir(parents=True,exist_ok=True);data_dir.mkdir(parents=True,exist_ok=True)
    audits=[];all_ghi=[];all_cloud=[];discarded=[];invalid=[]
    for month in protocol['months']:
        year,mon=map(int,month.split('-'))
        for kind in ['ghi','cloud']:
            prefix='GHI' if kind=='ghi' else 'ASI_meta_cloud'
            candidates=[p for p in raw_dir.glob(prefix+'-*.csv') if re.fullmatch(rf'{prefix}-0?{mon}-{year}\.csv',p.name)]
            if len(candidates)!=1:raise ValueError(f'Need exactly one source for {kind} {month}; found {candidates}')
            p=candidates[0];a=structure(p);a.update(kind=kind,month=month)
            if a['malformed_records']:raise ValueError(f'Truncated/malformed source {p}')
            cols=['Year','DOY','MST']+([protocol['ghi_column'],'Zenith Angle [degrees]'] if kind=='ghi' else list(CLOUD_MAP))
            d=pd.read_csv(p,usecols=cols)
            d['source_file']=p.name;d['source_data_row']=np.arange(1,len(d)+1)
            d['observed_at']=decode_time(d,protocol['source_timezone'])
            local=d.observed_at.dt.tz_convert(protocol['source_timezone'])
            if not ((local.dt.year==year)&(local.dt.month==mon)).all():raise ValueError('Filename month differs from contents')
            if kind=='ghi':
                d=d.rename(columns={protocol['ghi_column']:'ghi','Zenith Angle [degrees]':'source_zenith'})
                vals=['ghi'];d['valid']=np.isfinite(d.ghi)&(d.ghi.abs()<9000)
            else:
                d=d.rename(columns=CLOUD_MAP);vals=CLOUDS
                d['valid']=np.isfinite(d[vals]).all(axis=1)&d[vals].ge(0).all(axis=1)&d[vals].le(100).all(axis=1)
            a['invalid_value_records']=int((~d.valid).sum())
            a['duplicate_records']=int(d.observed_at.duplicated().sum())
            invalid.extend(d.loc[~d.valid].assign(kind=kind).to_dict('records'))
            d,removed=resolve_duplicates(d,vals);discarded.extend(removed)
            for v in vals:d.loc[~d.valid,v]=np.nan
            a['unique_timestamps']=len(d)
            a['first_local']=str(d.observed_at.iloc[0].tz_convert(protocol['source_timezone']))
            a['last_local']=str(d.observed_at.iloc[-1].tz_convert(protocol['source_timezone']))
            a['unique_days']=int(d.observed_at.dt.tz_convert(protocol['source_timezone']).dt.date.nunique())
            a['missing_minutes_inside_observed_extent']=None
            if kind=='ghi':
                grid=pd.date_range(d.observed_at.iloc[0],d.observed_at.iloc[-1],freq='min')
                a['missing_minutes_inside_observed_extent']=len(grid.difference(pd.DatetimeIndex(d.observed_at)))
                a['full_calendar_month_minutes']=calendar.monthrange(year,mon)[1]*1440
                a['unrepresented_calendar_minutes']=a['full_calendar_month_minutes']-len(d)
                usable=d.loc[d.valid,'ghi']
                a['ghi_min']=float(usable.min());a['ghi_max']=float(usable.max())
                calc=apparent_zenith(d.observed_at)
                z=d.source_zenith.to_numpy(float)
                mask=(z>=0)&(z<85)&np.isfinite(z)
                a['solar_geometry_daylight_median_abs_difference_deg']=float(np.median(np.abs(calc[mask]-z[mask])))
                a['solar_geometry_daylight_max_abs_difference_deg']=float(np.max(np.abs(calc[mask]-z[mask])))
                all_ghi.append(d)
            else:
                a['cloud_total_vs_components_max_abs']=float((d.CDOC_cloud-d.CDOC_thick-d.CDOC_thin).abs().max())
                all_cloud.append(d)
            audits.append(a)
            print(kind,month,a['records'],'invalid',a['invalid_value_records'],'duplicates',a['duplicate_records'],flush=True)
    ghi=pd.concat(all_ghi).sort_values('observed_at').reset_index(drop=True)
    clouds=pd.concat(all_cloud).sort_values('observed_at').reset_index(drop=True)
    if ghi.observed_at.duplicated().any() or clouds.observed_at.duplicated().any():raise ValueError('Cross-file duplicate timestamps')
    ghi.to_csv(data_dir/'ghi_verified.csv.gz',index=False)
    clouds.to_csv(data_dir/'clouds_verified.csv.gz',index=False)
    json_save(audit_dir/'source_audit.json',audits)
    pd.DataFrame(audits).drop(columns='malformed_records').to_csv(audit_dir/'source_audit.csv',index=False)
    pd.DataFrame(discarded).to_csv(audit_dir/'excluded_duplicates.csv',index=False)
    pd.DataFrame(invalid).to_csv(audit_dir/'invalid_source_records.csv',index=False)
    return ghi,clouds,audits

def prepare(ghi,clouds,protocol,out,images=None):
    # Clock for first numerical-stage cohort is explicit, not assumed to prove image existence.
    issues=pd.DatetimeIndex(clouds.observed_at)
    if images is not None:
        issues=pd.DatetimeIndex(pd.to_datetime(images.observed_at,utc=True))
    horizons=protocol['horizons_minutes'];lags=protocol['ghi_lags_minutes']
    m=targets_by_time(issues,ghi,horizons=horizons,tolerance='0s')
    m['issue_time_local']=issues.tz_convert(protocol['source_timezone']).astype(str)
    for lag in lags:
        clock=issues-pd.Timedelta(minutes=lag)
        a=causal_asof(clock,ghi,['ghi'],max_age=f"{protocol['max_input_age_minutes']}min",latency=f"{protocol['ghi_input_latency_minutes']}min")
        m[f'x_ghi_{lag}m']=a.ghi.to_numpy()
        m[f'input_ghi_observed_{lag}m']=a.observed_at.to_numpy()
        m[f'input_ghi_available_{lag}m']=a.available_at.to_numpy()
        m[f'input_ghi_age_{lag}m_seconds']=a.age_seconds.to_numpy()
    a=causal_asof(issues,clouds,CLOUDS,max_age=f"{protocol['max_input_age_minutes']}min",latency=f"{protocol['cloud_input_latency_minutes']}min")
    for c in CLOUDS:m[c]=a[c].to_numpy()
    m['cloud_observed_at']=a.observed_at.to_numpy();m['cloud_available_at']=a.available_at.to_numpy();m['cloud_age_seconds']=a.age_seconds.to_numpy()
    m['clear_now']=clear_ghi(issues);m['apparent_zenith']=apparent_zenith(issues)
    for h in horizons:m[f'clear_{h}m']=clear_ghi(issues+pd.Timedelta(minutes=h))
    m['preforecast_change']=abs(m.x_ghi_0m-m.x_ghi_10m)
    cuts=list(protocol['cutoffs_local_exclusive'].values())
    m['split']=purged_splits(m,*cuts,horizons=horizons)
    xcols=CLOUDS+[f'x_ghi_{l}m' for l in lags]
    ycols=[f'y_{h}m' for h in horizons]
    available=np.isfinite(m[xcols+ycols]).all(axis=1)
    day=(m.x_ghi_0m>protocol['current_ghi_threshold'])&(m.apparent_zenith<protocol['max_issue_apparent_zenith'])
    assigned=m.split.isin(['train','validation','calibration','test'])
    m['eligible']=available&day&assigned
    m['exclusion_reason']=np.select([~available,~day,~assigned],['missing_or_invalid_input_or_target','issue_not_daylight','target_crosses_boundary_or_outside'],default='')
    # Explicit zero-future-input checks, not checks on labels.
    for c in [c for c in m if c.startswith('input_ghi_available_')]+['cloud_available_at']:
        t=pd.to_datetime(m[c],utc=True)
        if (t>pd.to_datetime(m.issue_time,utc=True)).any():raise AssertionError(f'Future input: {c}')
    m.to_csv(out/'data'/'all_candidate_samples.csv.gz',index=False)
    selected=m.loc[m.eligible].reset_index(drop=True)
    if selected.empty:raise ValueError('No eligible samples')
    selected.to_csv(out/'data'/'manifest_tabular.csv.gz',index=False)
    # Features retain original numeric scale; each model selects named subsets.
    X=selected[xcols].to_numpy(np.float32)
    X[:,:4]/=100.;X[:,4:]/=1200.
    np.savez_compressed(out/'data'/'tabular.npz',X=X,Y=selected[ycols].to_numpy(np.float32),
        R=selected.preforecast_change.to_numpy(np.float32),split=selected.split.to_numpy(str),
        issue_ns=pd.DatetimeIndex(selected.issue_time).as_unit('ns').asi8,
        clear_now=selected.clear_now.to_numpy(float),
        clear_future=selected[[f'clear_{h}m' for h in horizons]].to_numpy(float),
        feature_names=np.asarray(xcols),horizons=np.asarray(horizons))
    desc=[]
    for split,g in selected.groupby('split',sort=False):
        desc.append({'split':split,'samples':len(g),'days':g.issue_time_local.str[:10].nunique(),
                     'first_local':g.issue_time_local.iloc[0],'last_local':g.issue_time_local.iloc[-1]})
    summary={'candidate_samples':len(m),'eligible_samples':len(selected),'exclusions':m.loc[~m.eligible,'exclusion_reason'].value_counts().to_dict(),
             'splits':desc,'zero_future_inputs':True,'all_target_offsets_zero':bool((selected[[f'target_offset_seconds_{h}m' for h in horizons]]==0).all().all()),
             'feature_names':xcols,'dataset_sha256':sha256(out/'data'/'tabular.npz'),
             'protocol_sha256':sha256(out/'configs'/'protocol_v03.json'),
             'cohort':'tabular_only_cloud_timestamp_grid; not yet image-matched',
             'availability':'record-time causal with explicit zero-latency assumption; actual processing latency unverified'}
    json_save(out/'audit'/'prepared_data_audit.json',summary)
    selected.assign(month=selected.issue_time_local.str[:7]).groupby(['split','month']).size().rename('samples').to_csv(out/'audit'/'sample_counts_by_month.csv')
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--raw-dir',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();out=Path(a.out);pr=json.loads((out/'configs'/'protocol_v03.json').read_text())
    ghi,clouds,audits=audit_sources(Path(a.raw_dir),out,pr);prepare(ghi,clouds,pr,out)
if __name__=='__main__':main()
